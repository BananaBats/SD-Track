"""Estimate full target extents from batches of original video frames."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from .media import encode, read_frames
from .structured import Box, BoxPrompt, request


class Observation(BaseModel):
    obj_id: int = Field(ge=0)
    visibility: Literal["visible", "partially_occluded", "fully_occluded"]
    box_2d: Box


class Frame(BaseModel):
    frame_idx: int = Field(ge=0)
    objects: list[Observation]


class SparseResponse(BaseModel):
    frames: list[Frame]


def visible_ids(plan, frame):
    return {
        target["obj_id"]
        for target in plan["targets"]
        if any(
            s["first_frame_idx"] <= frame <= s["last_frame_idx"]
            for s in target["visibility_segments"]
        )
    }


def validate_response(result, plan, requested):
    if [f.frame_idx for f in result.frames] != requested:
        raise ValueError(f"Return one record in order for each frame in {requested}")
    known = {t["obj_id"] for t in plan["targets"]}
    for frame in result.frames:
        ids = [obj.obj_id for obj in frame.objects]
        if len(set(ids)) != len(ids) or not set(ids) <= known:
            raise ValueError(f"Expected unique IDs from {sorted(known)} at {frame.frame_idx}")
        if len({tuple(obj.box_2d) for obj in frame.objects}) != len(ids):
            raise ValueError(f"Distinct instances need separate boxes at {frame.frame_idx}")
        missing = visible_ids(plan, frame.frame_idx).difference(ids)
        if missing:
            raise ValueError(f"Missing visible IDs {sorted(missing)} at {frame.frame_idx}")


def build_prompt(plan, indices):
    # Keep the identity cues. Repeating coordinates from a different frame
    # can bias the model towards a stationary box.
    return BoxPrompt(
        f"""
Locate these specific instances in each source image.
{{plan}}
Keep the obj_id values above. For each image in order {indices}, give one
tight bounding box per target in that image. Use box_2d = {{order}} in
integer coordinates on a 0 to 1000 scale. Cover the entire instance
including any hidden parts. Clip the box at the image boundaries.
Mark a target as visible, partially_occluded or fully_occluded. During
an occlusion use its motion and appearance to infer the box. Leave
it out only when it is outside the scene. If none of the targets are
present, return an empty objects list for that frame.
""",
        {"targets": plan["targets"]},
    )


def localize(generate, video, plan, indices):
    """Use short sequences for motion context and limit expected output size."""
    batch_size = min(3, max(1, 64 // len(plan["targets"])))
    frames = iter(read_frames(video, indices))
    tracks = {}
    for start in range(0, len(indices), batch_size):
        batch = indices[start : start + batch_size]
        parts = [build_prompt(plan, batch)]
        for expected in batch:
            index, frame = next(frames)
            if index != expected:
                raise ValueError("Sparse frames must be sorted and unique")
            parts.extend(
                [
                    f"Source frame {index}",
                    encode(frame, ".jpg"),
                ]
            )
        parts.append(f"Report the boxes in image order for frames {batch}.")
        result = request(
            generate,
            parts,
            SparseResponse,
            validate=lambda value, batch=batch: validate_response(value, plan, batch),
        )
        for frame in result.frames:
            for obj in frame.objects:
                tracks.setdefault(obj.obj_id, {})[frame.frame_idx] = obj.box_2d
    return tracks
