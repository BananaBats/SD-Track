"""Bidirectional mask propagation on one shared source-frame schedule."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image

from .fusion import IOU_THRESHOLD, box_iou, sane_yxyx
from .media import read_frames

LOGGER = logging.getLogger(__name__)


def prompts(plan, frames):
    """Translate source anchors into sample indices with normalized XYXY boxes."""
    indices = {frame: i for i, frame in enumerate(frames)}
    for anchor in sorted(plan["anchors"], key=lambda a: a["frame_idx"]):
        index = indices[anchor["frame_idx"]]
        for box in sorted(anchor["boxes"], key=lambda b: b["obj_id"]):
            y0, x0, y1, x1 = box["box_2d"]
            yield index, box["obj_id"], np.array([x0, y0, x1, y1], dtype=np.float32) / 1000


def check_tracker(tracker, checkpoint):
    """Fail before billing a model call if the requested tracker is unavailable."""
    from importlib.util import find_spec

    if tracker not in {"sam2", "sam3"}:
        raise ValueError(f"Unknown tracker: {tracker}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    if find_spec(tracker) is None:
        raise ImportError(f"Install the {tracker} package for this tracker")
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Tracking requires a CUDA device with bfloat16 support")


@contextmanager
def load_tracker(tracker, checkpoint):
    import torch

    if tracker == "sam3":
        from sam3.model_builder import build_sam3_video_predictor

        predictor = build_sam3_video_predictor(checkpoint_path=str(checkpoint), gpus_to_use=[0])
    elif tracker == "sam2":
        from sam2.build_sam import build_sam2_video_predictor

        predictor = build_sam2_video_predictor(
            "configs/sam2.1/sam2.1_hiera_s.yaml",
            str(checkpoint),
            apply_postprocessing=False,
        )
    else:
        raise ValueError(f"Unknown tracker: {tracker}")
    try:
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            yield predictor
    finally:
        if hasattr(predictor, "shutdown"):
            predictor.shutdown()


def sam3_boxes(predictor, video, frames, seeds, start):
    images = [
        Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for _, frame in read_frames(video, frames)
    ]
    session = predictor.handle_request(
        request={
            "type": "start_session",
            "resource_path": images,
            "offload_video_to_cpu": True,
            "offload_state_to_cpu": False,
        }
    )["session_id"]
    try:
        predictor.handle_request(request={"type": "reset_session", "session_id": session})
        for index, oid, box in seeds:
            reply = predictor.handle_request(
                request={
                    "type": "add_prompt",
                    "session_id": session,
                    "frame_index": index,
                    "obj_id": oid,
                    "points": box.reshape(2, 2).tolist(),
                    "point_labels": [2, 3],
                    "clear_old_points": True,
                    "rel_coordinates": True,
                }
            )["outputs"]
            if oid not in reply.get("outputs", reply)["out_obj_ids"]:
                raise RuntimeError(f"SAM3 did not register object {oid}")
        stream = predictor.handle_stream_request(
            request={
                "type": "propagate_in_video",
                "session_id": session,
                "start_frame_index": start,
                "propagation_direction": "both",
            }
        )
        for item in stream:
            index = int(item["frame_index"])
            output = item["outputs"]
            for oid, xywh in zip(output["out_obj_ids"], output["out_boxes_xywh"], strict=True):
                x, y, w, h = map(float, xywh)
                yield index, int(oid), (x, y, x + w, y + h)
    finally:
        predictor.handle_request(request={"type": "close_session", "session_id": session})


def mask_box(mask):
    """Bounding rectangle of a binary mask, using exclusive right and bottom edges."""
    rows = np.flatnonzero(mask.any(axis=1))
    if not len(rows):
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    h, w = mask.shape
    return cols[0] / w, rows[0] / h, (cols[-1] + 1) / w, (rows[-1] + 1) / h


def sam2_boxes(predictor, video, frames, seeds, start):
    # SAM 2.1 reads numbered JPEGs. Use the exact same decoded frames as SAM3.
    with TemporaryDirectory() as tmp:
        for i, (_, frame) in enumerate(read_frames(video, frames)):
            if not cv2.imwrite(str(Path(tmp) / f"{i:06d}.jpg"), frame):
                raise OSError(f"Failed to write sample {i}")
        state = predictor.init_state(video_path=tmp, offload_video_to_cpu=True)
        try:
            w, h = state["video_width"], state["video_height"]
            for index, oid, box in seeds:
                _, ids, _ = predictor.add_new_points_or_box(
                    inference_state=state,
                    frame_idx=index,
                    obj_id=oid,
                    box=box * [w, h, w, h],
                )
                if oid not in ids:
                    raise RuntimeError(f"SAM 2.1 did not register object {oid}")
            for reverse in (False, True):
                for index, ids, logits in predictor.propagate_in_video(
                    state,
                    start_frame_idx=start,
                    reverse=reverse,
                ):
                    for oid, mask in zip(ids, (logits[:, 0] > 0).cpu().numpy(), strict=True):
                        box = mask_box(mask)
                        if box is not None:
                            yield index, int(oid), box
        finally:
            predictor.reset_state(state)


def propagate_tracks(predictor, tracker, video, plan, schedule):
    frames = schedule.dense
    seeds = list(prompts(plan, frames))
    last = len(frames) - 1
    starts = [i for i, _, _ in seeds if i < last] or [last]
    start = min(starts, key=lambda i: abs(i - last / 2))
    propagate = {"sam3": sam3_boxes, "sam2": sam2_boxes}[tracker]
    tracks = {}
    for index, oid, (x0, y0, x1, y1) in propagate(predictor, video, frames, seeds, start):
        frame = frames[index]
        if schedule.visible(oid, frame):
            try:
                box = sane_yxyx([1000 * v for v in (y0, x0, y1, x1)])
            except ValueError:
                continue
            tracks.setdefault(oid, {})[frame] = box
    return tracks


def _support(track, observations):
    return sum(
        frame in track and box_iou(track[frame], box) >= IOU_THRESHOLD
        for frame, box in observations.items()
    )


def dense_tracks(predictor, tracker, video, plan, schedule, sparse):
    """Resolve conflicting anchor boxes using evidence from other frames."""
    tracks = propagate_tracks(predictor, tracker, video, plan, schedule)
    # Both branches see the anchor. Never count a prompt as evidence for itself.
    seeds = {a["frame_idx"] for a in plan["anchors"]}
    checks = {
        oid: {f: box for f, box in frames.items() if f not in seeds}
        for oid, frames in sparse.items()
    }
    alternate = deepcopy(plan)
    conflicts = set()
    for anchor in alternate["anchors"]:
        frame = anchor["frame_idx"]
        for box in anchor["boxes"]:
            oid = box["obj_id"]
            candidate = sparse[oid][frame]
            if box_iou(candidate, box["box_2d"]) >= IOU_THRESHOLD:
                continue
            if any(candidate == other["box_2d"] for other in anchor["boxes"]):
                continue
            if _support(tracks.get(oid, {}), checks[oid]) == len(checks[oid]):
                continue
            box["box_2d"] = candidate
            conflicts.add(oid)

    if conflicts:
        LOGGER.info("Retrying conflicting anchor boxes for IDs %s", sorted(conflicts))
        retry = propagate_tracks(predictor, tracker, video, alternate, schedule)
        for oid in sorted(conflicts):
            original = _support(tracks.get(oid, {}), checks[oid])
            revised = _support(retry.get(oid, {}), checks[oid])
            LOGGER.info(
                "ID %d matches on other frames: %d original, %d retry", oid, original, revised
            )
            if revised > original:
                tracks[oid] = retry[oid]
    return tracks
