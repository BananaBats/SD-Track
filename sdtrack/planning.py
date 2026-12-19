"""Resolve the question once, then give both localization branches the same IDs."""

from __future__ import annotations

from itertools import combinations

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .media import anchor_sheet, encode, labeled_proxy, read_frames
from .sampling import ANCHOR_HZ, grid
from .structured import Box, BoxPrompt, request

MAX_ANCHORS = 3


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Answer(Record):
    answer_noun_phrase: str = Field(min_length=1)


class Review(Answer):
    expected_instance_count: int = Field(ge=0)


class Visibility(Record):
    first_frame_idx: int = Field(ge=0)
    last_frame_idx: int = Field(ge=0)

    @model_validator(mode="after")
    def ordered(self):
        if self.last_frame_idx < self.first_frame_idx:
            raise ValueError("Visibility intervals must be ordered")
        return self


class Target(Record):
    obj_id: int = Field(ge=0)
    object_label: str = Field(min_length=1)
    visual_identity_description: str = Field(min_length=1)
    visibility_segments: list[Visibility] = Field(min_length=1)


class Anchor(Record):
    frame_idx: int = Field(ge=0)
    obj_ids: list[int] = Field(min_length=1)


class Selection(Record):
    targets: list[Target] = Field(min_length=1)
    anchors: list[Anchor] = Field(min_length=1, max_length=MAX_ANCHORS)

    @model_validator(mode="after")
    def covered(self):
        ids = sorted(t.obj_id for t in self.targets)
        if ids != list(range(len(ids))):
            raise ValueError("Use distinct target IDs 0 through N-1")
        if any(len(a.obj_ids) != len(set(a.obj_ids)) for a in self.anchors):
            raise ValueError("A target occurs more than once in one anchor")
        if set(ids) != {i for a in self.anchors for i in a.obj_ids}:
            raise ValueError("Anchors must cover exactly the planned IDs")
        return self


class AnchorBox(Record):
    obj_id: int = Field(ge=0)
    box_2d: Box


class Boxes(Record):
    boxes: list[AnchorBox] = Field(min_length=1)


def align_anchors(selection, allowed):
    """Snap to source frames, merging coincident prompts without dropping identities."""
    aligned = {}
    for anchor in selection.anchors:
        frame = min(allowed, key=lambda f: (abs(f - anchor.frame_idx), f))
        aligned.setdefault(frame, set()).update(anchor.obj_ids)
    return {frame: sorted(ids) for frame, ids in sorted(aligned.items())}


def check_visibility(selection, allowed, count):
    if len(selection.targets) != count:
        raise ValueError(
            f"The verified answer has exactly {count} targets. Include only these targets."
        )
    by_id = {target.obj_id: target for target in selection.targets}
    for target in selection.targets:
        if any(s.last_frame_idx > allowed[-1] for s in target.visibility_segments):
            raise ValueError(f"Last source frame is {allowed[-1]}")
    for frame, ids in align_anchors(selection, allowed).items():
        for oid in ids:
            if not any(
                s.first_frame_idx <= frame <= s.last_frame_idx
                for s in by_id[oid].visibility_segments
            ):
                raise ValueError(f"Choose a visible anchor on the grid for ID {oid}")


def choose_anchors(selection, allowed):
    """Discard redundant model proposals before requesting exact-frame boxes."""
    candidates = align_anchors(selection, allowed)
    targets = {t.obj_id: t for t in selection.targets}

    def margin(frames):
        # Prefer anchors away from entry and exit when several sets cover every ID.
        return min(
            min(frame - segment.first_frame_idx, segment.last_frame_idx - frame)
            for frame in frames
            for oid in candidates[frame]
            for segment in targets[oid].visibility_segments
            if segment.first_frame_idx <= frame <= segment.last_frame_idx
        )

    # There are at most three proposed frames, so there are only seven subsets.
    for count in range(1, len(candidates) + 1):
        covers = [
            frames
            for frames in combinations(candidates, count)
            if {i for f in frames for i in candidates[f]} == targets.keys()
        ]
        if covers:
            return {f: candidates[f] for f in max(covers, key=margin)}
    raise ValueError("No anchor set covers all targets")


def check_ids(result, ids):
    if len({tuple(box.box_2d) for box in result.boxes}) != len(result.boxes):
        raise ValueError("Give each distinct instance its own box")
    if sorted(box.obj_id for box in result.boxes) != sorted(ids):
        raise ValueError(f"Expected exactly one box for each ID in {ids}")


def plan_targets(generate, video, question, info, work):
    proxy = labeled_proxy(video, work / "planning.mp4", info)
    context = [proxy, f"Tracking question: {question}"]
    answer = request(
        generate,
        [
            *context,
            """
Watch the complete clip. Which physical instance or instances answer the question?
Use the event and its timing to distinguish the requested participants.
Give a short noun phrase with distinguishing visual details. If there is no
matching instance, say so.
""",
        ],
        Answer,
        function="identify",
    )
    review = request(
        generate,
        [
            *context,
            f"""
Independently check the question against the video. The proposed answer is
"{answer.answer_noun_phrase}". Return the final answer phrase, correcting it if
needed. Count distinct physical instances, counting repeat appearances once.
Use zero only when there is no matching target.
""",
        ],
        Review,
        function="verify",
    )
    plan = {
        "question": question,
        "answer_noun_phrase": review.answer_noun_phrase,
        "targets": [],
        "anchors": [],
    }
    if not review.expected_instance_count:
        return plan

    allowed = grid(info, ANCHOR_HZ)
    # The question has already been resolved. Repeating it here can introduce
    # distractors that are mentioned only to identify the answer.
    selection = request(
        generate,
        [
            proxy,
            "These stills show example anchor frames. The number below each is its source frame.",
            anchor_sheet(video, allowed, info),
            f"""
Create a tracking plan for "{review.answer_noun_phrase}".
Return exactly {review.expected_instance_count} target(s), with IDs 0 through {review.expected_instance_count - 1}.
Include only instances of the verified answer.
Assign each instance its own persistent obj_id starting at 0. Describe the cues
that distinguish each instance. For each, list the inclusive intervals where it
is visible. Report the orig_frame numbers printed on the images. The start,
midpoint and end of the proxy correspond to source frames 0, {allowed[-1] // 2}
and {allowed[-1]}. All indices are source frames, never seconds. A target still
in view at the end has last_frame_idx={allowed[-1]}.
Choose a frame where all targets are visible, separated and minimally occluded.
Prefer a clear view of the full instance to a glimpse as it enters or leaves.
If necessary use up to {MAX_ANCHORS} frames to cover all targets. At each anchor
list only IDs visible there. Choose anchor indices from {allowed}.
""",
        ],
        Selection,
        function="select_anchors",
        validate=lambda value: check_visibility(value, allowed, review.expected_instance_count),
    )
    plan["targets"] = [t.model_dump() for t in selection.targets]
    identities = {t.obj_id: t for t in selection.targets}
    anchors = choose_anchors(selection, allowed)
    for index, frame in read_frames(video, anchors):
        ids = anchors[index]
        cues = "\n".join(
            f"ID {i}: {identities[i].object_label}, {identities[i].visual_identity_description}"
            for i in ids
        )
        result = request(
            generate,
            [
                proxy,
                f"Exact source frame {index} follows.",
                encode(frame, ".png"),
                BoxPrompt(f"""
In this image, locate each of these instances once using its obj_id.
{cues}
Fit each box tightly to the visible extent of the instance. Use box_2d =
{{order}} in integer coordinates from 0 to 1000.
"""),
            ],
            Boxes,
            function="locate_anchors",
            validate=lambda value, ids=ids: check_ids(value, ids),
        )
        plan["anchors"].append({"frame_idx": index, **result.model_dump()})
    return plan
