"""Source-frame sampling for planning, sparse localization and dense tracking."""

from dataclasses import dataclass
from math import ceil, floor, isfinite

ANCHOR_HZ = 3
DENSE_HZ = 10
SPARSE_HZ = 1
MARGIN_SECONDS = 0.5


def grid(info, rate):
    """Round timestamps independently so fractional frame rates never accumulate drift."""
    count, fps = info["num_frames"], info["fps"]
    if count < 1 or not isfinite(fps) or fps <= 0 or rate <= 0:
        raise ValueError("Expected a nonempty clip and positive frame rates")
    if fps <= rate:
        return list(range(count))
    steps = ceil(count * rate / fps)
    frames = {floor(step * fps / rate + 0.5) for step in range(steps)}
    return sorted((frames | {count - 1}) - {count})


@dataclass
class Schedule:
    sparse: list[int]
    dense: list[int]
    windows: dict[int, list[tuple[int, int]]]

    def visible(self, identity, frame):
        return any(lo <= frame <= hi for lo, hi in self.windows[identity])


def schedule(plan, info):
    """Every sparse sample can supply a residual, even on a short appearance."""
    last = info["num_frames"] - 1
    margin = ceil(info["fps"] * MARGIN_SECONDS)
    anchors = {a["frame_idx"] for a in plan["anchors"]}
    if any(f < 0 or f > last for f in anchors):
        raise ValueError("Anchor outside the source video")
    sparse = anchors.union(grid(info, SPARSE_HZ))
    dense = sparse.union(grid(info, DENSE_HZ))
    windows = {}
    for target in plan["targets"]:
        intervals = windows[target["obj_id"]] = []
        for segment in target["visibility_segments"]:
            lo, hi = segment["first_frame_idx"], segment["last_frame_idx"]
            if not 0 <= lo <= hi <= last:
                raise ValueError("Invalid visibility interval")
            intervals.append((max(0, lo - margin), min(last, hi + margin)))
            for edge in (lo, hi):
                dense.update(range(max(0, edge - margin), min(last, edge + margin) + 1))
    return Schedule(sorted(sparse), sorted(dense), windows)
