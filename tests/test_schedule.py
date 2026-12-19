import numpy as np
import pytest

from sdtrack import tracking
from sdtrack.planning import Boxes, Selection, align_anchors, check_ids, choose_anchors
from sdtrack.sampling import grid, schedule
from sdtrack.sparse import SparseResponse, validate_response
from sdtrack.tracking import mask_box, prompts


def target(i, lo, hi):
    return {
        "obj_id": i,
        "object_label": f"subject {i}",
        "visual_identity_description": "red jacket",
        "visibility_segments": [{"first_frame_idx": lo, "last_frame_idx": hi}],
    }


@pytest.mark.parametrize("fps", [1, 5, 23.976, 24, 25, 29.97, 30, 60, 120])
@pytest.mark.parametrize("hz", [1, 3, 10])
def test_no_accumulated_clock_drift(fps, hz):
    count = round(90 * fps)
    indices = grid({"fps": fps, "num_frames": count}, hz)
    assert indices == sorted(set(indices))
    assert indices[0] == 0 and indices[-1] == count - 1
    for i, index in enumerate(indices[:-1]):
        assert abs(index - i * fps / min(hz, fps)) <= 0.50001


def test_all_grids_include_single_frame():
    assert grid({"fps": 30, "num_frames": 1}, 3) == [0]


def test_visibility_is_per_instance_and_all_sparse_frames_are_tracked():
    plan = {
        "targets": [target(0, 5, 20), target(1, 62, 90)],
        "anchors": [{"frame_idx": 8}, {"frame_idx": 80}],
    }
    clock = schedule(plan, {"num_frames": 110, "fps": 24})
    assert 8 in clock.sparse and 80 in clock.sparse
    assert set(clock.sparse) <= set(clock.dense)
    assert clock.visible(0, 32) and not clock.visible(0, 33)
    assert clock.visible(1, 50) and not clock.visible(1, 49)
    assert set(range(50, 75)) <= set(clock.dense)


def test_off_grid_prompts_merge_without_losing_an_id():
    selection = Selection(
        targets=[target(0, 0, 19), target(1, 0, 19)],
        anchors=[{"frame_idx": 9, "obj_ids": [0]}, {"frame_idx": 11, "obj_ids": [1]}],
    )
    assert align_anchors(selection, [0, 10, 19]) == {10: [0, 1]}


def test_redundant_anchors_use_one_interior_frame():
    selection = Selection(
        targets=[target(0, 0, 20), target(1, 0, 20)],
        anchors=[{"frame_idx": i, "obj_ids": [0, 1]} for i in [0, 10, 20]],
    )
    assert choose_anchors(selection, [0, 10, 20]) == {10: [0, 1]}


def test_anchor_cover_allows_instances_that_never_appear_together():
    selection = Selection(
        targets=[target(0, 0, 5), target(1, 15, 20)],
        anchors=[{"frame_idx": 0, "obj_ids": [0]}, {"frame_idx": 16, "obj_ids": [1]}],
    )
    assert choose_anchors(selection, [0, 4, 8, 12, 16, 20]) == {0: [0], 16: [1]}


@pytest.mark.parametrize("backend", ["sam2", "sam3"])
def test_tracker_indices_map_back_to_each_instances_source_frames(monkeypatch, backend):
    plan = {
        "targets": [target(0, 0, 24), target(1, 72, 96)],
        "anchors": [
            {"frame_idx": 16, "boxes": [{"obj_id": 0, "box_2d": [100, 200, 400, 500]}]},
            {"frame_idx": 80, "boxes": [{"obj_id": 1, "box_2d": [200, 500, 300, 800]}]},
        ],
    }
    clock = schedule(plan, {"fps": 24, "num_frames": 97})

    def propagate(predictor, video, frames, seeds, start):
        assert [(frames[i], oid) for i, oid, _ in seeds] == [(16, 0), (80, 1)]
        assert frames[start] in (16, 80)
        for index in reversed(range(len(frames))):
            for _, oid, box in seeds:
                yield index, oid, box

    monkeypatch.setattr(tracking, backend + "_boxes", propagate)
    result = tracking.propagate_tracks(None, backend, None, plan, clock)
    assert set(result[0]) == {f for f in clock.dense if f <= 36}
    assert set(result[1]) == {f for f in clock.dense if f >= 60}
    assert result[0][16] == pytest.approx([100, 200, 400, 500])
    assert result[1][80] == pytest.approx([200, 500, 300, 800])


def test_missing_anchor_and_duplicate_box_are_rejected():
    with pytest.raises(ValueError, match="cover"):
        Selection(
            targets=[target(0, 0, 19), target(1, 0, 19)], anchors=[{"frame_idx": 9, "obj_ids": [0]}]
        )
    box = {"obj_id": 0, "box_2d": [100, 200, 300, 400]}
    with pytest.raises(ValueError, match="one box"):
        check_ids(Boxes(boxes=[box, dict(box, box_2d=[300, 400, 500, 600])]), [0, 1])
    with pytest.raises(ValueError, match="own box"):
        check_ids(Boxes(boxes=[box, dict(box, obj_id=1)]), [0, 1])


def test_occluded_ids_allowed_and_visible_ids_required():
    plan = {"targets": [target(0, 0, 5), target(1, 7, 10)]}
    obj = {"obj_id": 1, "box_2d": [200, 300, 400, 500], "visibility": "fully_occluded"}
    value = SparseResponse(frames=[{"frame_idx": 6, "objects": [obj]}])
    validate_response(value, plan, [6])
    with pytest.raises(ValueError, match="order"):
        validate_response(value, plan, [8])
    value.frames[0].frame_idx = 1
    with pytest.raises(ValueError, match="Missing visible"):
        validate_response(value, plan, [1])
    value.frames[0].objects *= 2
    with pytest.raises(ValueError, match="unique"):
        validate_response(value, plan, [1])


def test_mask_edges_and_anchor_coordinate_conversion():
    mask = np.zeros((10, 20), dtype=bool)
    assert mask_box(mask) is None
    mask[1:6, 4:20] = True
    assert mask_box(mask) == (0.2, 0.1, 1, 0.6)
    plan = {
        "anchors": [{"frame_idx": 22, "boxes": [{"obj_id": 0, "box_2d": [100, 200, 600, 1000]}]}]
    }
    [(index, oid, xyxy)] = prompts(plan, [0, 11, 22, 33])
    assert index == 2 and oid == 0
    assert tuple(xyxy) == pytest.approx(mask_box(mask))
