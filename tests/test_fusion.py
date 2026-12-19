import pytest

from sdtrack.fusion import (
    box_iou,
    correct_sam_track,
    interpolate_stable_gaps,
    sane_yxyx,
    trajectories,
)

BOX = [100, 200, 200, 300]
PLAN = {"targets": [{"obj_id": 0}, {"obj_id": 1}]}


def test_corrects_existing_frames_and_extends_nearest_offset():
    sam = dict.fromkeys((0, 2, 4, 8, 9), BOX)
    sparse = {2: [70, 180, 200, 300], 8: [100, 210, 200, 330]}
    actual = correct_sam_track(sam, sparse)
    assert set(actual) == set(sam)
    assert actual[0] == actual[2] == sparse[2]
    assert actual[4] == pytest.approx([80, 190, 200, 310])
    assert actual[9] == actual[8] == sparse[8]


def test_threshold_is_inclusive_for_both_gates():
    small = [100, 200, 130, 300]
    assert box_iou(BOX, small) == 0.30
    assert correct_sam_track({0: BOX}, {0: small})[0] == small
    assert interpolate_stable_gaps({1: BOX, 3: small})[2] == [100, 200, 165, 300]


def test_disagreement_keeps_dense_and_does_not_bridge_the_gap():
    far = [100, 800, 150, 850]
    tracks = trajectories(PLAN, {0: {1: BOX}, 1: {2: BOX}}, {0: {1: far, 4: far}})
    assert tracks == [
        {
            "id": 0,
            "frame_ids": [1, 4],
            "bounding_boxes": [[0.2, 0.1, 0.3, 0.2], [0.8, 0.1, 0.85, 0.15]],
        }
    ]


def test_no_id_switch_between_overlapping_instances():
    far = [300, 600, 500, 900]
    tracks = trajectories(PLAN, {0: {2: BOX}, 1: {2: far}}, {0: {2: far}, 1: {2: BOX}})
    assert [tr["id"] for tr in tracks] == [0, 1]
    assert tracks[0]["bounding_boxes"] == [[0.2, 0.1, 0.3, 0.2]]


def test_clips_valid_offsets_and_reverts_collapsed_boxes():
    sam = {0: BOX, 1: [0, 0, 10, 10], 2: [0, 5, 100, 200]}
    sparse = {0: [110, 180, 190, 290]}
    corrected = correct_sam_track(sam, sparse)
    assert corrected[1] == sam[1]
    assert corrected[2] == [10, 0, 90, 190]


def test_unknown_id_rejected():
    with pytest.raises(ValueError, match="identity"):
        trajectories(PLAN, {42: {1: BOX}}, {})


@pytest.mark.parametrize("box", [[1, 2, 3], [0, 0, 0, 1], [1, 2, float("nan"), 7]])
def test_invalid_box(box):
    with pytest.raises(ValueError):
        sane_yxyx(box)
