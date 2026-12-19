"""A retry uses a second seed from the same frame, without changing the model cache."""

from copy import deepcopy

import pytest

from sdtrack import tracking
from sdtrack.sampling import schedule

LEFT = [50, 60, 160, 170]
RIGHT = [80, 540, 150, 720]


def run(monkeypatch, sparse, first, second):
    plan = {
        "targets": [
            {"obj_id": i, "visibility_segments": [{"first_frame_idx": 0, "last_frame_idx": 60}]}
            for i in sparse
        ],
        "anchors": [
            {
                "frame_idx": 30,
                "boxes": [{"obj_id": i, "box_2d": [v + i for v in LEFT]} for i in sparse],
            }
        ],
    }
    original = deepcopy(plan)
    clock = schedule(plan, {"num_frames": 61, "fps": 30})
    calls = []

    def propagate(predictor, tracker, video, current, timing):
        assert timing is clock
        calls.append(current["anchors"])
        return deepcopy(first if len(calls) == 1 else second)

    monkeypatch.setattr(tracking, "propagate_tracks", propagate)
    chosen = tracking.dense_tracks(None, "sam3", None, plan, clock, sparse)
    assert plan == original
    return chosen, calls


def test_retry_changes_only_the_disputed_track(monkeypatch):
    original = {0: {0: LEFT, 30: LEFT, 60: LEFT}, 1: {0: LEFT, 30: LEFT, 60: LEFT}}
    alternative = {0: {0: RIGHT, 30: RIGHT, 60: RIGHT}, 1: {0: RIGHT, 60: RIGHT}}
    refs = {0: {0: RIGHT, 30: RIGHT, 60: RIGHT}, 1: {0: LEFT, 30: LEFT, 60: LEFT}}
    chosen, calls = run(monkeypatch, refs, original, alternative)
    assert len(calls) == 2
    assert calls[1][0]["frame_idx"] == 30
    assert calls[1][0]["boxes"][0]["box_2d"] == RIGHT
    assert calls[1][0]["boxes"][1] == calls[0][0]["boxes"][1]
    assert chosen == {0: alternative[0], 1: original[1]}


@pytest.mark.parametrize("new", [{}, {0: {30: RIGHT}}, {0: {0: LEFT, 30: RIGHT}}])
def test_a_prompt_cannot_vote_for_itself(monkeypatch, new):
    original = {0: {0: LEFT, 30: LEFT, 60: LEFT}}
    refs = {0: {0: LEFT, 30: RIGHT, 60: RIGHT}}
    chosen, calls = run(monkeypatch, refs, original, new)
    assert len(calls) == 2
    assert chosen == original


@pytest.mark.parametrize("refs", [{30: RIGHT}, {0: LEFT, 30: RIGHT}, {0: RIGHT, 30: LEFT}])
def test_skip_retry_if_no_conflict_or_no_possible_improvement(monkeypatch, refs):
    original = {0: {0: LEFT, 30: LEFT}}
    chosen, calls = run(monkeypatch, {0: refs}, original, {})
    assert len(calls) == 1
    assert chosen == original


def test_retry_does_not_reuse_another_instances_prompt(monkeypatch):
    plan = {
        "anchors": [
            {
                "frame_idx": 30,
                "boxes": [
                    {"obj_id": 0, "box_2d": LEFT},
                    {"obj_id": 1, "box_2d": RIGHT},
                ],
            }
        ]
    }
    calls = []

    def propagate(*args):
        calls.append(args)
        return {}

    monkeypatch.setattr(tracking, "propagate_tracks", propagate)
    swapped = {0: {30: RIGHT, 60: RIGHT}, 1: {30: LEFT, 60: LEFT}}
    assert tracking.dense_tracks(None, "sam2", None, plan, None, swapped) == {}
    assert len(calls) == 1
