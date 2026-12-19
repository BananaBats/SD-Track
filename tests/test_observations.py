from pathlib import Path

import pytest

from demo import CASES, EXAMPLES
from sdtrack.live import validate_cache
from sdtrack.media import video_info
from sdtrack.results import load_json
from sdtrack.sparse import build_prompt


@pytest.mark.parametrize("name", [key for key in CASES if key != "remote_control"])
def test_example_can_skip_the_language_model(name):
    case = EXAMPLES / CASES[name]
    video = (
        EXAMPLES / Path(CASES[name]).parts[0] / load_json(case / "expected_tracks.json")["video"]
    )
    cache = load_json(case / "observations.json")
    checked = validate_cache(cache, video, video_info(video))
    assert checked["plan"] == cache["plan"]
    assert checked["sparse_frames"] == cache["sparse_frames"]


def test_no_anchor_coordinates_in_sparse_request():
    cache = load_json(EXAMPLES / "snowfield/left/observations.json")
    prompt = build_prompt(cache["plan"], [0, 24])
    for text in (prompt.render(), prompt.render(xyxy=True)):
        assert "anchors" not in text
        assert "visual_identity_description" in text
        assert cache["plan"]["question"] not in text


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda c: c.pop("plan"), "plan"),
        (lambda c: c["sparse"]["0"].pop("24"), "visible target"),
        (lambda c: c["sparse_frames"].pop(), "schedule"),
        (lambda c: c["sparse"].update({"2": {}}), "Sparse IDs"),
        (lambda c: c["sparse"]["0"].update({"0": [60, 30, 10, 90]}), "positive-area"),
        (lambda c: c["video_info"].update(width=1), "different video"),
        (lambda c: c["video_info"].pop("fps"), "different video"),
        (lambda c: c["video_info"].update(fps=15), "different video"),
    ],
)
def test_invalid_cache_rejected_before_tracking(edit, message):
    video = EXAMPLES / "ridge/ridge.mp4"
    cache = load_json(EXAMPLES / "ridge/observations.json")
    edit(cache)
    with pytest.raises(ValueError, match=message):
        validate_cache(cache, video, video_info(video))


def test_cached_boxes_must_distinguish_targets():
    video = EXAMPLES / "snowfield/pass.mp4"
    cache = load_json(EXAMPLES / "snowfield/pair/observations.json")
    shared = set(cache["sparse"]["0"]) & set(cache["sparse"]["1"])
    frame = min(shared, key=int)
    cache["sparse"]["1"][frame] = cache["sparse"]["0"][frame]
    with pytest.raises(ValueError, match="separate boxes"):
        validate_cache(cache, video, video_info(video))
