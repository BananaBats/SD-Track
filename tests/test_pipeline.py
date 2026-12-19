import json
import shutil
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pytest

from sdtrack import live
from sdtrack.__main__ import main
from sdtrack.media import read_frames, video_info
from sdtrack.planning import Boxes
from sdtrack.render import render
from sdtrack.results import load_json
from sdtrack.structured import request, swap_axes


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "subject.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 12, (160, 96))
    assert writer.isOpened()
    for i in range(25):
        writer.write(np.full((96, 160, 3), i * 10, dtype=np.uint8))
    writer.release()
    return path


def test_source_frame_indices(clip):
    images = list(read_frames(clip, [0, 2, 21]))
    assert [i for i, _ in images] == [0, 2, 21]
    assert [im.mean() for _, im in images] == pytest.approx([0, 20, 210], abs=6)


@pytest.mark.parametrize("question", ["Who picked up the glove?", "Which glove was picked up?"])
def test_external_video_end_to_end(tmp_path, clip, monkeypatch, question):
    """Real proxy, frame extraction, JSON round trip and fusion. Stub only the models."""
    checkpoint = tmp_path / "model.pt"
    checkpoint.touch()
    calls = []
    box = {"obj_id": 0, "box_2d": [100, 200, 800, 500]}
    label = "the rider" if question.startswith("Who") else "a blue glove"

    def generate(parts, schema, function):
        calls.append(function)
        if function:
            assert isinstance(parts[0], Path) and video_info(parts[0])["num_frames"] == 25
            if function in ("identify", "verify"):
                assert question in parts[1]
        if function == "identify":
            return schema(answer_noun_phrase="first guess")
        if function == "verify":
            return schema(answer_noun_phrase=label, expected_instance_count=1)
        if function == "select_anchors":
            assert label in parts[-1]
            return schema(
                targets=[
                    dict(
                        obj_id=0,
                        object_label=label,
                        visual_identity_description=label,
                        visibility_segments=[dict(first_frame_idx=0, last_frame_idx=24)],
                    )
                ],
                anchors=[dict(frame_idx=11, obj_ids=[0])],
            )
        if function == "locate_anchors":
            assert parts[-2].startswith(b"\x89PNG")
            return schema(boxes=[box])
        assert sum(isinstance(p, bytes) for p in parts) == 3
        return schema(
            frames=[
                dict(frame_idx=i, objects=[dict(box, visibility="visible")]) for i in [0, 12, 24]
            ]
        )

    @contextmanager
    def provider(*args):
        yield generate

    @contextmanager
    def tracker(*args):
        yield None

    def dense(predictor, name, video, plan, clock, sparse):
        assert name in ("sam2", "sam3")
        assert plan["anchors"][0]["frame_idx"] == 12
        assert set(sparse[0]) == {0, 12, 24}
        return {0: {i: [100, 200, 700, 500] for i in clock.dense}}

    monkeypatch.setattr(live, "provider", provider)
    monkeypatch.setattr(live, "check_tracker", lambda *args: None)
    monkeypatch.setattr(live, "load_tracker", tracker)
    monkeypatch.setattr(live, "dense_tracks", dense)
    out = tmp_path / "run"
    main([str(clip), "-q", question, "--checkpoint", str(checkpoint), "-o", str(out)])
    actual = load_json(out / "tracks.json")
    assert actual["answer"] == label
    assert actual["question"] == question
    assert actual["tracks"][0]["frame_ids"] == list(range(25))
    assert actual["tracks"][0]["bounding_boxes"][17] == [0.2, 0.1, 0.5, 0.8]
    cache = out / "observations.json"
    repeated = live.track(clip, checkpoint=checkpoint, observations=cache, tracker="sam2")
    assert actual["tracks"] == repeated["tracks"]
    in_memory = live.track(clip, checkpoint=checkpoint, observations=load_json(cache))
    assert actual == in_memory
    assert calls == ["identify", "verify", "select_anchors", "locate_anchors", None]
    if shutil.which("ffmpeg"):
        render(clip, actual, out / "preview.mp4")
        assert video_info(out / "preview.mp4") == video_info(clip)
    data = load_json(cache)
    data["video_sha256"] = "different"
    cache.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="different video"):
        live.track(clip, checkpoint=checkpoint, observations=cache)


def test_provider_coordinates_roundtrip():
    data = {"frames": [{"objects": [{"box_2d": [2, 8, 20, 90]}]}]}
    assert swap_axes(data)["frames"][0]["objects"][0]["box_2d"] == [8, 2, 90, 20]
    assert swap_axes(swap_axes(data)) == data


def test_python_api_rejects_mixed_backends(clip):
    with pytest.raises(ValueError, match="Vertex AI"):
        live.observe(clip, "Which glove?", project="unused", local_vlm="models")
    with pytest.raises(ValueError, match="Saved observations"):
        live.track(clip, checkpoint="unused", observations={}, local_vlm="models")


def test_absent_answer_skips_localization_and_propagation(clip, tmp_path, monkeypatch):
    calls = []

    @contextmanager
    def provider(*args):
        def generate(parts, schema, function):
            calls.append(function)
            if function == "identify":
                return schema(answer_noun_phrase="none")
            assert function == "verify"
            return schema(answer_noun_phrase="no matching runner", expected_instance_count=0)

        yield generate

    monkeypatch.setattr(live, "provider", provider)
    monkeypatch.setattr(live, "check_tracker", lambda *args: None)
    monkeypatch.setattr(live, "load_tracker", lambda *args: pytest.fail("unexpected SAM call"))
    output = tmp_path / "empty"
    result = live.track(clip, "Who is sprinting?", checkpoint="unused", output=output, html=True)
    assert result["tracks"] == []
    assert result["answer"] == "no matching runner"
    assert (output / "demo.html").is_file()
    cached = live.track(clip, checkpoint="unused", observations=output / "observations.json")
    assert cached == result
    assert calls == ["identify", "verify"]


def test_schema_retry_is_bounded():
    calls = []

    def invalid(parts, schema, function):
        calls.append(schema)
        return schema(boxes=[dict(obj_id=0, box_2d=[10, 20, 8, 20])])

    with pytest.raises(ValueError, match="Invalid Boxes"):
        request(invalid, [], Boxes)
    assert calls == [Boxes, Boxes]


def test_cli_rejects_unpaired_input(clip):
    with pytest.raises(SystemExit) as error:
        main([str(clip), "--question", "  ", "--observe-only"])
    assert error.value.code == 2


@pytest.mark.parametrize(
    "args",
    [
        ["--observations", "saved.json", "--project", "unused", "--checkpoint", "fake.pt"],
        [
            "--question",
            "Which car?",
            "--local-vlm",
            "local",
            "--project",
            "unused",
            "--observe-only",
        ],
        ["--question", "Which car?", "--observe-only", "--render"],
        ["--question", "Which car?"],
    ],
)
def test_cli_rejects_ambiguous_requests(clip, args):
    with pytest.raises(SystemExit) as error:
        main([str(clip), *args])
    assert error.value.code == 2
