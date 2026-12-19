import base64
import json
from pathlib import Path

import pytest

from demo import example
from sdtrack.viewer import write_gallery, write_viewer


@pytest.mark.parametrize(
    ("name", "expected_count"),
    [
        ("pair", 232),
        ("left", 116),
        ("leader", 121),
        ("follower", 121),
        ("race", 85),
        ("ridge", 121),
        ("remote_control", 543),
    ],
)
def test_saved_tracks_and_embedded_media(name, expected_count, tmp_path):
    video, result, dense, sparse = example(name)
    assert sum(len(t["frame_ids"]) for t in result["tracks"]) == expected_count
    result["question"] = "</script><script>interruption()</script>"
    output = tmp_path / "view.html"
    write_viewer(video, result, dense, sparse, output)
    html = output.read_text()
    assert result["question"] not in html
    payload = json.loads(html.split('id="predictions">')[1].split("</script>")[0])
    assert payload["cases"][0]["result"] == result
    assert "https://" not in html
    movie = payload["media"][0]
    assert base64.b64decode(movie, validate=True) == Path(video).read_bytes()


def test_multiple_queries_embed_the_source_once(tmp_path):
    output = tmp_path / "demo.html"
    write_gallery([example("pair"), example("left")], output)
    html = output.read_text()
    payload = json.loads(html.split('id="predictions">')[1].split("</script>")[0])
    assert len(payload["media"]) == 1
    assert [case["source"] for case in payload["cases"]] == [0, 0]
    assert [len(case["result"]["tracks"]) for case in payload["cases"]] == [2, 1]
    for case in payload["cases"]:
        assert case["result"]["num_frames"] == 116
        for track in case["result"]["tracks"]:
            assert track["frame_ids"] == list(range(116))
