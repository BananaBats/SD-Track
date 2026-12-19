"""Write a portable comparison viewer with no network or JS dependencies."""

import base64
import json
from pathlib import Path


def write_gallery(examples, path, *, credit=""):
    """Embed each source video once, even for several questions about one clip."""
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    videos, cases = {}, []
    for video, result, dense, sparse in examples:
        index = videos.setdefault(Path(video).resolve(), len(videos))
        cases.append({"source": index, "result": result, "dense": dense, "sparse": sparse})
    if not cases:
        raise ValueError("The viewer needs at least one result")
    path = Path(path)
    if path.resolve() in videos:
        raise ValueError("The viewer would overwrite an input video")
    media = [base64.b64encode(video.read_bytes()).decode("ascii") for video in videos]
    data = json.dumps(
        {"cases": cases, "media": media, "credit": credit},
        ensure_ascii=True,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("<", "\\u003c")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(template.replace("__SDTRACK_DATA__", data), encoding="utf-8")


def write_viewer(video, result, dense, sparse, path):
    write_gallery([(video, result, dense, sparse)], path)
