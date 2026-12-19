"""Offline fusion, result serialization and input checks."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .fusion import sane_yxyx, trajectories


def video_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        pending = Path(tmp.name)
        try:
            json.dump(data, tmp, ensure_ascii=False, allow_nan=False, indent=2)
            tmp.write("\n")
            tmp.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def unpack(records, count=None):
    result = {}
    for identity, track in records.items():
        for key, box in track.items():
            frame = int(key)
            if frame < 0 or (count is not None and frame >= count):
                raise ValueError(f"Frame {frame} outside the video")
            if any(not 0 <= v <= 1000 for v in box):
                raise ValueError("Observation coordinates outside [0, 1000]")
            result.setdefault(int(identity), {})[frame] = sane_yxyx(box)
    return result


def result_for(video, info, plan, dense, sparse, *, tracker, model):
    labels = {t["obj_id"]: t["object_label"] for t in plan["targets"]}
    tracks = trajectories(plan, dense, sparse)
    for track in tracks:
        track["label"] = labels[track["id"]]
    return {
        "video": video.name,
        **info,
        "question": plan["question"],
        "answer": plan["answer_noun_phrase"],
        "model": model,
        "tracker": tracker,
        "tracks": tracks,
    }
