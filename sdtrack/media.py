"""Read original frames in presentation order and build the labeled planning proxy."""

import math
from pathlib import Path

import cv2
import numpy as np


def video_info(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    capture = cv2.VideoCapture(str(path))
    try:
        info = {
            "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": capture.get(cv2.CAP_PROP_FPS),
        }
    finally:
        capture.release()
    if not all(math.isfinite(value) and value > 0 for value in info.values()):
        raise ValueError(f"Could not read video metadata from {path}")
    return info


def read_frames(path, indices):
    """Yield (source index, BGR image) in decode order, without seeking to keyframes."""
    wanted = set(indices)
    if not wanted:
        return
    capture = cv2.VideoCapture(str(path))
    try:
        for index in range(max(wanted) + 1):
            if not capture.grab():
                raise ValueError(f"Video decode stopped at source frame {index}")
            if index in wanted:
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError(f"Could not retrieve source frame {index}")
                yield index, frame
    finally:
        capture.release()


def encode(frame, extension):
    ok, data = cv2.imencode(extension, frame)
    if not ok:
        raise ValueError(f"Failed to encode a frame as {extension}")
    return data.tobytes()


def anchor_sheet(video, allowed, info):
    """Show the planner source indices next to a sample of eligible anchors."""
    slots = np.linspace(0, len(allowed) - 1, min(len(allowed), 12), dtype=int)
    indices = [allowed[i] for i in slots]
    cols = min(len(indices), 4)
    rows = math.ceil(len(indices) / cols)
    scale = min(320 / info["width"], 240 / info["height"])
    w, h = (max(1, round(info[key] * scale)) for key in ("width", "height"))
    sheet = np.zeros((rows * (h + 30), cols * w, 3), dtype=np.uint8)
    for slot, (index, frame) in enumerate(read_frames(video, indices)):
        row, col = divmod(slot, cols)
        x, y = col * w, row * (h + 30)
        sheet[y : y + h, x : x + w] = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
        cv2.putText(
            sheet,
            str(index),
            (x + 7, y + h + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
    return encode(sheet, ".jpg")


def labeled_proxy(video, destination, info):
    count = info["num_frames"]
    indices = np.linspace(0, count - 1, min(count, 192), dtype=np.int64)
    scale = min(1.0, 512 / max(info["width"], info["height"]))
    size = tuple(max(2, 2 * round(info[key] * scale / 2)) for key in ("width", "height"))
    writer = cv2.VideoWriter(str(destination), cv2.VideoWriter_fourcc(*"mp4v"), 6.0, size)
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not encode the planning video")
        for index, frame in read_frames(video, indices):
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            label = f"orig_frame={index}"
            for color, width in [((0, 0, 0), 4), ((255, 255, 255), 2)]:
                cv2.putText(
                    frame,
                    label,
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    width,
                    cv2.LINE_AA,
                )
            writer.write(frame)
    finally:
        writer.release()
    return destination
