"""Render only predicted boxes, at their actual source frames."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from .media import read_frames

# BGR. Use a dark keyline so outlines remain visible on light footage.
COLORS = [(80, 246, 221), (255, 204, 75), (146, 113, 255), (179, 243, 98)]


def annotate(image, objects):
    h, w = image.shape[:2]
    thickness = max(2, round(min(h, w) / 300))
    for identity, box in objects:
        x0, y0, x1, y1 = (round(v * s) for v, s in zip(box, (w, h, w, h), strict=True))
        color = COLORS[identity % len(COLORS)]
        ink = (24, 23, 15)
        for c, t in ((ink, thickness + 2), (color, thickness)):
            cv2.rectangle(image, (x0, y0), (x1, y1), c, t, cv2.LINE_AA)
        label = f"#{identity}"
        font = cv2.FONT_HERSHEY_DUPLEX
        scale = max(0.42, min(h, w) / 1150)
        (tw, th), base = cv2.getTextSize(label, font, scale, 1)
        pad = thickness * 2
        width, height = tw + 2 * pad, th + base + 2 * pad
        left = max(0, min(w - width, x0 - thickness // 2))
        top = y0 - height if y0 >= height else y0
        cv2.rectangle(image, (left, top), (left + width, top + height), color, -1)
        cv2.putText(image, label, (left + pad, top + pad + th), font, scale, ink, 1, cv2.LINE_AA)
    return image


def render(video, result, output):
    """Encode a silent H.264 preview. The JSON remains the frame-accurate record."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install FFmpeg with libx264 to render a preview")
    output = Path(output)
    if Path(video).resolve() == output.resolve():
        raise ValueError("The output would overwrite the source video")
    output.parent.mkdir(parents=True, exist_ok=True)
    by_frame = {}
    for track in result["tracks"]:
        for index, box in zip(track["frame_ids"], track["bounding_boxes"], strict=True):
            by_frame.setdefault(index, []).append((track["id"], box))
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "preview.mp4"
        command = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{result['width']}x{result['height']}",
            "-r",
            str(result["fps"]),
            "-i",
            "pipe:0",
            "-an",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(path),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for index, image in read_frames(video, range(result["num_frames"])):
                process.stdin.write(annotate(image, by_frame.get(index, [])).tobytes())
            process.stdin.close()
            if process.wait():
                raise RuntimeError("FFmpeg failed to encode the overlay")
        path.replace(output)
