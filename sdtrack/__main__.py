"""Answer a tracking question with normalized box trajectories."""

import argparse
import logging
import shutil
import sys
from pathlib import Path

from .results import save_json


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sdtrack", description=__doc__)
    parser.add_argument("video", type=Path, help="local video file")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("-q", "--question", help="which instance(s) should be tracked?")
    source.add_argument("--observations", type=Path, help="reuse a saved observations.json offline")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("outputs/run"),
        help="result directory (default: outputs/run)",
    )
    parser.add_argument("--project", help="Vertex AI project (default: GOOGLE_CLOUD_PROJECT)")
    parser.add_argument(
        "--local-vlm", type=Path, help="local Qwen3-VL-8B-Instruct snapshot, bypassing Vertex AI"
    )
    parser.add_argument("--model", help="Gemini model (default: gemini-3.7-flash)")
    parser.add_argument(
        "--tracker",
        choices=("sam3", "sam2"),
        default="sam3",
        help="sam3 (default) or SAM 2.1 Hiera Small",
    )
    parser.add_argument("--checkpoint", type=Path, help="local tracker weights")
    parser.add_argument(
        "--observe-only",
        action="store_true",
        help="save language model predictions and stop before GPU tracking",
    )
    parser.add_argument(
        "--render", action="store_true", help="also write an annotated MP4 (requires FFmpeg)"
    )
    parser.add_argument(
        "--html",
        action="store_true",
        help="write a self-contained comparison viewer (H.264 MP4 input)",
    )
    args = parser.parse_args(argv)
    if args.question is not None and not args.question.strip():
        parser.error("provide a nonempty question")
    if args.observations and (args.project or args.model or args.local_vlm or args.observe_only):
        parser.error(
            "--observations bypasses language model inference. Omit model options and --observe-only"
        )
    if args.local_vlm and (args.project or args.model):
        parser.error("--local-vlm conflicts with --project and --model")
    if args.observe_only and (args.checkpoint or args.render or args.html):
        parser.error("--observe-only does not use --checkpoint, --html or --render")
    if not args.observe_only and not args.checkpoint:
        parser.error("pass --checkpoint for tracking or --observe-only to save observations")
    if not args.video.is_file():
        parser.error(f"video not found: {args.video}")
    if args.html and args.video.suffix.lower() != ".mp4":
        parser.error("--html requires an MP4 input")
    if args.render and (args.output / "overlay.mp4").resolve() == args.video.resolve():
        parser.error("the overlay would overwrite the input video")
    if args.render and not shutil.which("ffmpeg"):
        parser.error("install FFmpeg with libx264 to use --render")
    logging.basicConfig(format="%(message)s", level=logging.WARNING)
    logging.getLogger("sdtrack").setLevel(logging.INFO)
    try:
        from .live import DEFAULT_MODEL, observe, track

        model = args.model or DEFAULT_MODEL
        if args.observe_only:
            args.output.mkdir(parents=True, exist_ok=True)
            cache = observe(
                args.video,
                args.question,
                project=args.project,
                model=model,
                local_vlm=args.local_vlm,
            )
            path = args.output / "observations.json"
            save_json(path, cache)
            print(f"Saved observations to {path}")
            return
        result = track(
            args.video,
            args.question,
            project=args.project,
            model=model,
            local_vlm=args.local_vlm,
            checkpoint=args.checkpoint,
            tracker=args.tracker,
            output=args.output,
            observations=args.observations,
            html=args.html,
        )
        print(result["answer"])
        count = len(result["tracks"])
        noun = "track" if count == 1 else "tracks"
        print(f"{count} {noun} saved to {args.output / 'tracks.json'}")
        if args.html:
            print(f"Open {args.output / 'demo.html'} to compare boxes.")
        if args.render:
            from .render import render

            render(args.video, result, args.output / "overlay.mp4")
            print(f"Saved {args.output / 'overlay.mp4'}")
    except ImportError as exc:
        parser.exit(1, f"Missing inference dependency: {exc}. See the README installation steps.\n")
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"sdtrack: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
