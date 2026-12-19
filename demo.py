"""Fuse saved predictions and write an offline HTML viewer."""

import argparse
import math
from pathlib import Path

from sdtrack.results import load_json, result_for, save_json, unpack, video_digest
from sdtrack.viewer import write_gallery

EXAMPLES = Path(__file__).resolve().parent / "examples"
CASES = {
    "pair": "snowfield/pair",
    "left": "snowfield/left",
    "leader": "trail/leader",
    "follower": "trail/follower",
    "race": "race",
    "ridge": "ridge",
    "remote_control": "remote_control",
}
CREDIT = (
    "The dogs and athletes are synthetic. The remote control clip is from Perception Test, "
    "© 2022 DeepMind Technologies Limited, CC BY 4.0. Boxes are model predictions."
)


def check_tracks(actual, expected):
    if len(actual) != len(expected):
        raise ValueError("The number of tracks differs from the reference")
    for i, track in enumerate(actual):
        other = expected[i]
        if track["id"] != other["id"] or track["frame_ids"] != other["frame_ids"]:
            raise ValueError("Track identity or frame indices differ from the reference")
        if len(track["bounding_boxes"]) != len(other["bounding_boxes"]):
            raise ValueError("The number of boxes differs from the reference")
        for j, box in enumerate(track["bounding_boxes"]):
            reference = other["bounding_boxes"][j]
            if len(reference) != 4 or not all(
                math.isclose(x, reference[k], abs_tol=1e-9, rel_tol=0) for k, x in enumerate(box)
            ):
                raise ValueError(f"Box differs from the reference: {box} vs {reference}")


def example(name):
    folder = EXAMPLES / CASES[name]
    observations = load_json(folder / "observations.json")
    expected = load_json(folder / "expected_tracks.json")
    if name == "remote_control":
        # The published validation archive predates the standalone video interface.
        query = load_json(folder / "query.json")
        expected = expected[query["video_id"]]["grounded_question"][query["question_id"]]
        video = folder / (query["video_id"] + ".mp4")
        info = {"num_frames": 557, "width": 1920, "height": 1080, "fps": 30.023}
        plan = load_json(folder / "plan.json")
        dense, sparse = observations["sam3"], observations["gemini"]
        tracker, model = "sam3", "gemini-3.7-flash"
    else:
        video = EXAMPLES / Path(CASES[name]).parts[0] / expected["video"]
        if video_digest(video) != observations["video_sha256"]:
            raise ValueError(f"The source video has changed: {video}")
        info, plan = observations["video_info"], observations["plan"]
        dense, sparse = load_json(folder / "dense.json"), observations["sparse"]
        tracker, model = expected["tracker"], observations["model"]
        expected = expected["tracks"]
    dense, sparse = unpack(dense, info["num_frames"]), unpack(sparse, info["num_frames"])
    result = result_for(video, info, plan, dense, sparse, tracker=tracker, model=model)
    check_tracks(result["tracks"], expected)
    return video, result, dense, sparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--example", choices=CASES, help="replay only one question")
    parser.add_argument("--output", type=Path, help="destination for the HTML and track files")
    args = parser.parse_args()
    output = args.output or Path("outputs") / (args.example or "")
    if EXAMPLES == output.resolve() or EXAMPLES in output.resolve().parents:
        parser.error("choose an output directory outside the bundled examples")
    examples = []
    for name in [args.example] if args.example else CASES:
        item = example(name)
        examples.append(item)
        result = item[1]
        directory = output if args.example else output / name
        save_json(directory / "tracks.json", result)
        count = sum(len(track["frame_ids"]) for track in result["tracks"])
        print(f"{name} · {count} boxes verified · {result['question']}")

    write_gallery(examples, output / "demo.html", credit=CREDIT)
    print(f"Open {output / 'demo.html'} to inspect the tracks.")


if __name__ == "__main__":
    main()
