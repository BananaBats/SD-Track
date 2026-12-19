"""Run SD-Track or reuse the observations with another dense tracker."""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from functools import partial
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import BaseModel, Field

from .media import video_info
from .planning import Anchor, Boxes, Selection, Target, check_ids, check_visibility, plan_targets
from .results import load_json, result_for, save_json, unpack, video_digest
from .sampling import ANCHOR_HZ, grid, schedule
from .sparse import localize, visible_ids
from .structured import Box
from .tracking import check_tracker, dense_tracks, load_tracker

DEFAULT_MODEL = "gemini-3.7-flash"
LOGGER = logging.getLogger(__name__)


@contextmanager
def provider(project, model, local_vlm):
    if local_vlm:
        if project or model != DEFAULT_MODEL:
            raise ValueError("A local model cannot be combined with Vertex AI settings")
        from .qwen import Qwen

        if not Path(local_vlm).is_dir():
            raise ValueError("Pass a local Qwen3-VL model directory")
        yield Qwen(local_vlm)
        return

    from google import genai
    from google.genai import types

    from .gemini import generate

    project = project or os.getenv("GOOGLE_CLOUD_PROJECT")
    if not project:
        raise ValueError("Set GOOGLE_CLOUD_PROJECT or pass --project for Vertex AI")
    from google.auth.exceptions import GoogleAuthError
    from google.genai.errors import APIError

    try:
        with genai.Client(
            vertexai=True,
            project=project,
            location="global",
            http_options=types.HttpOptions(
                api_version="v1", timeout=300000, retry_options=types.HttpRetryOptions(attempts=3)
            ),
        ) as client:
            yield partial(generate, client, model)
    except GoogleAuthError as exc:
        raise RuntimeError("Check Application Default Credentials for Vertex AI") from exc
    except APIError as exc:
        raise RuntimeError(
            f"Vertex AI returned {exc.code} ({exc.status}) for {model}: {exc.message}"
        ) from exc


def observe(video, question, *, project=None, model=DEFAULT_MODEL, local_vlm=None):
    """Run just the language model. Its observations can be replayed on another GPU."""
    video = Path(video)
    if not question or not question.strip():
        raise ValueError("Supply a nonempty tracking question")
    info = video_info(video)
    name = Path(local_vlm).name if local_vlm else model
    with TemporaryDirectory() as tmp, provider(project, model, local_vlm) as generate:
        LOGGER.info("Planning identities and anchors with %s", name)
        plan = plan_targets(generate, video, question.strip(), info, Path(tmp))
        sparse = {}
        indices = []
        if plan["targets"]:
            indices = schedule(plan, info).sparse
            LOGGER.info("Estimating target extents at %d source frames", len(indices))
            sparse = localize(generate, video, plan, indices)
            missing = {t["obj_id"] for t in plan["targets"]} - set(sparse)
            if missing:
                raise ValueError(f"Missing sparse evidence for planned targets {sorted(missing)}")
    return {
        "video_sha256": video_digest(video),
        "video_info": info,
        "model": name,
        "plan": plan,
        "sparse_frames": indices,
        "sparse": sparse,
    }


class SavedAnchor(Boxes):
    frame_idx: int = Field(ge=0)


class SavedPlan(BaseModel):
    question: str = Field(min_length=1)
    answer_noun_phrase: str = Field(min_length=1)
    targets: list[Target]
    anchors: list[SavedAnchor]


class Observations(BaseModel):
    video_sha256: str
    video_info: dict[str, float | int]
    model: str = Field(min_length=1)
    plan: SavedPlan
    sparse_frames: list[int]
    sparse: dict[int, dict[int, Box]]


def validate_cache(data, video, info):
    """Reject mismatched videos and malformed model prompts before creating a session."""
    cache = Observations.model_validate(data)
    if (
        cache.video_sha256 != video_digest(video)
        or not isclose(cache.video_info.get("fps", 0), info["fps"], rel_tol=1e-4)
        or any(cache.video_info.get(key) != info[key] for key in ("num_frames", "width", "height"))
    ):
        raise ValueError("Cached observations belong to a different video")
    if not cache.plan.targets:
        if cache.plan.anchors or cache.sparse or cache.sparse_frames:
            raise ValueError("Found boxes for an empty plan")
        return cache.model_dump()

    anchors = []
    for anchor in cache.plan.anchors:
        ids = [b.obj_id for b in anchor.boxes]
        check_ids(anchor, ids)
        anchors.append(Anchor(frame_idx=anchor.frame_idx, obj_ids=ids))
    selection = Selection(targets=cache.plan.targets, anchors=anchors)
    allowed = grid(info, ANCHOR_HZ)
    check_visibility(selection, allowed, len(selection.targets))
    anchor_frames = [a.frame_idx for a in anchors]
    if len(anchor_frames) != len(set(anchor_frames)) or not set(anchor_frames) <= set(allowed):
        raise ValueError("Invalid saved anchor schedule")
    if set(cache.sparse) != {t.obj_id for t in selection.targets}:
        raise ValueError("Sparse IDs differ from the plan")
    plan = cache.plan.model_dump()
    if cache.sparse_frames != schedule(plan, info).sparse:
        raise ValueError("The cached frame schedule is incompatible with this video")
    for track in cache.sparse.values():
        if not track or not set(track) <= set(cache.sparse_frames):
            raise ValueError("Invalid sparse observation frame")
    for frame in cache.sparse_frames:
        if any(frame not in cache.sparse[i] for i in visible_ids(plan, frame)):
            raise ValueError(f"A visible target is missing at frame {frame}")
        boxes = [tuple(t[frame]) for t in cache.sparse.values() if frame in t]
        if len(boxes) != len(set(boxes)):
            raise ValueError(f"Distinct instances need separate boxes at {frame}")
    return cache.model_dump()


def track(
    video,
    question=None,
    *,
    checkpoint,
    project=None,
    model=DEFAULT_MODEL,
    local_vlm=None,
    tracker="sam3",
    output=None,
    observations=None,
    html=False,
):
    """Return one answer and source-frame trajectories for a clip.

    Supply a question for a new run, or pass the dictionary returned by
    observe() or the path to observations.json to reuse a prediction.
    """
    video, checkpoint = Path(video), Path(checkpoint)
    info = video_info(video)
    if (observations is None) == (question is None):
        raise ValueError("Supply either a question or saved observations")
    if observations is not None and (project or local_vlm or model != DEFAULT_MODEL):
        raise ValueError("Saved observations do not use language model settings")
    if html and (not output or video.suffix.lower() != ".mp4"):
        raise ValueError("The HTML viewer requires an output directory and an MP4 video")
    check_tracker(tracker, checkpoint)
    directory = Path(output) if output else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    original = None
    if observations is None:
        cache = observe(video, question, project=project, model=model, local_vlm=local_vlm)
    else:
        if not isinstance(observations, dict):
            original = Path(observations).resolve()
            observations = load_json(original)
        cache = validate_cache(observations, video, info)
    if directory and original != (directory / "observations.json").resolve():
        save_json(directory / "observations.json", cache)
    plan = cache["plan"]
    sparse = unpack(cache["sparse"], info["num_frames"])
    dense = {}
    if plan["targets"]:
        clock = schedule(plan, info)
        LOGGER.info(
            "Tracking %d targets on %d frames with %s",
            len(plan["targets"]),
            len(clock.dense),
            tracker,
        )
        with load_tracker(tracker, checkpoint) as predictor:
            dense = dense_tracks(predictor, tracker, video, plan, clock, sparse)
        if not dense:
            LOGGER.warning("The dense tracker returned no boxes. Using sparse observations.")
    result = result_for(video, info, plan, dense, sparse, tracker=tracker, model=cache["model"])
    if directory:
        save_json(directory / "dense.json", dense)
        save_json(directory / "tracks.json", result)
        if html:
            from .viewer import write_viewer

            write_viewer(video, result, dense, sparse, directory / "demo.html")
    return result
