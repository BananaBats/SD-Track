"""Check the installed Google SDK's wire format without sending a request."""

import json
from functools import partial

import httpx
import pytest
from google import genai
from google.auth.exceptions import DefaultCredentialsError
from google.genai import types
from google.oauth2.credentials import Credentials

from sdtrack.gemini import generate
from sdtrack.live import DEFAULT_MODEL, provider
from sdtrack.planning import plan_targets
from sdtrack.sparse import localize


def test_missing_credentials_at_client_creation(monkeypatch):
    def no_credentials(**kwargs):
        raise DefaultCredentialsError("missing test credentials")

    monkeypatch.setattr(genai, "Client", no_credentials)
    with pytest.raises(RuntimeError, match="Application Default Credentials"):
        with provider("offline-test", DEFAULT_MODEL, None):
            pytest.fail("No client should be available")


def test_vertex_requests(tmp_path):
    from pathlib import Path

    from sdtrack.media import video_info

    video = Path(__file__).resolve().parents[1] / "examples/ridge/ridge.mp4"
    box = {"obj_id": 0, "box_2d": [100, 250, 500, 700]}
    answer = {"answer_noun_phrase": "a runner"}
    target = {
        "obj_id": 0,
        "object_label": "runner",
        "visual_identity_description": "blue vest",
        "visibility_segments": [{"first_frame_idx": 0, "last_frame_idx": 120}],
    }
    calls = []
    responses = {
        "identify": answer,
        "verify": dict(answer, expected_instance_count=1),
        "select_anchors": {"targets": [target], "anchors": [{"frame_idx": 0, "obj_ids": [0]}]},
        "locate_anchors": {"boxes": [box]},
    }

    def respond(request):
        assert "/locations/global/" in request.url.path
        data = json.loads(request.content)
        parts = data["contents"][0]["parts"]
        media = [
            p["inlineData"].get("mimeType") or p["inlineData"]["mime_type"]
            for p in parts
            if "inlineData" in p
        ]
        if "tools" in data:
            function = data["tools"][0]["functionDeclarations"][0]
            name = function["name"]
            calls.append(name)
            assert {"parametersJsonSchema", "parameters_json_schema"} & function.keys()
            assert data["toolConfig"]["functionCallingConfig"]["mode"] == "ANY"
            assert parts[0]["videoMetadata"]["fps"] == 4
            extras = {"locate_anchors": ["image/png"], "select_anchors": ["image/jpeg"]}
            assert media == ["video/mp4", *extras.get(name, [])]
            output = {"functionCall": {"name": name, "args": responses[name]}}
        else:
            calls.append("sparse")
            assert media == ["image/jpeg", "image/jpeg"]
            assert data["generationConfig"]["responseMimeType"] == "application/json"
            assert "responseJsonSchema" in data["generationConfig"]
            frames = [
                {"frame_idx": f, "objects": [dict(box, visibility="visible")]} for f in (0, 24)
            ]
            output = {"text": json.dumps({"frames": frames})}
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {"content": {"role": "model", "parts": [output]}, "finishReason": "STOP"}
                ]
            },
        )

    with genai.Client(
        vertexai=True,
        project="offline-test",
        location="global",
        credentials=Credentials("offline-test"),
        http_options=types.HttpOptions(
            api_version="v1", client_args={"transport": httpx.MockTransport(respond)}
        ),
    ) as client:
        call = partial(generate, client, "gemini-3.7-flash")
        plan = plan_targets(call, video, "Who finishes first?", video_info(video), tmp_path)
        sparse = localize(call, video, plan, [0, 24])
    assert sparse == {0: {0: box["box_2d"], 24: box["box_2d"]}}
    assert calls == [*responses, "sparse"]
