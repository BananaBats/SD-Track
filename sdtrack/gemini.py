"""Gemini function calls for planning and structured JSON for sparse boxes."""

from pathlib import Path

from google.genai import types

from .structured import BoxPrompt


def as_part(item):
    if isinstance(item, Path):
        part = types.Part.from_bytes(data=item.read_bytes(), mime_type="video/mp4")
        part.video_metadata = types.VideoMetadata(fps=4.0)
        return part
    if isinstance(item, bytes):
        mime = "image/png" if item.startswith(b"\x89PNG") else "image/jpeg"
        return types.Part.from_bytes(data=item, mime_type=mime)
    message = item.render() if isinstance(item, BoxPrompt) else item
    return types.Part.from_text(text=message.strip())


def generate(client, model, parts, schema, function):
    if function:
        declaration = types.FunctionDeclaration(
            name=function,
            parameters_json_schema=schema.model_json_schema(),
        )
        config = types.GenerateContentConfig(
            temperature=0,
            tools=[types.Tool(function_declarations=[declaration])],
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode="ANY",
                    allowed_function_names=[function],
                )
            ),
        )
    else:
        config = types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=32768,
            response_mime_type="application/json",
            response_json_schema=schema.model_json_schema(),
        )
    response = client.models.generate_content(
        model=model,
        contents=[types.Content(role="user", parts=[as_part(p) for p in parts])],
        config=config,
    )
    if function:
        calls = response.function_calls or []
        if len(calls) != 1 or calls[0].name != function:
            raise ValueError(f"Call {function} exactly once")
        return schema.model_validate(calls[0].args)
    return schema.model_validate_json(response.text or "")
