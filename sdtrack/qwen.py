"""Optional local provider for the same prompts, validation and frame schedule."""

import io
import json
import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from .media import read_frames, video_info
from .sampling import grid
from .structured import BoxPrompt, swap_axes

LOGGER = logging.getLogger(__name__)


class Qwen:
    """Load a local Qwen3-VL snapshot. No hub or cloud calls are made."""

    def __init__(self, path):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.network = Qwen3VLForConditionalGeneration.from_pretrained(
            path,
            local_files_only=True,
            dtype=torch.bfloat16,
            device_map="cuda",
        ).eval()

    def __call__(self, parts, schema, function):
        import torch

        content, images, videos, metadata = [], [], [], []
        for part in parts:
            if isinstance(part, Path):
                info = video_info(part)
                indices = grid(info, 4)
                array = np.stack(
                    [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for _, f in read_frames(part, indices)]
                )
                videos.append(array)
                metadata.append(
                    dict(
                        fps=info["fps"], total_num_frames=info["num_frames"], frames_indices=indices
                    )
                )
                content.append({"type": "video"})
            elif isinstance(part, bytes):
                images.append(Image.open(io.BytesIO(part)).convert("RGB"))
                content.append({"type": "image"})
            else:
                message = part.render(xyxy=True) if isinstance(part, BoxPrompt) else part
                content.append({"type": "text", "text": message})
        instruction = "Return only a JSON object matching this schema. " + json.dumps(
            schema.model_json_schema(),
            separators=(",", ":"),
        )
        content.append({"type": "text", "text": instruction})
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )
        kwargs = {}
        if videos:
            kwargs.update(videos=videos, video_metadata=metadata, do_sample_frames=False)
        inputs = self.processor(
            text=[prompt],
            images=images or None,
            return_tensors="pt",
            **kwargs,
        ).to(self.network.device)
        with torch.inference_mode():
            generated = self.network.generate(**inputs, do_sample=False, max_new_tokens=4096)
        tokens = generated[0, inputs.input_ids.shape[1] :]
        raw = self.processor.decode(tokens, skip_special_tokens=True).strip()
        LOGGER.debug("%s: %s", schema.__name__, raw)
        parsed = json.loads(raw.removeprefix("```json").removesuffix("```").strip())
        return schema.model_validate(swap_axes(parsed))
