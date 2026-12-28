# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.

"""Prompt enhancement (PE) for MAGI-2 inference.

Rewrites a short user prompt into the dense structured caption the video model
expects. T2V and I2V use different caption templates / JSON schemas; both render
the model JSON to readable Markdown via ``pe_markdown``.

The inference pipeline never calls it: a prompt and its image leave the machine only
if you run PE yourself, against the endpoint you choose. LLM transport is
intentionally thin: use :class:`OpenAICompatibleClient`, or subclass
:class:`LLMClient` to call whatever provider you use.
"""

from __future__ import annotations

import base64
import io
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from .pe_markdown import render_markdown
from .pe_schemas import I2V_RESPONSE_SCHEMA, T2V_RESPONSE_SCHEMA

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"

MAX_OUTPUT_TOKENS = 16384


@dataclass(frozen=True)
class TaskSpec:
    """Per-task PE configuration (template + response schema)."""

    name: str  # "t2v" | "i2v"
    template_path: Path
    response_schema_name: str
    response_schema: dict[str, Any]
    required_top_level_keys: tuple[str, ...]


T2V_TASK = TaskSpec(
    name="t2v",
    template_path=PROMPT_DIR / "t2v.md",
    response_schema_name="T2VEnhanceResult",
    response_schema=T2V_RESPONSE_SCHEMA,
    required_top_level_keys=("global_layer", "dynamic_layer"),
)

I2V_TASK = TaskSpec(
    name="i2v",
    template_path=PROMPT_DIR / "i2v.md",
    response_schema_name="I2VEnhanceResult",
    response_schema=I2V_RESPONSE_SCHEMA,
    required_top_level_keys=(
        "global_caption",
        "reference_bank",
        "shot_timeline",
        "audio_event_timeline",
        "visible_text",
        "generation_requirements",
    ),
)


def to_image_url(image: str | Image.Image) -> str:
    """Turn a PIL image or local path into a data URL; pass http(s)/data URLs through."""
    if isinstance(image, str):
        if image.startswith(("http://", "https://", "data:")):
            return image
        path = Path(image).expanduser()
        mime = {
            ".png": "image/png",
            ".webp": "image/webp",
        }.get(path.suffix.lower(), "image/jpeg")
        data = path.read_bytes()
    else:
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, format="JPEG")
        mime, data = "image/jpeg", buffer.getvalue()
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


class LLMClient(ABC):
    """LLM transport used by :class:`PromptEnhancer`.

    Implement :meth:`chat_completion` for your provider. ``messages`` follow the
    OpenAI chat format (``role`` + ``content``); ``kwargs`` may include
    ``model``, ``max_tokens``, and ``response_format``.
    """

    @abstractmethod
    def chat_completion(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        raise NotImplementedError


class OpenAICompatibleClient(LLMClient):
    """Minimal OpenAI-compatible client; provide your own :class:`LLMClient` for other backends."""

    def __init__(self, api_key: str, base_url: str, timeout: float = 180.0):
        import openai

        self.client = openai.OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def chat_completion(self, messages: list[dict[str, Any]], **kwargs: Any) -> str:
        response = self.client.chat.completions.create(messages=messages, **kwargs)
        return response.choices[0].message.content or ""


class PromptEnhancer:
    """Run the T2V / I2V PE pipeline against an :class:`LLMClient`."""

    def __init__(
        self,
        client: LLMClient,
        model: str,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
    ):
        self.client = client
        self.model = model
        self.max_output_tokens = max_output_tokens

    def enhance(self, prompt: str, image: Optional[str | Image.Image] = None) -> str:
        task = I2V_TASK if image is not None else T2V_TASK
        pe_prompt = (
            task.template_path.read_text(encoding="utf-8")
            .replace("{user_input_text}", prompt)
            .replace("{variation_seed}", "")
        )

        user_content: list[dict[str, Any]] = [{"type": "text", "text": pe_prompt}]
        if image is not None:
            user_content.append(
                {"type": "image_url", "image_url": {"url": to_image_url(image)}}
            )

        result_text = self.client.chat_completion(
            messages=[{"role": "user", "content": user_content}],
            model=self.model,
            max_tokens=self.max_output_tokens,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": task.response_schema_name,
                    "schema": task.response_schema,
                    "strict": True,
                },
            },
        )

        try:
            pe_result = json.loads(result_text)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Failed to parse {task.name} PE JSON: {exc}, response: {result_text}"
            ) from exc
        if not isinstance(pe_result, dict):
            raise ValueError(f"{task.name} PE response must be a JSON object")
        missing = [key for key in task.required_top_level_keys if key not in pe_result]
        if missing:
            raise ValueError(
                f"{task.name} PE response missing required fields {missing}: {result_text}"
            )

        return render_markdown(pe_result)
