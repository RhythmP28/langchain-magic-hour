"""LangChain tools wrapping the Magic Hour API via the official ``magic_hour`` SDK."""

from __future__ import annotations

import os
from typing import Any, Optional, Type

from langchain_core.callbacks import AsyncCallbackManagerForToolRun, CallbackManagerForToolRun
from langchain_core.tools import BaseTool
from pydantic import BaseModel, Field, SecretStr, model_validator

from langchain_magic_hour._client import (
    make_async_client,
    make_sync_client,
    resolve_api_key,
    serialize_exception,
    serialize_image_result,
    serialize_video_result,
)
from langchain_magic_hour.models import (
    ASPECT_RATIOS,
    DEFAULT_IMAGE_MODEL,
    DEFAULT_VIDEO_MODEL,
    IMAGE_MODELS,
    RESOLUTIONS,
    validate_video_request,
    video_model_table,
)

_VIDEO_MODEL_GUIDE = (
    "Credits: failed jobs are refunded automatically. Free-tier models cost 24 credits/sec "
    "(a 5s 480p wan-2.2 clip is 120 credits). Pick wan-2.2 for cheap/general clips, "
    "ltx-2.3 or minimax-h3 for longer free clips (up to 30s), kling-3.0 for high-quality "
    "motion, veo3.1 / veo3.1-audio for cinematic output with sound, sora-2 for complex "
    "scenes (720p max).\nAvailable video models (id: durations, price):\n" + video_model_table()
)

_ASPECT_TO_ORIENTATION = {"16:9": "landscape", "9:16": "portrait", "1:1": "square"}


class _BaseMagicHourTool(BaseTool):
    """Shared configuration for all Magic Hour tools."""

    api_key: Optional[SecretStr] = Field(default=None, exclude=True)
    """Magic Hour API key. Falls back to the ``MAGIC_HOUR_API_KEY`` environment variable."""
    download_dir: Optional[str] = None
    """If set, outputs are downloaded into this directory and paths are included in the result."""
    wait_for_completion: bool = True
    """Block (polling every few seconds) until the job is complete. If False, the tool
    returns immediately with ``status='queued'`` and no URLs."""
    timeout: Optional[float] = None
    """Per-request HTTP timeout in seconds passed to the SDK client."""
    client: Any = Field(default=None, exclude=True)
    """Pre-built ``magic_hour.Client``. Mainly useful for tests."""
    async_client: Any = Field(default=None, exclude=True)
    """Pre-built ``magic_hour.AsyncClient``. Mainly useful for tests."""

    @model_validator(mode="after")
    def _resolve_key(self) -> "_BaseMagicHourTool":
        if self.client is None or self.async_client is None:
            self.api_key = resolve_api_key(
                self.api_key.get_secret_value() if self.api_key is not None else None
            )
        return self

    def _sync_client(self) -> Any:
        if self.client is None:
            self.client = make_sync_client(self.api_key, self.timeout)  # type: ignore[arg-type]
        return self.client

    def _async_client(self) -> Any:
        if self.async_client is None:
            self.async_client = make_async_client(self.api_key, self.timeout)  # type: ignore[arg-type]
        return self.async_client

    def _download_kwargs(self) -> dict:
        if self.download_dir:
            os.makedirs(self.download_dir, exist_ok=True)
            return {"download_outputs": True, "download_directory": self.download_dir}
        return {"download_outputs": False}


# --------------------------------------------------------------------------- text -> video


class TextToVideoInput(BaseModel):
    """Input for :class:`MagicHourTextToVideoTool`."""

    prompt: str = Field(description="Detailed description of the video to generate.")
    model: str = Field(
        default=DEFAULT_VIDEO_MODEL,
        description="Video model id, e.g. 'wan-2.2' (free), 'ltx-2.3' (free), 'minimax-h3' "
        "(free), 'kling-3.0', 'veo3.1', 'veo3.1-audio', 'sora-2', 'seedance-2.5'.",
    )
    duration_seconds: int = Field(
        default=5, ge=1, le=60, description="Clip length in seconds. Must be allowed by the model."
    )
    resolution: str = Field(
        default="480p", description="Output resolution: '480p', '720p' or '1080p'."
    )
    aspect_ratio: str = Field(default="16:9", description="One of '16:9', '9:16', '1:1'.")
    audio: Optional[bool] = Field(
        default=None, description="Generate audio for models that support it (e.g. veo3.1-audio)."
    )
    name: Optional[str] = Field(default=None, description="Optional project name for your records.")


class MagicHourTextToVideoTool(_BaseMagicHourTool):
    """Generate a video clip from a text prompt with Magic Hour.

    Setup:
        Install ``langchain-magic-hour`` and set ``MAGIC_HOUR_API_KEY``
        (free key at https://magichour.ai/developer).

        .. code-block:: bash

            pip install -U langchain-magic-hour
            export MAGIC_HOUR_API_KEY="your-api-key"

    Instantiate:
        .. code-block:: python

            from langchain_magic_hour import MagicHourTextToVideoTool

            tool = MagicHourTextToVideoTool(download_dir="outputs")

    Invoke directly:
        .. code-block:: python

            tool.invoke({"prompt": "a corgi surfing at sunset", "model": "wan-2.2"})
            # '{"project_id": "...", "status": "complete", "video_url": "https://...", ...}'
    """

    name: str = "magic_hour_text_to_video"
    description: str = (
        "Generate a short AI video from a text prompt using Magic Hour (Sora 2, Veo 3.1, "
        "Kling 3.0, WAN 2.2, LTX 2.3, MiniMax, Seedance). Returns JSON with project_id, status, "
        "video_url and credits_charged. Rendering takes roughly 1-5 minutes. "
        "Defaults: wan-2.2, 5 seconds, 480p, 16:9 (120 credits, inside the free tier).\n"
        + _VIDEO_MODEL_GUIDE
    )
    args_schema: Type[BaseModel] = TextToVideoInput

    def _kwargs(
        self,
        prompt: str,
        model: str,
        duration_seconds: int,
        resolution: str,
        aspect_ratio: str,
        audio: Optional[bool],
        name: Optional[str],
    ) -> dict:
        _check_enum("resolution", resolution, RESOLUTIONS)
        _check_enum("aspect_ratio", aspect_ratio, ASPECT_RATIOS)
        validate_video_request(model, duration_seconds, resolution)
        kwargs: dict = {
            "end_seconds": float(duration_seconds),
            "style": {"prompt": prompt},
            "model": model,
            "resolution": resolution,
            "aspect_ratio": aspect_ratio,
            "name": name or f"langchain: {prompt[:60]}",
            "wait_for_completion": self.wait_for_completion,
            **self._download_kwargs(),
        }
        if audio is not None:
            kwargs["audio"] = audio
        return kwargs

    def _run(
        self,
        prompt: str,
        model: str = DEFAULT_VIDEO_MODEL,
        duration_seconds: int = 5,
        resolution: str = "480p",
        aspect_ratio: str = "16:9",
        audio: Optional[bool] = None,
        name: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        try:
            kwargs = self._kwargs(
                prompt, model, duration_seconds, resolution, aspect_ratio, audio, name
            )
            response = self._sync_client().v1.text_to_video.generate(**kwargs)
        except Exception as exc:  # noqa: BLE001 - surfaced to the agent as JSON
            return serialize_exception(exc)
        return serialize_video_result(response, model=model)

    async def _arun(
        self,
        prompt: str,
        model: str = DEFAULT_VIDEO_MODEL,
        duration_seconds: int = 5,
        resolution: str = "480p",
        aspect_ratio: str = "16:9",
        audio: Optional[bool] = None,
        name: Optional[str] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        try:
            kwargs = self._kwargs(
                prompt, model, duration_seconds, resolution, aspect_ratio, audio, name
            )
            response = await self._async_client().v1.text_to_video.generate(**kwargs)
        except Exception as exc:  # noqa: BLE001
            return serialize_exception(exc)
        return serialize_video_result(response, model=model)


# --------------------------------------------------------------------------- image -> video


class ImageToVideoInput(BaseModel):
    """Input for :class:`MagicHourImageToVideoTool`."""

    image_url_or_path: str = Field(
        description="Public https URL of the source image, or a local file path "
        "(png/jpg/webp) which will be uploaded first."
    )
    prompt: str = Field(description="Describe the motion / what should happen in the video.")
    model: str = Field(
        default=DEFAULT_VIDEO_MODEL,
        description="Video model id, e.g. 'wan-2.2' (free), 'kling-3.0', 'veo3.1', 'sora-2'.",
    )
    duration_seconds: int = Field(default=5, ge=1, le=60, description="Clip length in seconds.")
    resolution: str = Field(
        default="480p", description="Output resolution: '480p', '720p' or '1080p'."
    )
    audio: Optional[bool] = Field(default=None, description="Generate audio where supported.")
    name: Optional[str] = Field(default=None, description="Optional project name.")


class MagicHourImageToVideoTool(_BaseMagicHourTool):
    """Animate a still image into a video clip with Magic Hour.

    Accepts a public image URL or a local file path (uploaded through the Magic Hour
    files API before generation). See :class:`MagicHourTextToVideoTool` for setup.
    """

    name: str = "magic_hour_image_to_video"
    description: str = (
        "Animate an existing image into a short AI video using Magic Hour. Provide a public "
        "image URL or a local file path plus a prompt describing the motion. Returns JSON with "
        "project_id, status, video_url and credits_charged. Defaults: wan-2.2, 5s, 480p.\n"
        + _VIDEO_MODEL_GUIDE
    )
    args_schema: Type[BaseModel] = ImageToVideoInput

    def _kwargs(
        self,
        image_file_path: str,
        prompt: str,
        model: str,
        duration_seconds: int,
        resolution: str,
        audio: Optional[bool],
        name: Optional[str],
    ) -> dict:
        _check_enum("resolution", resolution, RESOLUTIONS)
        validate_video_request(model, duration_seconds, resolution)
        kwargs: dict = {
            "assets": {"image_file_path": image_file_path},
            "end_seconds": float(duration_seconds),
            "style": {"prompt": prompt},
            "model": model,
            "resolution": resolution,
            "name": name or f"langchain: {prompt[:60]}",
            "wait_for_completion": self.wait_for_completion,
            **self._download_kwargs(),
        }
        if audio is not None:
            kwargs["audio"] = audio
        return kwargs

    def _run(
        self,
        image_url_or_path: str,
        prompt: str,
        model: str = DEFAULT_VIDEO_MODEL,
        duration_seconds: int = 5,
        resolution: str = "480p",
        audio: Optional[bool] = None,
        name: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        try:
            client = self._sync_client()
            image_file_path = _resolve_image_sync(client, image_url_or_path)
            kwargs = self._kwargs(
                image_file_path, prompt, model, duration_seconds, resolution, audio, name
            )
            response = client.v1.image_to_video.generate(**kwargs)
        except Exception as exc:  # noqa: BLE001
            return serialize_exception(exc)
        return serialize_video_result(response, model=model)

    async def _arun(
        self,
        image_url_or_path: str,
        prompt: str,
        model: str = DEFAULT_VIDEO_MODEL,
        duration_seconds: int = 5,
        resolution: str = "480p",
        audio: Optional[bool] = None,
        name: Optional[str] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        try:
            client = self._async_client()
            image_file_path = await _resolve_image_async(client, image_url_or_path)
            kwargs = self._kwargs(
                image_file_path, prompt, model, duration_seconds, resolution, audio, name
            )
            response = await client.v1.image_to_video.generate(**kwargs)
        except Exception as exc:  # noqa: BLE001
            return serialize_exception(exc)
        return serialize_video_result(response, model=model)


# --------------------------------------------------------------------------- image generation


class ImageGenerationInput(BaseModel):
    """Input for :class:`MagicHourImageGenerationTool`."""

    prompt: str = Field(description="Detailed description of the image to generate.")
    model: str = Field(
        default=DEFAULT_IMAGE_MODEL,
        description="Image model id: " + ", ".join(f"'{m}'" for m in IMAGE_MODELS) + ".",
    )
    image_count: int = Field(default=1, ge=1, le=4, description="Number of images (1-4).")
    aspect_ratio: str = Field(default="1:1", description="One of '16:9', '9:16', '1:1'.")
    name: Optional[str] = Field(default=None, description="Optional project name.")


class MagicHourImageGenerationTool(_BaseMagicHourTool):
    """Generate images from a text prompt with Magic Hour (GPT-image, Nano Banana Pro,
    Seedream, Flux, Z-Image). See :class:`MagicHourTextToVideoTool` for setup."""

    name: str = "magic_hour_generate_image"
    description: str = (
        "Generate one or more AI images from a text prompt using Magic Hour. Models: 'default' "
        "(fast, cheapest, good for drafts), 'gpt-image-2' (best prompt following and text "
        "rendering), 'nano-banana-pro' (photoreal, strong editing), 'seedream-5-pro' "
        "(illustration/aesthetic), 'flux-2-klein' (fast, stylised), 'z-image-turbo' (very fast), "
        "'qwen-edit'. Each image costs roughly 5-50 credits depending on the model; 'default' "
        "is inside the free tier. Returns JSON with project_id, status, image_urls and "
        "credits_charged. Generation usually finishes in under a minute."
    )
    args_schema: Type[BaseModel] = ImageGenerationInput

    def _kwargs(
        self, prompt: str, model: str, image_count: int, aspect_ratio: str, name: Optional[str]
    ) -> dict:
        _check_enum("aspect_ratio", aspect_ratio, ASPECT_RATIOS)
        return {
            "image_count": image_count,
            "style": {"prompt": prompt},
            "model": model,
            "aspect_ratio": aspect_ratio,
            "orientation": _ASPECT_TO_ORIENTATION[aspect_ratio],
            "name": name or f"langchain: {prompt[:60]}",
            "wait_for_completion": self.wait_for_completion,
            **self._download_kwargs(),
        }

    def _run(
        self,
        prompt: str,
        model: str = DEFAULT_IMAGE_MODEL,
        image_count: int = 1,
        aspect_ratio: str = "1:1",
        name: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        try:
            kwargs = self._kwargs(prompt, model, image_count, aspect_ratio, name)
            response = self._sync_client().v1.ai_image_generator.generate(**kwargs)
        except Exception as exc:  # noqa: BLE001
            return serialize_exception(exc)
        return serialize_image_result(response, model=model)

    async def _arun(
        self,
        prompt: str,
        model: str = DEFAULT_IMAGE_MODEL,
        image_count: int = 1,
        aspect_ratio: str = "1:1",
        name: Optional[str] = None,
        run_manager: Optional[AsyncCallbackManagerForToolRun] = None,
    ) -> str:
        try:
            kwargs = self._kwargs(prompt, model, image_count, aspect_ratio, name)
            response = await self._async_client().v1.ai_image_generator.generate(**kwargs)
        except Exception as exc:  # noqa: BLE001
            return serialize_exception(exc)
        return serialize_image_result(response, model=model)


# --------------------------------------------------------------------------- helpers

_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "gif", "bmp"}


def _check_enum(field: str, value: str, allowed: tuple) -> None:
    if value not in allowed:
        raise ValueError(f"{field} must be one of {list(allowed)}, got {value!r}")


def _is_url(value: str) -> bool:
    return value.startswith("http://") or value.startswith("https://")


def _local_image_meta(path: str) -> tuple:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path!r} is neither an http(s) URL nor an existing local file.")
    ext = os.path.splitext(path)[1].lstrip(".").lower() or "png"
    if ext not in _IMAGE_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension {ext!r}; use one of {sorted(_IMAGE_EXTENSIONS)}"
        )
    with open(path, "rb") as fh:
        data = fh.read()
    return ext, data


def _resolve_image_sync(client: Any, image_url_or_path: str) -> str:
    """Return a value usable as ``assets.image_file_path``: a URL as-is, or an uploaded path."""
    if _is_url(image_url_or_path):
        return image_url_or_path
    ext, data = _local_image_meta(image_url_or_path)
    import httpx

    upload = client.v1.files.upload_urls.create(items=[{"extension": ext, "type_": "image"}])
    item = upload.items[0]
    with httpx.Client(timeout=120) as http:
        http.put(item.upload_url, content=data).raise_for_status()
    return item.file_path


async def _resolve_image_async(client: Any, image_url_or_path: str) -> str:
    if _is_url(image_url_or_path):
        return image_url_or_path
    ext, data = _local_image_meta(image_url_or_path)
    import httpx

    upload = await client.v1.files.upload_urls.create(items=[{"extension": ext, "type_": "image"}])
    item = upload.items[0]
    async with httpx.AsyncClient(timeout=120) as http:
        (await http.put(item.upload_url, content=data)).raise_for_status()
    return item.file_path
