"""Magic Hour model catalogue used for tool descriptions and input validation.

Kept in sync with https://docs.magichour.ai. The SDK's Literal types lag the live
catalogue, so model ids are passed through as plain strings.
"""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel


def _range(lo: int, hi: int) -> List[int]:
    return list(range(lo, hi + 1))


class VideoModelSpec(BaseModel):
    """Allowed durations, resolution cap and price for a Magic Hour video model."""

    durations: List[int]
    credits_per_second: int
    max_resolution: Optional[str] = None
    free: bool = False


VIDEO_MODELS: Dict[str, VideoModelSpec] = {
    # Free tier
    "wan-2.2": VideoModelSpec(durations=_range(3, 10) + [15], credits_per_second=24, free=True),
    "ltx-2.3": VideoModelSpec(
        durations=_range(1, 10) + [15, 20, 25, 30], credits_per_second=24, free=True
    ),
    "minimax-h3": VideoModelSpec(
        durations=_range(1, 30),
        credits_per_second=24,
        max_resolution="1080p",
        free=True,
    ),
    # Paid plans
    "seedance-1.5": VideoModelSpec(durations=_range(4, 12), credits_per_second=30),
    "kling-2.6": VideoModelSpec(durations=[5, 10], credits_per_second=36),
    "kling-3.0": VideoModelSpec(durations=_range(3, 15), credits_per_second=48),
    "veo3.1-lite": VideoModelSpec(
        durations=[4, 6, 8, 16, 24, 32, 40, 48, 56], credits_per_second=48
    ),
    "veo3.1": VideoModelSpec(durations=[4, 6, 8, 16, 24, 32, 40, 48, 56], credits_per_second=96),
    "veo3.1-audio": VideoModelSpec(
        durations=[4, 6, 8, 16, 24, 32, 40, 48, 56], credits_per_second=96
    ),
    "sora-2": VideoModelSpec(
        durations=[4, 8, 12, 24, 36, 48, 60], credits_per_second=120, max_resolution="720p"
    ),
    "seedance-2.0-mini": VideoModelSpec(
        durations=_range(4, 15), credits_per_second=96, max_resolution="720p"
    ),
    "seedance-2.0": VideoModelSpec(
        durations=_range(4, 15), credits_per_second=120, max_resolution="720p"
    ),
    "seedance-2.5": VideoModelSpec(
        durations=_range(4, 30), credits_per_second=120, max_resolution="720p"
    ),
}

IMAGE_MODELS: List[str] = [
    "default",
    "gpt-image-2",
    "nano-banana-pro",
    "seedream-5-pro",
    "flux-2-klein",
    "z-image-turbo",
    "qwen-edit",
]

RESOLUTIONS = ("480p", "720p", "1080p")
ASPECT_RATIOS = ("16:9", "9:16", "1:1")

DEFAULT_VIDEO_MODEL = "wan-2.2"
DEFAULT_IMAGE_MODEL = "default"


def estimate_video_credits(model: str, duration_seconds: float) -> Optional[int]:
    """Estimate at the listed base rate, or return None for an unknown model."""
    spec = VIDEO_MODELS.get(model)
    if spec is None:
        return None
    return int(spec.credits_per_second * duration_seconds)


def validate_video_request(model: str, duration_seconds: float, resolution: str) -> None:
    """Raise ValueError for duration/resolution combinations the API will reject.

    Unknown models are allowed through untouched so that new models work before this
    table is updated.
    """
    spec = VIDEO_MODELS.get(model)
    if spec is None:
        return
    if int(duration_seconds) != duration_seconds or int(duration_seconds) not in spec.durations:
        raise ValueError(
            f"Model {model!r} does not support a {duration_seconds}s clip. "
            f"Allowed durations: {spec.durations}"
        )
    if spec.max_resolution is not None:
        order = list(RESOLUTIONS)
        if resolution in order and order.index(resolution) > order.index(spec.max_resolution):
            raise ValueError(
                f"Model {model!r} supports at most {spec.max_resolution}, got {resolution!r}"
            )


def video_model_table() -> str:
    """Human/LLM readable summary of the video catalogue for tool descriptions."""
    lines = []
    for name, spec in VIDEO_MODELS.items():
        d = spec.durations
        dur = f"{d[0]}-{d[-1]}s" if d == _range(d[0], d[-1]) else ",".join(map(str, d)) + "s"
        extras = []
        if spec.free:
            extras.append("FREE tier")
        if spec.max_resolution:
            extras.append(f"max {spec.max_resolution}")
        suffix = f" ({'; '.join(extras)})" if extras else ""
        price = f"{spec.credits_per_second} credits/sec"
        if name == "minimax-h3":
            price += " at 480p, 48 at 720p, 72 at 1080p"
        lines.append(f"- {name}: {dur}, {price}{suffix}")
    return "\n".join(lines)
