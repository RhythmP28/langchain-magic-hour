"""LangChain integration for Magic Hour (https://magichour.ai) AI video and image generation."""

from langchain_magic_hour.models import IMAGE_MODELS, VIDEO_MODELS, estimate_video_credits
from langchain_magic_hour.toolkit import MagicHourToolkit
from langchain_magic_hour.tools import (
    ImageGenerationInput,
    ImageToVideoInput,
    MagicHourImageGenerationTool,
    MagicHourImageToVideoTool,
    MagicHourTextToVideoTool,
    TextToVideoInput,
)

__version__ = "0.1.0"

__all__ = [
    "MagicHourTextToVideoTool",
    "MagicHourImageToVideoTool",
    "MagicHourImageGenerationTool",
    "MagicHourToolkit",
    "TextToVideoInput",
    "ImageToVideoInput",
    "ImageGenerationInput",
    "VIDEO_MODELS",
    "IMAGE_MODELS",
    "estimate_video_credits",
    "__version__",
]
