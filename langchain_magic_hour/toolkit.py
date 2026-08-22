"""Toolkit bundling every Magic Hour tool."""

from __future__ import annotations

from typing import Any, List, Optional

from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import Field, SecretStr

from langchain_magic_hour.tools import (
    MagicHourImageGenerationTool,
    MagicHourImageToVideoTool,
    MagicHourTextToVideoTool,
)


class MagicHourToolkit(BaseToolkit):
    """Toolkit exposing Magic Hour text-to-video, image-to-video and image generation.

    .. code-block:: python

        from langchain_magic_hour import MagicHourToolkit

        toolkit = MagicHourToolkit(download_dir="outputs")
        tools = toolkit.get_tools()
    """

    api_key: Optional[SecretStr] = Field(default=None, exclude=True)
    download_dir: Optional[str] = None
    wait_for_completion: bool = True
    timeout: Optional[float] = None
    client: Any = Field(default=None, exclude=True)
    async_client: Any = Field(default=None, exclude=True)

    def get_tools(self) -> List[BaseTool]:
        common = {
            "api_key": self.api_key,
            "download_dir": self.download_dir,
            "wait_for_completion": self.wait_for_completion,
            "timeout": self.timeout,
            "client": self.client,
            "async_client": self.async_client,
        }
        return [
            MagicHourTextToVideoTool(**common),
            MagicHourImageToVideoTool(**common),
            MagicHourImageGenerationTool(**common),
        ]
