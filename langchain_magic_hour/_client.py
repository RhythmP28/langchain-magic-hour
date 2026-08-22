"""Shared helpers: API-key resolution, client construction and result serialisation."""

from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional

from langchain_core.utils import convert_to_secret_str
from pydantic import SecretStr

ENV_VAR = "MAGIC_HOUR_API_KEY"


def resolve_api_key(api_key: Optional[Any]) -> SecretStr:
    """Return the key from the constructor or the MAGIC_HOUR_API_KEY environment variable."""
    if api_key is None:
        api_key = os.environ.get(ENV_VAR)
    if not api_key:
        raise ValueError(
            f"Magic Hour API key not found. Pass api_key=... or set {ENV_VAR}. "
            "Get a free key (400 credits + 100/day, no card) at https://magichour.ai/developer"
        )
    return convert_to_secret_str(api_key)


def make_sync_client(api_key: SecretStr, timeout: Optional[float] = None):
    from magic_hour import Client

    kwargs: Dict[str, Any] = {"token": api_key.get_secret_value()}
    if timeout is not None:
        kwargs["timeout"] = timeout
    return Client(**kwargs)


def make_async_client(api_key: SecretStr, timeout: Optional[float] = None):
    from magic_hour import AsyncClient

    kwargs: Dict[str, Any] = {"token": api_key.get_secret_value()}
    if timeout is not None:
        kwargs["timeout"] = timeout
    return AsyncClient(**kwargs)


def _download_urls(response: Any) -> List[str]:
    downloads = getattr(response, "downloads", None) or []
    urls = []
    for item in downloads:
        url = getattr(item, "url", None) if not isinstance(item, dict) else item.get("url")
        if url:
            urls.append(url)
    return urls


def serialize_video_result(response: Any, *, model: str) -> str:
    """Turn an SDK video project response into the JSON string returned to the LLM."""
    urls = _download_urls(response)
    error = getattr(response, "error", None)
    payload: Dict[str, Any] = {
        "project_id": getattr(response, "id", None),
        "status": getattr(response, "status", None),
        "model": model,
        "video_url": urls[0] if urls else None,
        "video_urls": urls,
        "credits_charged": getattr(response, "credits_charged", None),
        "width": getattr(response, "width", None),
        "height": getattr(response, "height", None),
        "fps": getattr(response, "fps", None),
    }
    paths = getattr(response, "downloaded_paths", None)
    if paths:
        payload["downloaded_paths"] = list(paths)
    if error is not None:
        payload["error"] = _error_to_dict(error)
    return json.dumps(payload)


def serialize_image_result(response: Any, *, model: str) -> str:
    """Turn an SDK image project response into the JSON string returned to the LLM."""
    urls = _download_urls(response)
    error = getattr(response, "error", None)
    payload: Dict[str, Any] = {
        "project_id": getattr(response, "id", None),
        "status": getattr(response, "status", None),
        "model": model,
        "image_urls": urls,
        "credits_charged": getattr(response, "credits_charged", None),
    }
    paths = getattr(response, "downloaded_paths", None)
    if paths:
        payload["downloaded_paths"] = list(paths)
    if error is not None:
        payload["error"] = _error_to_dict(error)
    return json.dumps(payload)


def _error_to_dict(error: Any) -> Any:
    if isinstance(error, dict):
        return error
    if hasattr(error, "model_dump"):
        return error.model_dump()
    return {"message": str(error)}


def serialize_exception(exc: Exception) -> str:
    """Errors are returned as JSON rather than raised so an agent can recover."""
    payload: Dict[str, Any] = {"status": "error", "error": {"message": str(exc)}}
    status_code = getattr(exc, "status_code", None)
    if status_code is not None:
        payload["error"]["status_code"] = status_code
    return json.dumps(payload)
