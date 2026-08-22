from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


@pytest.fixture(autouse=True)
def _api_key_env(monkeypatch):
    monkeypatch.setenv("MAGIC_HOUR_API_KEY", "test-key")


def video_response(**overrides):
    base = dict(
        id="cm_video_123",
        status="complete",
        downloads=[SimpleNamespace(url="https://cdn.magichour.ai/out.mp4", expires_at="2030")],
        credits_charged=120,
        width=854,
        height=480,
        fps=30,
        error=None,
        downloaded_paths=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def image_response(**overrides):
    base = dict(
        id="cm_img_456",
        status="complete",
        downloads=[
            SimpleNamespace(url="https://cdn.magichour.ai/a.png", expires_at="2030"),
            SimpleNamespace(url="https://cdn.magichour.ai/b.png", expires_at="2030"),
        ],
        credits_charged=10,
        error=None,
        downloaded_paths=None,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _build(async_: bool):
    m = AsyncMock if async_ else MagicMock
    client = MagicMock()
    client.v1.text_to_video.generate = m(return_value=video_response())
    client.v1.image_to_video.generate = m(return_value=video_response())
    client.v1.ai_image_generator.generate = m(return_value=image_response())
    client.v1.files.upload_urls.create = m(
        return_value=SimpleNamespace(
            items=[
                SimpleNamespace(
                    upload_url="https://upload.example/put", file_path="api-assets/x.png"
                )
            ]
        )
    )
    return client


@pytest.fixture
def sync_client():
    return _build(async_=False)


@pytest.fixture
def async_client():
    return _build(async_=True)
