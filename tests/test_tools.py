import json
from unittest.mock import MagicMock, patch

import pytest

from langchain_magic_hour import (
    MagicHourImageGenerationTool,
    MagicHourImageToVideoTool,
    MagicHourTextToVideoTool,
    MagicHourToolkit,
)
from tests.conftest import image_response, video_response

# ----------------------------------------------------------------------------- text to video


def test_text_to_video_sync(sync_client):
    tool = MagicHourTextToVideoTool(client=sync_client, async_client=MagicMock())
    out = json.loads(tool.invoke({"prompt": "a corgi surfing"}))

    assert out == {
        "project_id": "cm_video_123",
        "status": "complete",
        "model": "wan-2.2",
        "video_url": "https://cdn.magichour.ai/out.mp4",
        "video_urls": ["https://cdn.magichour.ai/out.mp4"],
        "credits_charged": 120,
        "width": 854,
        "height": 480,
        "fps": 30,
    }
    kwargs = sync_client.v1.text_to_video.generate.call_args.kwargs
    assert kwargs["end_seconds"] == 5.0
    assert kwargs["style"] == {"prompt": "a corgi surfing"}
    assert kwargs["model"] == "wan-2.2"
    assert kwargs["resolution"] == "480p"
    assert kwargs["aspect_ratio"] == "16:9"
    assert kwargs["wait_for_completion"] is True
    assert kwargs["download_outputs"] is False
    assert "audio" not in kwargs


async def test_text_to_video_async(async_client):
    tool = MagicHourTextToVideoTool(client=MagicMock(), async_client=async_client)
    out = json.loads(
        await tool.ainvoke(
            {
                "prompt": "rain on a window",
                "model": "kling-3.0",
                "duration_seconds": 8,
                "resolution": "1080p",
                "aspect_ratio": "9:16",
                "audio": True,
            }
        )
    )
    assert out["project_id"] == "cm_video_123"
    kwargs = async_client.v1.text_to_video.generate.call_args.kwargs
    assert kwargs["model"] == "kling-3.0"
    assert kwargs["end_seconds"] == 8.0
    assert kwargs["resolution"] == "1080p"
    assert kwargs["aspect_ratio"] == "9:16"
    assert kwargs["audio"] is True


def test_text_to_video_download_dir(sync_client, tmp_path):
    target = tmp_path / "out"
    sync_client.v1.text_to_video.generate.return_value = video_response(
        downloaded_paths=[str(target / "out.mp4")]
    )
    tool = MagicHourTextToVideoTool(
        client=sync_client, async_client=MagicMock(), download_dir=str(target)
    )
    out = json.loads(tool.invoke({"prompt": "x"}))

    assert target.is_dir()
    assert out["downloaded_paths"] == [str(target / "out.mp4")]
    kwargs = sync_client.v1.text_to_video.generate.call_args.kwargs
    assert kwargs["download_outputs"] is True
    assert kwargs["download_directory"] == str(target)


def test_text_to_video_rejects_bad_duration(sync_client):
    tool = MagicHourTextToVideoTool(client=sync_client, async_client=MagicMock())
    out = json.loads(tool.invoke({"prompt": "x", "model": "kling-2.6", "duration_seconds": 7}))
    assert out["status"] == "error"
    assert "kling-2.6" in out["error"]["message"]
    sync_client.v1.text_to_video.generate.assert_not_called()


def test_text_to_video_rejects_resolution_above_cap(sync_client):
    tool = MagicHourTextToVideoTool(client=sync_client, async_client=MagicMock())
    out = json.loads(
        tool.invoke(
            {"prompt": "x", "model": "sora-2", "duration_seconds": 4, "resolution": "1080p"}
        )
    )
    assert out["status"] == "error"
    assert "720p" in out["error"]["message"]


def test_unknown_model_passes_through(sync_client):
    tool = MagicHourTextToVideoTool(client=sync_client, async_client=MagicMock())
    out = json.loads(
        tool.invoke({"prompt": "x", "model": "brand-new-model", "duration_seconds": 7})
    )
    assert out["status"] == "complete"
    assert sync_client.v1.text_to_video.generate.call_args.kwargs["model"] == "brand-new-model"


def test_sdk_error_is_returned_as_json(sync_client):
    class FakeApiError(Exception):
        status_code = 402

    sync_client.v1.text_to_video.generate.side_effect = FakeApiError("insufficient credits")
    tool = MagicHourTextToVideoTool(client=sync_client, async_client=MagicMock())
    out = json.loads(tool.invoke({"prompt": "x"}))
    assert out == {
        "status": "error",
        "error": {"message": "insufficient credits", "status_code": 402},
    }


def test_failed_job_includes_error(sync_client):
    sync_client.v1.text_to_video.generate.return_value = video_response(
        status="error", downloads=[], error={"code": "content_policy", "message": "blocked"}
    )
    tool = MagicHourTextToVideoTool(client=sync_client, async_client=MagicMock())
    out = json.loads(tool.invoke({"prompt": "x"}))
    assert out["status"] == "error"
    assert out["video_url"] is None
    assert out["error"]["code"] == "content_policy"


# ----------------------------------------------------------------------------- image to video


def test_image_to_video_with_url(sync_client):
    tool = MagicHourImageToVideoTool(client=sync_client, async_client=MagicMock())
    out = json.loads(
        tool.invoke(
            {"image_url_or_path": "https://example.com/cat.png", "prompt": "the cat blinks"}
        )
    )
    assert out["video_url"] == "https://cdn.magichour.ai/out.mp4"
    kwargs = sync_client.v1.image_to_video.generate.call_args.kwargs
    assert kwargs["assets"] == {"image_file_path": "https://example.com/cat.png"}
    assert kwargs["style"] == {"prompt": "the cat blinks"}
    sync_client.v1.files.upload_urls.create.assert_not_called()


def test_image_to_video_uploads_local_file(sync_client, tmp_path):
    img = tmp_path / "cat.jpg"
    img.write_bytes(b"\xff\xd8fakejpeg")
    tool = MagicHourImageToVideoTool(client=sync_client, async_client=MagicMock())

    with patch("httpx.Client") as http_cls:
        http = http_cls.return_value.__enter__.return_value
        out = json.loads(tool.invoke({"image_url_or_path": str(img), "prompt": "zoom in"}))

    assert out["status"] == "complete"
    sync_client.v1.files.upload_urls.create.assert_called_once_with(
        items=[{"extension": "jpg", "type_": "image"}]
    )
    http.put.assert_called_once_with("https://upload.example/put", content=b"\xff\xd8fakejpeg")
    kwargs = sync_client.v1.image_to_video.generate.call_args.kwargs
    assert kwargs["assets"] == {"image_file_path": "api-assets/x.png"}


async def test_image_to_video_async_uploads_local_file(async_client, tmp_path):
    img = tmp_path / "cat.png"
    img.write_bytes(b"png")
    tool = MagicHourImageToVideoTool(client=MagicMock(), async_client=async_client)

    with patch("httpx.AsyncClient") as http_cls:
        http = http_cls.return_value.__aenter__.return_value
        http.put = MagicMock()
        from unittest.mock import AsyncMock

        http.put = AsyncMock(return_value=MagicMock())
        out = json.loads(await tool.ainvoke({"image_url_or_path": str(img), "prompt": "pan"}))

    assert out["project_id"] == "cm_video_123"
    async_client.v1.files.upload_urls.create.assert_awaited_once()
    http.put.assert_awaited_once()
    assert async_client.v1.image_to_video.generate.call_args.kwargs["assets"] == {
        "image_file_path": "api-assets/x.png"
    }


def test_image_to_video_missing_file(sync_client):
    tool = MagicHourImageToVideoTool(client=sync_client, async_client=MagicMock())
    out = json.loads(tool.invoke({"image_url_or_path": "/nope/missing.png", "prompt": "x"}))
    assert out["status"] == "error"
    assert "missing.png" in out["error"]["message"]


# ----------------------------------------------------------------------------- image generation


def test_image_generation_sync(sync_client):
    tool = MagicHourImageGenerationTool(client=sync_client, async_client=MagicMock())
    out = json.loads(
        tool.invoke({"prompt": "a lighthouse", "image_count": 2, "aspect_ratio": "16:9"})
    )
    assert out == {
        "project_id": "cm_img_456",
        "status": "complete",
        "model": "default",
        "image_urls": ["https://cdn.magichour.ai/a.png", "https://cdn.magichour.ai/b.png"],
        "credits_charged": 10,
    }
    kwargs = sync_client.v1.ai_image_generator.generate.call_args.kwargs
    assert kwargs["image_count"] == 2
    assert kwargs["aspect_ratio"] == "16:9"
    assert kwargs["orientation"] == "landscape"
    assert kwargs["model"] == "default"


async def test_image_generation_async(async_client):
    async_client.v1.ai_image_generator.generate.return_value = image_response(
        downloaded_paths=["outputs/a.png", "outputs/b.png"]
    )
    tool = MagicHourImageGenerationTool(
        client=MagicMock(), async_client=async_client, download_dir="outputs"
    )
    out = json.loads(await tool.ainvoke({"prompt": "a lighthouse", "model": "nano-banana-pro"}))
    assert out["model"] == "nano-banana-pro"
    assert out["downloaded_paths"] == ["outputs/a.png", "outputs/b.png"]


def test_image_generation_invalid_aspect_ratio(sync_client):
    tool = MagicHourImageGenerationTool(client=sync_client, async_client=MagicMock())
    out = json.loads(tool.invoke({"prompt": "x", "aspect_ratio": "4:3"}))
    assert out["status"] == "error"
    sync_client.v1.ai_image_generator.generate.assert_not_called()


def test_image_count_validated_by_schema(sync_client):
    tool = MagicHourImageGenerationTool(client=sync_client, async_client=MagicMock())
    with pytest.raises(Exception):
        tool.invoke({"prompt": "x", "image_count": 9})


# ----------------------------------------------------------------------------- config / toolkit


def test_api_key_from_env(monkeypatch):
    with patch("langchain_magic_hour.tools.make_sync_client") as mk:
        mk.return_value = MagicMock()
        mk.return_value.v1.text_to_video.generate.return_value = video_response()
        tool = MagicHourTextToVideoTool()
        assert tool.api_key.get_secret_value() == "test-key"
        tool.invoke({"prompt": "x"})
        mk.assert_called_once()
        assert mk.call_args.args[0].get_secret_value() == "test-key"


def test_api_key_from_constructor_overrides_env():
    tool = MagicHourTextToVideoTool(api_key="ctor-key")
    assert tool.api_key.get_secret_value() == "ctor-key"
    assert "ctor-key" not in repr(tool)


def test_missing_api_key(monkeypatch):
    monkeypatch.delenv("MAGIC_HOUR_API_KEY")
    with pytest.raises(ValueError, match="MAGIC_HOUR_API_KEY"):
        MagicHourTextToVideoTool()


def test_async_client_built_lazily_with_sdk(monkeypatch):
    with patch("langchain_magic_hour.tools.make_async_client") as mk:
        tool = MagicHourImageGenerationTool()
        tool._async_client()
        mk.assert_called_once()


def test_toolkit_returns_three_tools(sync_client):
    toolkit = MagicHourToolkit(client=sync_client, async_client=MagicMock(), download_dir="out")
    tools = toolkit.get_tools()
    assert [t.name for t in tools] == [
        "magic_hour_text_to_video",
        "magic_hour_image_to_video",
        "magic_hour_generate_image",
    ]
    assert all(t.download_dir == "out" for t in tools)
    assert all(t.client is sync_client for t in tools)


def test_tool_schemas_are_llm_friendly():
    for cls in (MagicHourTextToVideoTool, MagicHourImageToVideoTool, MagicHourImageGenerationTool):
        tool = cls(api_key="k")
        schema = tool.args_schema.model_json_schema()
        assert "prompt" in schema["properties"]
        assert "credits" in tool.description
        assert len(tool.description) < 4000
