---
title: Magic Hour
description: Generate AI videos and images with Magic Hour tools in LangChain Python.
integration:
  name: Magic Hour
  pypi: langchain-magic-hour
---

[Magic Hour](https://magichour.ai) is an AI video and image generation platform. One API key gives access to Sora 2, Veo 3.1, Kling 3.0, Seedance, MiniMax H3, WAN 2.2 and LTX 2.3 for video, and GPT-image, Nano Banana Pro, Seedream, Flux and Z-Image for images.

This page shows how to use the `langchain-magic-hour` tools: `MagicHourTextToVideoTool`, `MagicHourImageToVideoTool`, `MagicHourImageGenerationTool` and the `MagicHourToolkit` that bundles them.

## Overview

### Integration details

| Class | Package | Serializable | JS support | Version |
| :--- | :--- | :---: | :---: | :---: |
| `MagicHourTextToVideoTool` | [langchain-magic-hour](https://github.com/RhythmP28/langchain-magic-hour) | ❌ | ✅ (via [magic-hour-ai-provider](https://github.com/RhythmP28/magic-hour-ai-provider)) | 0.1.0 |
| `MagicHourImageToVideoTool` | [langchain-magic-hour](https://github.com/RhythmP28/langchain-magic-hour) | ❌ | ✅ | 0.1.0 |
| `MagicHourImageGenerationTool` | [langchain-magic-hour](https://github.com/RhythmP28/langchain-magic-hour) | ❌ | ✅ | 0.1.0 |

### Tool features

| Returns artifact | Native async | Return data | Pricing |
| :---: | :---: | :--- | :--- |
| ❌ | ✅ | JSON: `project_id`, `status`, `video_url` / `image_urls`, `credits_charged`, optional `downloaded_paths` | Free accounts can [claim 100 credits](https://help.magichour.ai/en/articles/12612555-understanding-credits) once per day, up to seven times in total. A 5s `wan-2.2` clip at 480p costs 120 credits. |

## Setup

Install the package:

```bash
pip install -qU langchain-magic-hour
```

### Credentials

Create a key in [Magic Hour API Keys](https://magichour.ai/developer?tab=api-keys) and set `MAGIC_HOUR_API_KEY` to its value.

```python
import getpass
import os

if not os.environ.get("MAGIC_HOUR_API_KEY"):
    os.environ["MAGIC_HOUR_API_KEY"] = getpass.getpass("Magic Hour API key:\n")
```

## Instantiation

```python
from langchain_magic_hour import MagicHourTextToVideoTool

tool = MagicHourTextToVideoTool(
    # api_key="...",          # defaults to MAGIC_HOUR_API_KEY
    # download_dir="outputs", # optionally download outputs locally
    # wait_for_completion=True,
)
```

Or get all three tools at once:

```python
from langchain_magic_hour import MagicHourToolkit

tools = MagicHourToolkit().get_tools()
```

## Invocation

### Invoke directly with args

```python
tool.invoke(
    {
        "prompt": "a corgi surfing at golden hour, cinematic",
        "model": "wan-2.2",
        "duration_seconds": 5,
        "resolution": "480p",
        "aspect_ratio": "16:9",
    }
)
```

```output
'{"project_id": "cm...", "status": "complete", "model": "wan-2.2", "video_url": "https://...mp4", "video_urls": ["https://...mp4"], "credits_charged": 120, "width": 854, "height": 480, "fps": 30}'
```

### Invoke with ToolCall

We can also invoke the tool with a model-generated `ToolCall`, in which case a `ToolMessage` is returned:

```python
model_generated_tool_call = {
    "args": {"prompt": "a lighthouse in a storm", "image_count": 2, "aspect_ratio": "16:9"},
    "id": "1",
    "name": "magic_hour_generate_image",
    "type": "tool_call",
}

from langchain_magic_hour import MagicHourImageGenerationTool

MagicHourImageGenerationTool().invoke(model_generated_tool_call)
```

```output
ToolMessage(content='{"project_id": "cm...", "status": "complete", "model": "default", "image_urls": ["https://...png", "https://...png"], "credits_charged": 10}', name='magic_hour_generate_image', tool_call_id='1')
```

### Image to video

`MagicHourImageToVideoTool` accepts a public image URL or a local file path; local files are uploaded through the Magic Hour files API automatically.

```python
from langchain_magic_hour import MagicHourImageToVideoTool

MagicHourImageToVideoTool().invoke(
    {"image_url_or_path": "./poster.png", "prompt": "slow push-in, clouds drifting"}
)
```

### Async

All tools implement `_arun` using the SDK's `AsyncClient`:

```python
await tool.ainvoke({"prompt": "rain on a window at night"})
```

## Use within an agent

```python
# pip install -qU "langchain[anthropic]" to call the model
from langchain.agents import create_agent
from langchain_magic_hour import MagicHourToolkit

agent = create_agent(
    model="claude-sonnet-4-6",
    tools=MagicHourToolkit(download_dir="outputs").get_tools(),
)

result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Make a 5 second free-tier clip of a paper boat floating down a rainy street, "
                "then generate a matching 16:9 thumbnail image.",
            }
        ]
    }
)
print(result["messages"][-1].content)
```

The tool descriptions tell the model which models are free, how much each costs per second, and which durations/resolutions are allowed, so it can pick a sensible model without extra prompting. Invalid combinations and API errors come back as `{"status": "error", ...}` JSON rather than exceptions, so the agent can retry with different arguments.

## Models

| Video model | Durations (s) | Credits/sec | Notes |
| :--- | :--- | :---: | :--- |
| `wan-2.2` | 3-10, 15 | 24 | free tier, default |
| `ltx-2.3` | 1-10, 15, 20, 25, 30 | 24 | free tier |
| `minimax-h3` | 1-30 | 24 at 480p, 48 at 720p, 72 at 1080p | free tier at 480p, up to 10s without a purchased credit pack |
| `seedance-1.5` | 4-12 | 30 | |
| `kling-2.6` | 5, 10 | 36 | |
| `kling-3.0` | 3-15 | 48 | |
| `veo3.1-lite` | 4, 6, 8, 16-56 | 48 | |
| `veo3.1` / `veo3.1-audio` | 4, 6, 8, 16-56 | 96 | audio |
| `sora-2` | 4, 8, 12, 24, 36, 48, 60 | 120 | max 720p |
| `seedance-2.x` | 4-15 / 4-30 | 96-120 | max 720p |

Image models: `default`, `gpt-image-2`, `nano-banana-pro`, `seedream-5-pro`, `flux-2-klein`, `z-image-turbo`, `qwen-edit`.

## API reference

- Package source and docstrings: https://github.com/RhythmP28/langchain-magic-hour
- Magic Hour API reference: https://docs.magichour.ai
