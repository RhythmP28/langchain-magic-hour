"""Live demo: run the Magic Hour toolkit inside a LangChain agent.

Requires MAGIC_HOUR_API_KEY and ANTHROPIC_API_KEY (or change the model below).

    uv run --with "langchain[anthropic]" examples/agent_demo.py
"""

import os
import sys

from langchain_magic_hour import MagicHourTextToVideoTool, MagicHourToolkit

if not os.environ.get("MAGIC_HOUR_API_KEY"):
    sys.exit("Set MAGIC_HOUR_API_KEY (get a key at https://magichour.ai/developer?tab=api-keys)")

# 1. Direct tool call, no LLM needed. wan-2.2 / 5s / 480p = 120 credits (free tier).
tool = MagicHourTextToVideoTool(download_dir="outputs")
print(tool.invoke({"prompt": "a corgi surfing at golden hour, cinematic", "model": "wan-2.2"}))

# 2. Agent loop.
try:
    from langchain.agents import create_agent
except ImportError:
    sys.exit('Install langchain to run the agent part: uv run --with "langchain[anthropic]" ...')

agent = create_agent(
    model=os.environ.get("DEMO_MODEL", "claude-sonnet-4-6"),
    tools=MagicHourToolkit(download_dir="outputs").get_tools(),
)
result = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "Generate one 1:1 image of a paper boat on a rainy street using the "
                "cheapest image model, then tell me the URL and credits charged.",
            }
        ]
    }
)
print(result["messages"][-1].content)
