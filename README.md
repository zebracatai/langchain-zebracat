# langchain-zebracat: AI video generator tools for LangChain

LangChain tools for [Zebracat](https://www.zebracat.ai/?utm_source=github&utm_medium=referral&utm_campaign=dev-listings), the AI video generator API. Give a LangChain or LangGraph agent a brief, a script or an article link and it plans a text to video job, shows you the exact price, and after your yes makes the MP4 with voiceover, captions and music. Useful for faceless YouTube automation, TikTok and Reels pipelines, or any agent that should turn words into short videos.

API reference and guides: [docs.zebracat.ai](https://docs.zebracat.ai)

```bash
pip install langchain-zebracat
```

Python 3.10 or newer. It uses the official [`zebracat`](https://pypi.org/project/zebracat/) Python SDK.

## Sign in

**With an API key** (pays from your API balance). Create one at [studio.zebracat.ai/developers](https://studio.zebracat.ai/developers) and export it, or pass `api_key="sk-..."`:

```bash
export ZEBRACAT_API_KEY=sk-...
```

**With your Zebracat account** (pays from your plan's credit). Run this once and pick the browser sign-in, then ask for it in your code:

```bash
python -m zebracat login
```

```python
ZebracatToolkit(auth="account")
```

**With your app's own OAuth token** (pays from the plan's credit of the person who signed in). `access_token` takes a string, or a function that is called before each request:

```python
ZebracatToolkit(access_token=lambda: my_app.current_token())
```

Every tool takes the same arguments as `ZebracatToolkit`. Pass one of them, not two. A stored sign-in is used only with `auth="account"`, and then also when `ZEBRACAT_API_KEY` is set. For other settings, pass a ready client: `client=Zebracat(...)`.

## The tools

| Tool | What it does | Spends |
|---|---|---|
| `zebracat_plan_video` | Plans a video from a brief and waits for the plan: title, length, exact price, `task_id` | nothing |
| `zebracat_answer_question` | Sends the user's answer when a plan stops on a question (`phase: needs_input`) | nothing |
| `zebracat_generate_video` | Makes the approved plan and waits for the MP4 link and the editor link | the quoted price |
| `zebracat_get_video` | Reads a video's phase, price, MP4 link or error | nothing |

Each tool's description tells the model to show the price and wait for a yes before `zebracat_generate_video`.

## Use them in an agent

```python
from langchain.agents import create_agent
from langchain_zebracat import ZebracatToolkit

tools = ZebracatToolkit().get_tools()  # reads ZEBRACAT_API_KEY

agent = create_agent("anthropic:claude-sonnet-5-6", tools=tools)
agent.invoke({"messages": [{"role": "user", "content": "Plan a 30 second vertical video about how bees make honey and tell me the price."}]})
```

Any chat model with tool calling works the same way.

## Call a tool directly

```python
import json
from langchain_zebracat import ZebracatPlanVideo, ZebracatGenerateVideo

plan = json.loads(ZebracatPlanVideo().invoke({"brief": "How bees make honey", "seconds": 30, "aspect": "vertical"}))
print(plan["title"], plan["price"])          # planning is free

video = json.loads(ZebracatGenerateVideo().invoke({"task_id": plan["task_id"]}))   # this spends the price
print(video["video_url"], video["editor_url"])
```

Every tool returns a JSON string with `task_id`, `phase` and a `next_step` sentence the model can follow. A failed video comes back with its `error`. A wait that runs past its timeout comes back with the current phase, so the agent can check again with `zebracat_get_video`.

## Develop

```bash
pip install -e '.[test]'
pytest -q
```

The tests run against a fake API in memory: no key, no network, nothing spent.

## Links

- Zebracat AI video API: https://www.zebracat.ai/api?utm_source=github&utm_medium=referral&utm_campaign=dev-listings
- Docs: https://docs.zebracat.ai
- Python SDK: https://github.com/zebracatai/zebracat-python
- MCP server for Claude, Cursor and other agents: https://mcp.zebracat.ai/mcp

MIT licence.
