from __future__ import annotations

import json
from typing import Type

import pytest
from langchain_tests.unit_tests import ToolsUnitTests
from zebracat import AuthenticationError

from fake_api import COMPLETED, FAILED, NEEDS_INPUT, PLAN_READY, FakeAPI, task
from langchain_zebracat import (
    ZebracatAnswerQuestion,
    ZebracatGenerateVideo,
    ZebracatGetVideo,
    ZebracatPlanVideo,
    ZebracatToolkit,
)


def test_plan_sends_a_plan_first_request_and_returns_the_price() -> None:
    api = FakeAPI([task("planning"), PLAN_READY])
    tool = ZebracatPlanVideo(client=api.client())

    result = json.loads(tool.invoke({"brief": "How bees make honey", "seconds": 30, "aspect": "vertical"}))

    assert api.calls[0].method == "POST" and api.calls[0].url.path == "/api/v1/public/videos"
    assert api.body(0) == {"brief": "How bees make honey", "auto_generate": False, "options": {"seconds": 30, "aspect": "vertical"}}
    assert result["phase"] == "plan_ready"
    assert result["title"] == "How bees make honey"
    assert result["price"] == {"credits": 120, "usd": "2.40", "pool": "api_dollar", "sufficient": True, "why": "12 AI video shots at 10 credits each."}
    assert result["editor_url"] == "https://studio.zebracat.ai/storyboard/42"
    assert "generate" not in [c.url.path.rsplit("/", 1)[-1] for c in api.calls]


def test_plan_leaves_out_options_it_was_not_given() -> None:
    api = FakeAPI([PLAN_READY])
    ZebracatPlanVideo(client=api.client()).invoke({"brief": "A video about coffee"})
    assert api.body(0) == {"brief": "A video about coffee", "auto_generate": False}


def test_a_question_comes_back_and_the_answer_is_sent() -> None:
    api = FakeAPI([NEEDS_INPUT, PLAN_READY])
    client = api.client()

    asked = json.loads(ZebracatPlanVideo(client=client).invoke({"brief": "bees"}))
    assert asked["phase"] == "needs_input"
    assert asked["question"]["id"] == "q1"

    planned = json.loads(ZebracatAnswerQuestion(client=client).invoke({"task_id": "t1", "question_id": "q1", "answer": "Kids"}))
    answer_call = next(c for c in api.calls if c.url.path.endswith("/answer"))
    assert json.loads(answer_call.content) == {"question_id": "q1", "answer": "Kids"}
    assert planned["phase"] == "plan_ready"


def test_generate_waits_for_the_mp4() -> None:
    api = FakeAPI([task("generating"), task("rendering"), COMPLETED])
    result = json.loads(ZebracatGenerateVideo(client=api.client()).invoke({"task_id": "t1"}))
    assert api.calls[0].url.path == "/api/v1/public/videos/t1/generate"
    assert result["phase"] == "completed"
    assert result["video_url"] == "https://cdn.test/v.mp4"


def test_generate_without_waiting_returns_at_once() -> None:
    api = FakeAPI([])
    result = json.loads(ZebracatGenerateVideo(client=api.client()).invoke({"task_id": "t1", "wait": False}))
    assert len(api.calls) == 1
    assert result["phase"] == "generating"


def test_a_failed_video_is_returned_with_its_error() -> None:
    api = FakeAPI([FAILED])
    result = json.loads(ZebracatGenerateVideo(client=api.client()).invoke({"task_id": "t1"}))
    assert result["phase"] == "failed"
    assert result["error"]["message"] == "A shot could not be made."


def test_get_video_reads_once() -> None:
    api = FakeAPI([COMPLETED])
    result = json.loads(ZebracatGetVideo(client=api.client()).invoke({"task_id": "t1"}))
    assert len(api.calls) == 1
    assert result["video_url"] == "https://cdn.test/v.mp4"


def test_a_bad_key_raises_the_documented_401() -> None:
    api = FakeAPI([])
    with pytest.raises(AuthenticationError):
        ZebracatPlanVideo(client=api.client(api_key="sk-wrong")).invoke({"brief": "bees"})


def test_toolkit_tools_share_one_client() -> None:
    client = FakeAPI([]).client()
    tools = ZebracatToolkit(client=client).get_tools()
    assert [t.name for t in tools] == [
        "zebracat_plan_video",
        "zebracat_answer_question",
        "zebracat_generate_video",
        "zebracat_get_video",
    ]
    assert all(t.client is client for t in tools)


def test_the_key_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZEBRACAT_API_KEY", "sk-from-env")
    assert ZebracatGetVideo()._client().api_key == "sk-from-env"


class TestPlanVideoStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> Type[ZebracatPlanVideo]:
        return ZebracatPlanVideo

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_key": "sk-test"}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"brief": "How bees make honey", "seconds": 30}


class TestGenerateVideoStandard(ToolsUnitTests):
    @property
    def tool_constructor(self) -> Type[ZebracatGenerateVideo]:
        return ZebracatGenerateVideo

    @property
    def tool_constructor_params(self) -> dict:
        return {"api_key": "sk-test"}

    @property
    def tool_invoke_params_example(self) -> dict:
        return {"task_id": "t1"}
