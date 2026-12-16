from __future__ import annotations

import json
from typing import List, Literal, Optional, Type

from langchain_core.callbacks import CallbackManagerForToolRun
from langchain_core.tools import BaseTool, BaseToolkit
from pydantic import BaseModel, ConfigDict, Field, SecretStr
from zebracat import Zebracat

from langchain_zebracat import _video


class _ZebracatTool(BaseTool):
    """Shared client handling. Pass ``client``, or ``api_key``, or set ``ZEBRACAT_API_KEY``."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: Optional[Zebracat] = Field(default=None, exclude=True)
    api_key: Optional[SecretStr] = Field(default=None, exclude=True)

    def _client(self) -> Zebracat:
        if self.client is None:
            key = self.api_key.get_secret_value() if self.api_key else None
            self.client = Zebracat(api_key=key)
        return self.client


class PlanVideoInput(BaseModel):
    brief: str = Field(
        description="What the video is about, in the user's words: an idea, a full script or a link to an article."
    )
    seconds: Optional[float] = Field(default=None, description="Length to aim for, in seconds. Leave out to let the plan decide.")
    aspect: Optional[Literal["vertical", "horizontal", "square"]] = Field(
        default=None, description="vertical (9:16, TikTok, Reels, Shorts), horizontal (16:9, YouTube) or square (1:1)."
    )
    media_type: Optional[str] = Field(
        default=None, description="Kind of footage, for example ai_video or ai_image. Leave out to let the plan decide."
    )
    language: Optional[str] = Field(default=None, description="Spoken language by name, for example english or spanish.")


class ZebracatPlanVideo(_ZebracatTool):
    """Plan an AI video from a brief and read its exact price. Spends nothing."""

    name: str = "zebracat_plan_video"
    description: str = (
        "Plan an AI video with Zebracat from an idea, a script or an article link: writes the script, picks the "
        "shots, voice and music, and returns the plan's title, length and exact price with a task_id. Planning is "
        "free. Show the price to the user before calling zebracat_generate_video."
    )
    args_schema: Type[BaseModel] = PlanVideoInput

    def _run(
        self,
        brief: str,
        seconds: Optional[float] = None,
        aspect: Optional[str] = None,
        media_type: Optional[str] = None,
        language: Optional[str] = None,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        result = _video.plan_video(
            self._client(), brief, seconds=seconds, aspect=aspect, media_type=media_type, language=language
        )
        return json.dumps(result)


class AnswerQuestionInput(BaseModel):
    task_id: str = Field(description="The task_id from zebracat_plan_video.")
    question_id: str = Field(description="The id of the question the plan asked.")
    answer: str = Field(description="The user's answer: one of the question's options, or their own words.")


class ZebracatAnswerQuestion(_ZebracatTool):
    """Answer the question a Zebracat plan stopped on, then wait for the plan and price."""

    name: str = "zebracat_answer_question"
    description: str = (
        "When a Zebracat plan has phase needs_input, it asks the user one question. Send the user's answer here; "
        "it returns the finished plan and its price. Spends nothing."
    )
    args_schema: Type[BaseModel] = AnswerQuestionInput

    def _run(
        self,
        task_id: str,
        question_id: str,
        answer: str,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        return json.dumps(_video.answer_question(self._client(), task_id, question_id, answer))


class GenerateVideoInput(BaseModel):
    task_id: str = Field(description="The task_id of a plan the user approved.")
    wait: bool = Field(default=True, description="Wait for the finished MP4 (several minutes). False returns at once.")


class ZebracatGenerateVideo(_ZebracatTool):
    """Generate an approved plan into a finished MP4. This spends the quoted price."""

    name: str = "zebracat_generate_video"
    description: str = (
        "Make the video from a Zebracat plan and return its MP4 link and editor link. This spends the price "
        "zebracat_plan_video showed, from the account's balance: call it only after the user said yes to that price."
    )
    args_schema: Type[BaseModel] = GenerateVideoInput

    def _run(
        self,
        task_id: str,
        wait: bool = True,
        run_manager: Optional[CallbackManagerForToolRun] = None,
    ) -> str:
        return json.dumps(_video.generate_video(self._client(), task_id, wait=wait))


class GetVideoInput(BaseModel):
    task_id: str = Field(description="The task_id of a Zebracat video.")


class ZebracatGetVideo(_ZebracatTool):
    """Read where a Zebracat video is: planning, plan ready, generating, completed or failed."""

    name: str = "zebracat_get_video"
    description: str = (
        "Check a Zebracat video by task_id: its phase, price, question, MP4 link once completed, or error. Spends nothing."
    )
    args_schema: Type[BaseModel] = GetVideoInput

    def _run(self, task_id: str, run_manager: Optional[CallbackManagerForToolRun] = None) -> str:
        return json.dumps(_video.get_video(self._client(), task_id))


class ZebracatToolkit(BaseToolkit):
    """The four Zebracat tools sharing one client: plan, answer, generate, check."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    client: Optional[Zebracat] = None
    api_key: Optional[SecretStr] = None

    def get_tools(self) -> List[BaseTool]:
        client = self.client or Zebracat(api_key=self.api_key.get_secret_value() if self.api_key else None)
        kinds: List[Type[_ZebracatTool]] = [
            ZebracatPlanVideo,
            ZebracatAnswerQuestion,
            ZebracatGenerateVideo,
            ZebracatGetVideo,
        ]
        return [kind(client=client) for kind in kinds]

