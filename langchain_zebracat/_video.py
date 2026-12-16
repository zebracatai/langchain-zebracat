"""What every Zebracat tool wraps: plan a video and read its price, answer the plan's question, generate the
approved plan and wait for the MP4."""

from __future__ import annotations

from typing import Any, Dict, Optional

from zebracat import VideoFailedError, WaitTimeoutError, Zebracat


def plan_video(
    client: Zebracat,
    brief: str,
    *,
    seconds: Optional[float] = None,
    aspect: Optional[str] = None,
    media_type: Optional[str] = None,
    language: Optional[str] = None,
    timeout: float = 900.0,
) -> Dict[str, Any]:
    """Start a video with ``auto_generate=False`` and wait until its plan and price are ready. Spends nothing."""
    options = {
        key: value
        for key, value in (("seconds", seconds), ("aspect", aspect), ("media_type", media_type), ("language", language))
        if value is not None
    }
    body: Dict[str, Any] = {"brief": brief, "auto_generate": False}
    if options:
        body["options"] = options
    created = client.create_video(**body)
    return _wait(client, created["task_id"], timeout)


def answer_question(
    client: Zebracat, task_id: str, question_id: str, answer: str, *, timeout: float = 900.0
) -> Dict[str, Any]:
    """Answer the question a plan stopped on (``phase: needs_input``), then wait for the plan again."""
    client.answer_video_question(task_id, question_id=question_id, answer=answer)
    return _wait(client, task_id, timeout)


def generate_video(client: Zebracat, task_id: str, *, wait: bool = True, timeout: float = 1800.0) -> Dict[str, Any]:
    """Film the plan as it is now. This spends the price the plan quoted."""
    started = client.generate_video(task_id)
    if not wait:
        return summarize(started)
    return _wait(client, task_id, timeout)


def _wait(client: Zebracat, task_id: str, timeout: float) -> Dict[str, Any]:
    # A failed video or a long wait is an answer the agent can act on, so both come back as a summary.
    try:
        return summarize(client.wait_for_video(task_id, timeout=timeout))
    except (VideoFailedError, WaitTimeoutError) as stopped:
        return summarize(stopped.video)


def get_video(client: Zebracat, task_id: str) -> Dict[str, Any]:
    return summarize(client.get_video(task_id))


def summarize(video: Any) -> Dict[str, Any]:
    """The fields an agent needs from a task view, and the next step in words."""
    view: Dict[str, Any] = dict(video)
    phase = view.get("phase")
    out: Dict[str, Any] = {"task_id": view.get("task_id"), "phase": phase}
    plan = view.get("plan_summary") or {}
    for key in ("title", "seconds", "media_type", "language"):
        if plan.get(key) is not None:
            out[key] = plan[key]
    quote = view.get("quote")
    if quote:
        out["price"] = {
            key: quote.get(key) for key in ("credits", "usd", "pool", "sufficient", "why") if quote.get(key) is not None
        }
    if view.get("question"):
        out["question"] = view["question"]
    links = view.get("links") or {}
    editor = view.get("editor_url") or links.get("editor")
    if editor:
        out["editor_url"] = editor
    if view.get("video_url"):
        out["video_url"] = view["video_url"]
    if view.get("error"):
        out["error"] = view["error"]
    out["next_step"] = _NEXT_STEP.get(str(phase), "Check again later with the task_id.")
    return out


_NEXT_STEP = {
    "plan_ready": "Show the user the plan and its price. Generate only after they say yes: generating spends that price.",
    "needs_input": "Ask the user the question, then send their answer with the question's id.",
    "completed": "The video is ready: video_url is the MP4, editor_url opens it in the Zebracat editor.",
    "generating": "The video is being made. Check again later with the task_id.",
    "rendering": "The video is being rendered. Check again later with the task_id.",
    "planning": "The plan is still being written. Check again later with the task_id.",
    "failed": "The video failed: tell the user the error.",
    "cancelled": "The video was cancelled.",
}
