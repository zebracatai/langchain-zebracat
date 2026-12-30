"""Every way in, from what a user writes to the header the API gets."""

from __future__ import annotations

import asyncio
import json
from functools import partial
from pathlib import Path
from typing import Any, Dict, Type, Union

import pytest
from langchain_core.load import dumps
from pydantic import ValidationError
from zebracat import AuthenticationError, SignInError, ZebracatError

from fake_api import BASE, COMPLETED, FakeAPI
from langchain_zebracat import ZebracatGetVideo, ZebracatToolkit

Connected = Union[Type[ZebracatGetVideo], Type[ZebracatToolkit]]
BOTH = pytest.mark.parametrize("kind", [ZebracatGetVideo, ZebracatToolkit])


@pytest.fixture(autouse=True)
def home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """An empty home folder, so no test can read the real sign-in of the computer it runs on."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("ZEBRACAT_BASE_URL", BASE)
    monkeypatch.delenv("ZEBRACAT_API_KEY", raising=False)
    return tmp_path


def store(home: Path, fields: Dict[str, Any]) -> None:
    folder = home / ".zebracat"
    folder.mkdir(mode=0o700)
    path = folder / "credentials.json"
    path.write_text(json.dumps(fields))
    path.chmod(0o600)


ACCOUNT = {
    "access_token": "zoa_stored",
    "refresh_token": "zor_stored",
    "client_id": "client-1",
    "token_endpoint": f"{BASE}/api/oauth/token",
    "base_url": BASE,
    "expires_at": "2099-01-01T00:00:00Z",
}


def get_video_tool(connected: Union[ZebracatGetVideo, ZebracatToolkit]) -> ZebracatGetVideo:
    if isinstance(connected, ZebracatToolkit):
        connected = next(tool for tool in connected.get_tools() if isinstance(tool, ZebracatGetVideo))
    return connected


def read_video(connected: Union[ZebracatGetVideo, ZebracatToolkit], *accepts: str) -> None:
    """Read a video on an API that accepts only this header."""
    api = FakeAPI([COMPLETED], accepts=(accepts[0], accepts[1]))
    tool = get_video_tool(connected)
    api.connect(tool._client())
    assert json.loads(tool.invoke({"task_id": "t1"}))["phase"] == "completed"
    sent = api.calls[0].headers
    assert ("x-api-key" in sent) != ("authorization" in sent)


@BOTH
def test_an_api_key(kind: Connected) -> None:
    read_video(kind(api_key="sk-mine"), "x-api-key", "sk-mine")


@BOTH
def test_an_api_key_goes_before_the_environment(kind: Connected, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZEBRACAT_API_KEY", "sk-from-env")
    read_video(kind(api_key="sk-mine"), "x-api-key", "sk-mine")


@BOTH
def test_the_environment_key_goes_before_a_stored_sign_in(
    kind: Connected, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store(home, ACCOUNT)
    monkeypatch.setenv("ZEBRACAT_API_KEY", "sk-from-env")
    read_video(kind(), "x-api-key", "sk-from-env")


@BOTH
def test_an_access_token(kind: Connected) -> None:
    read_video(kind(access_token="zoa_mine"), "authorization", "Bearer zoa_mine")


@BOTH
def test_an_access_token_function_is_called_before_each_request(kind: Connected) -> None:
    tokens = iter(["zoa_1", "zoa_2"])
    tool = get_video_tool(kind(access_token=lambda: next(tokens)))
    read_video(tool, "authorization", "Bearer zoa_1")
    read_video(tool, "authorization", "Bearer zoa_2")


def test_an_access_token_function_works_in_an_async_agent() -> None:
    api = FakeAPI([COMPLETED], accepts=("authorization", "Bearer zoa_1"))
    tool = ZebracatGetVideo(access_token=lambda: "zoa_1")
    api.connect(tool._client())
    assert json.loads(asyncio.run(tool.ainvoke({"task_id": "t1"})))["phase"] == "completed"


@BOTH
def test_the_account_goes_before_the_environment_key(
    kind: Connected, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store(home, ACCOUNT)
    monkeypatch.setenv("ZEBRACAT_API_KEY", "sk-from-env")
    read_video(kind(auth="account"), "authorization", "Bearer zoa_stored")


def test_the_account_when_nobody_is_signed_in() -> None:
    with pytest.raises(SignInError, match="python -m zebracat login"):
        ZebracatToolkit(auth="account").get_tools()


def test_no_credentials_names_every_way_and_leaves_the_stored_sign_in_alone(home: Path) -> None:
    store(home, ACCOUNT)
    with pytest.raises(ZebracatError) as error:
        ZebracatToolkit().get_tools()
    for way in ("api_key", "ZEBRACAT_API_KEY", 'auth="account"', "access_token"):
        assert way in str(error.value)


@pytest.mark.parametrize(
    "two",
    [
        {"api_key": "sk-secret", "access_token": "zoa_secret"},
        {"auth": "account", "api_key": "sk-secret"},
        {"auth": "account", "access_token": "zoa_secret"},
        {"auth": "account", "access_token": lambda: "zoa_secret"},
    ],
)
def test_two_ways_at_once_are_refused(two: Dict[str, Any], home: Path) -> None:
    store(home, ACCOUNT)
    with pytest.raises(ZebracatError) as error:
        ZebracatToolkit(**two).get_tools()
    assert "secret" not in str(error.value)


def test_a_refused_token_raises_the_documented_401() -> None:
    tool = ZebracatGetVideo(access_token="zoa_old")
    FakeAPI([], accepts=("authorization", "Bearer zoa_new")).connect(tool._client())
    with pytest.raises(AuthenticationError):
        tool.invoke({"task_id": "t1"})


@BOTH
@pytest.mark.parametrize(
    "secret",
    [
        {"api_key": "sk-secret"},
        {"access_token": "zoa_secret"},
        {"access_token": partial(str, "zoa_secret")},
    ],
)
def test_secrets_stay_out_of_repr_and_serialisation(kind: Connected, secret: Dict[str, Any]) -> None:
    connected = kind(**secret)
    connected._client()
    shown = [repr(connected), str(connected), repr(connected.model_dump()), dumps(connected)]
    assert not [text for text in shown if "secret" in text]


@BOTH
@pytest.mark.parametrize("wrong", [{"api_key": ["sk-secret"]}, {"access_token": ["zoa_secret"]}, {"auth": "zoa_secret"}])
def test_a_validation_error_does_not_print_the_value(kind: Connected, wrong: Dict[str, Any]) -> None:
    with pytest.raises(ValidationError) as error:
        kind(**wrong)
    assert "secret" not in str(error.value)
