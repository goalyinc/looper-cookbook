"""The OpenEnv adapter works with a recipe-provided client."""

import io
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from looper_cookbook.environments import openenv
from looper_cookbook.environments.base import Action

SCHEMA = {
    "type": "object",
    "properties": {"move": {"$ref": "#/$defs/Move"}},
    "required": ["move"],
    "$defs": {"Move": {"type": "object"}},
}


async def test_fetch_action_schema_keeps_the_servers_native_schema(monkeypatch) -> None:
    fetch = Mock(return_value=io.BytesIO(json.dumps({"action": SCHEMA}).encode()))
    monkeypatch.setattr(openenv, "urlopen", fetch)

    assert await openenv.fetch_action_schema("http://openenv.example/") == SCHEMA
    fetch.assert_called_once_with("http://openenv.example/schema", timeout=30)


async def test_one_client_supplies_the_tools_observations_and_step_rewards() -> None:
    client = AsyncMock()
    client.reset.return_value = SimpleNamespace(observation={"board": "start"}, reward=100)
    client.step.return_value = SimpleNamespace(observation={"board": "end"}, reward=8, done=True)
    move = {"direction": "left"}
    native = object()

    def make_action(*, move: dict[str, Any]) -> object:
        if move != {"direction": "left"}:
            raise ValueError("Unknown move.")
        return native

    environment = await openenv.OpenEnvEnvironment.from_client(
        client, make_action=make_action, action_schema=SCHEMA, reset_args={"seed": 7}
    )
    async with environment:
        client.reset.assert_awaited_once_with(seed=7)
        assert environment.tools[0]["function"]["parameters"] == SCHEMA
        assert json.loads(environment.render()) == {"board": "start"}
        for action in (Action(name="other", arguments={}), Action(name="step", arguments={})):
            assert (await environment.step(action)).metrics == {"invalid_action": 1.0}
        client.step.assert_not_awaited()

        observation = await environment.step(Action(name="step", arguments={"move": move}))
        client.step.assert_awaited_once_with(native)
        assert json.loads(observation.content) == {"board": "end"}
        assert environment.result.done
        assert (environment.steps, environment.total_reward) == (1, 8)

    await environment.close()
    client.close.assert_awaited_once()


async def test_reset_failure_releases_the_client() -> None:
    client = AsyncMock()
    client.reset.side_effect = ConnectionError("reset failed")
    with pytest.raises(ConnectionError, match="reset failed"):
        await openenv.OpenEnvEnvironment.from_client(client, make_action=dict, action_schema=SCHEMA)
    client.close.assert_awaited_once()


async def test_lost_step_reply_raises_without_replaying_the_action() -> None:
    client = AsyncMock()
    client.step.side_effect = ConnectionError("reply lost")
    environment = await openenv.OpenEnvEnvironment.from_client(
        client, make_action=dict, action_schema=SCHEMA
    )
    async with environment:
        with pytest.raises(ConnectionError, match="reply lost"):
            await environment.step(Action(name="step", arguments={"move": {"direction": "left"}}))

    client.step.assert_awaited_once()
    client.close.assert_awaited_once()
