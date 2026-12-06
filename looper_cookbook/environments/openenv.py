"""Expose an OpenEnv server's action schema as one model-callable step tool."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any
from urllib.request import urlopen

from looper_cookbook.environments.base import Action, Environment, Observation, Tool

if TYPE_CHECKING:
    # OpenEnv is installed by recipes that use an OpenEnv server.
    from openenv.core.client_types import StepResult  # pyright: ignore[reportMissingImports]
    from openenv.core.env_client import EnvClient  # pyright: ignore[reportMissingImports]


async def fetch_action_schema(base_url: str) -> dict[str, Any]:
    """Read the server's action schema once when preparing a collection of tasks."""
    if not base_url.startswith(("http://", "https://")):
        raise ValueError("OpenEnv requires an HTTP(S) server URL.")

    def fetch() -> dict[str, Any]:
        with urlopen(base_url.rstrip("/") + "/schema", timeout=30) as response:
            schema = json.load(response)["action"]
        if not isinstance(schema, dict):
            raise ValueError("Expected a JSON object for the OpenEnv action schema.")
        return schema

    return await asyncio.to_thread(fetch)


class OpenEnvEnvironment(Environment):
    """One reset/step session. Each successful step retains the server's result."""

    @classmethod
    async def from_client(
        cls,
        client: EnvClient,
        *,
        make_action: Callable[..., Any],
        action_schema: Mapping[str, Any],
        reset_args: Mapping[str, Any] | None = None,
    ) -> OpenEnvEnvironment:
        """Take ownership of a fresh client, reset it, and close it if setup fails."""
        try:
            initial = await client.reset(**(reset_args or {}))
            return cls(client, make_action, action_schema, initial)
        except BaseException:
            await client.close()
            raise

    def __init__(
        self,
        client: EnvClient,
        make_action: Callable[..., Any],
        schema: Mapping[str, Any],
        initial: StepResult,
    ) -> None:
        self._client = client
        self._make_action = make_action
        self._tools = (
            {
                "type": "function",
                "function": {
                    "name": "step",
                    "description": schema.get("description", "Take one environment step."),
                    "parameters": schema,
                },
            },
        )
        self.result = initial
        self.total_reward = 0.0
        self.steps = 0
        self._closed = False

    @property
    def tools(self) -> Sequence[Tool]:
        return self._tools

    def render(self) -> str:
        observation = self.result.observation
        if isinstance(observation, Mapping):
            return json.dumps(observation, ensure_ascii=False)
        return observation.model_dump_json()

    async def step(self, action: Action) -> Observation:
        # The native action model validates nested fields and environment-specific schemas.
        if action.name != "step":
            return Observation(content="Unknown tool. Call step.", metrics={"invalid_action": 1.0})
        return await self.execute(action)

    async def execute(self, action: Action) -> Observation:
        try:
            native = self._make_action(**action.arguments)
        except (TypeError, ValueError) as error:
            return Observation(
                content=f"Invalid step arguments: {error}", metrics={"invalid_action": 1.0}
            )
        # A disconnected reply can mean the server already applied the action.
        self.result = await self._client.step(native)
        self.steps += 1
        if self.result.reward is not None:
            self.total_reward += self.result.reward
        return Observation(content=self.render())

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await self._client.close()
