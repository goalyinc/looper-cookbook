"""A recipe's resume from a saved state, and its save when a training loop fails.

A recipe calls both around a loop it runs. The loops call neither: saving is
their caller's.
"""

from __future__ import annotations

import dataclasses
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from looper_cookbook.recipes._steps import require_remaining_steps
from looper_sdk import (
    Checkpoint,
    GradientsPending,
    RunState,
    ServiceClient,
    StateCheckpoint,
    TrainingClient,
    TrainingConfig,
)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Recovery:
    """A recipe's resume and failure save, on the session that owns its run.

    Attributes:
        service: The open session that owns the training client.
        resume_from: A ready state checkpoint name in this project, or None
            to start fresh. Keep the same data, seed and batch settings.
    """

    service: ServiceClient
    resume_from: str | None = None

    async def prepare(self, config: TrainingConfig, *, steps: int) -> TrainingConfig:
        """Resolve the requested save and validate the target before allocating GPUs."""
        if self.resume_from is None:
            return config
        saved = await self.service.get_checkpoint_by_name(self.resume_from)
        if not isinstance(saved, StateCheckpoint):
            raise ValueError(
                f"{self.resume_from!r} is a weights checkpoint. "
                "Training resumes only from a state checkpoint (saved with save_state)."
            )
        if (saved.model_spec.model, saved.model_spec.kind) != (config.model, config.kind):
            raise ValueError(
                f"Checkpoint {saved.name!r} needs model {saved.model_spec.model} "
                f"and {saved.model_spec.kind!r}. Use the original training settings."
            )
        require_remaining_steps(saved.version.step, steps)
        print(f"Resuming from step {saved.version.step}. Training to step {steps}.")
        return dataclasses.replace(config, model=None, init_checkpoint_id=saved.id)

    @asynccontextmanager
    async def save_on_error(
        self,
        training_client: TrainingClient,
        *,
        on_saved: Callable[[Checkpoint], None],
    ) -> AsyncIterator[None]:
        """Around a recipe's call of a training loop: when the loop raises,
        saves the run's completed steps, then raises the loop's error.

        Looper refuses a save while a batch's gradients wait for their
        optimizer step, so a save holds whole steps alone. Nothing is saved
        when the run has no step beyond the one it entered with, when its
        trainer is gone, or when the loop is cancelled. A save that fails is
        a note on the loop's error.

        Args:
            training_client: The run the loop trains.
            on_saved: Called with the checkpoint once it is ready to use, for
                the recipe to say how to continue from it.
        """
        entered = (await training_client.status()).step
        try:
            yield
        except Exception as error:
            print(f"Training stopped. {error}", flush=True)
            try:
                saved = await self._save(training_client, entered)
            except Exception as failure:
                if isinstance(failure, GradientsPending):
                    reason = "The error interrupted a batch, and a partial update cannot be saved."
                else:
                    reason = f"The completed steps could not be saved ({type(failure).__name__})."
                earlier = "Check the project's Checkpoints page for an earlier ready save."
                if self.resume_from:
                    earlier += f" This run started from {self.resume_from!r}."
                error.add_note(f"{reason} {earlier}")
            else:
                if saved is not None:
                    print(
                        f"Checkpoint {saved.name!r} holds step {saved.version.step} "
                        f"and is {saved.state.value}."
                    )
                    on_saved(saved)
            raise

    async def _save(self, training_client: TrainingClient, entered: int) -> Checkpoint | None:
        status = await training_client.status()
        if status.state is not RunState.ACTIVE:
            raise RuntimeError(f"the run is {status.state.value}")
        if status.step <= entered:
            print("No new training steps completed, so there is nothing to save.")
            return None
        name = f"{training_client.run_id}-recovery"
        print(f"Saving the completed steps as {name!r}. Keep this session connected.", flush=True)
        saved = await (await training_client.save_state(name)).result(timeout_s=300)
        return await self.service.wait_checkpoint(saved.id, timeout_s=15 * 60)
