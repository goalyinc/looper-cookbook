"""Prepare a new run from a ready training checkpoint."""

from __future__ import annotations

import dataclasses

from looper_cookbook.recipes._steps import require_remaining_steps
from looper_sdk import (
    ServiceClient,
    StateCheckpoint,
    TrainingConfig,
)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Recovery:
    """Check the saved training state before requesting GPUs.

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
