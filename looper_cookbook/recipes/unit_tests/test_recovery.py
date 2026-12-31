"""Check checkpoint compatibility and final targets without a server."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from looper_cookbook.recipes.recovery import Recovery
from looper_sdk import Full, ModelSpec, RunState, StateCheckpoint, TrainingConfig, Version


def clients(*, step=1, first=0):
    trainer = AsyncMock(run_id="run")
    trainer.status.side_effect = [
        SimpleNamespace(step=n, state=RunState.ACTIVE, epoch=0) for n in (first, step)
    ]
    trainer.optim_step.return_value.result.return_value = SimpleNamespace(step=step)
    save = Mock(spec=StateCheckpoint, id=str(uuid4()))
    save.name = f"run-recovery-{step}"
    save.version = Version(run_id="run", epoch=0, step=step)
    save.model_spec = ModelSpec(model="fake/model", kind=Full())
    trainer.save_state.return_value.result.return_value = save
    service = AsyncMock()
    service.wait_checkpoint.return_value = save
    service.get_checkpoint_by_name.return_value = save
    return trainer, Recovery(service=service)


async def test_resume_checks_target_and_model_before_allocating():
    _, recovery = clients()
    resume = Recovery(service=recovery.service, resume_from="saved")
    config = TrainingConfig(model="fake/model", kind=Full(), max_seq_len=16, tokens_per_step=64)
    lookup = recovery.service.get_checkpoint_by_name
    assert isinstance(lookup, AsyncMock)
    saved = lookup.return_value
    resumed = await resume.prepare(config, steps=3)
    assert resumed.model is None and resumed.init_checkpoint_id == saved.id
    with pytest.raises(ValueError, match="trains nothing"):
        await resume.prepare(config, steps=1)
    saved.model_spec = ModelSpec(model="other", kind=Full())
    with pytest.raises(ValueError, match="original training settings"):
        await resume.prepare(config, steps=3)
