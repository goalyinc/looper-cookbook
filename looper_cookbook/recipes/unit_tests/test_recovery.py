"""A recipe's resume and its save when a loop fails, without a server
(looper_cookbook/recovery.py), and the loops on a run already at its target."""

import asyncio
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from looper_cookbook import train_rl, train_rl_async, train_sft
from looper_cookbook.recipes import show_resume
from looper_cookbook.recipes.recovery import Recovery
from looper_cookbook.unit_tests.test_train_rl_async import RUNTIME, SAMPLED, staged
from looper_sdk import (
    CheckpointState,
    Full,
    GradientsPending,
    ModelSpec,
    RunState,
    StateCheckpoint,
    TrainingConfig,
    Version,
)


def clients(*steps, state=RunState.ACTIVE, resume_from=None):
    """A trainer whose status reads ``steps`` in turn, a recovery whose saves
    hold the last of them, and the recovery's service."""
    trainer = AsyncMock(run_id="run")
    trainer.status.side_effect = [SimpleNamespace(step=step, state=state) for step in steps]
    save = Mock(spec=StateCheckpoint, id=str(uuid4()), state=CheckpointState.READY_TO_USE)
    save.name = "run-recovery"
    save.version = Version(run_id="run", epoch=0, step=steps[-1])
    save.model_spec = ModelSpec(model="fake/model", kind=Full())
    trainer.save_state.return_value.result.return_value = save
    service = AsyncMock()
    service.wait_checkpoint.return_value = save
    service.get_checkpoint_by_name.return_value = save
    return trainer, Recovery(service=service, resume_from=resume_from), service


async def fail(trainer, recovery, error, *, on_saved=None):
    """A recipe's loop that raises ``error`` inside the recovery's save."""
    async with recovery.save_on_error(trainer, on_saved=on_saved or Mock()):
        raise error


@pytest.mark.parametrize("notebook", [True, False])
async def test_a_loop_error_saves_the_completed_steps_and_says_how_to_resume(notebook, capsys):
    trainer, recovery, service = clients(0, 1)
    failure = RuntimeError("the judge is out of credits")
    with pytest.raises(RuntimeError) as raised:
        await fail(
            trainer, recovery, failure, on_saved=partial(show_resume, steps=2, notebook=notebook)
        )
    assert raised.value is failure
    trainer.save_state.assert_awaited_once_with("run-recovery")
    service.wait_checkpoint.assert_awaited_once()
    output = capsys.readouterr().out
    assert "Training stopped. the judge is out of credits" in output
    assert "holds step 1 and is ready_to_use" in output
    assert (
        "RESUME_FROM = 'run-recovery'" if notebook else "--resume-from run-recovery --steps 2"
    ) in output


@pytest.mark.parametrize("loop", [train_rl, train_rl_async])
async def test_a_failure_inside_a_loop_reaches_the_recipes_save(loop):
    # The recipe's entry read, the loop's own, then the read after the error.
    trainer, recovery, service = clients(0, 0, 1)
    tasks = staged(2)
    for task in tasks:
        task.stage.release.set()
    tasks[1].stage.fails = True
    trainer.optim_step.return_value.result.return_value = SimpleNamespace(step=1)
    options = {"max_policy_lag": 0} if loop is train_rl_async else {}
    config = loop.Config(params=SAMPLED, group_size=2, **options)
    saved = Mock()
    with pytest.raises(RuntimeError, match="sandbox is gone"):
        async with recovery.save_on_error(trainer, on_saved=saved):
            await loop.train(
                trainer,
                AsyncMock(),
                Mock(batch=lambda index: [tasks[index]]),
                config,
                formatter=RUNTIME.formatter,
                steps=2,
            )
    trainer.save_state.assert_awaited_once_with("run-recovery")
    saved.assert_called_once_with(service.wait_checkpoint.return_value)


@pytest.mark.parametrize("notebook", [True, False])
def test_a_save_at_the_final_step_needs_no_more_training(notebook, capsys):
    _, _, service = clients(2)
    show_resume(service.wait_checkpoint.return_value, steps=2, notebook=notebook)
    output = capsys.readouterr().out
    assert "All training steps completed" in output
    assert "RESUME_FROM" not in output and "--resume-from" not in output
    assert ("CHECKPOINT_TO_TRY = 'run-recovery'" in output) == notebook


@pytest.mark.parametrize("entered", [0, 1])
async def test_no_new_step_has_no_save(entered, capsys):
    trainer, recovery, service = clients(entered, entered)
    saved = Mock()
    with pytest.raises(ValueError, match="empty"):
        await fail(trainer, recovery, ValueError("the batch is empty"), on_saved=saved)
    trainer.save_state.assert_not_awaited()
    saved.assert_not_called()
    assert "No new training steps" in capsys.readouterr().out


async def test_a_partial_update_is_refused_and_keeps_the_loops_error(capsys):
    trainer, recovery, service = clients(0, 1, resume_from="previous")
    trainer.save_state.side_effect = GradientsPending("Apply accumulated gradients before saving")
    failure, saved = RuntimeError("a batch was refused"), Mock()
    with pytest.raises(RuntimeError) as raised:
        await fail(trainer, recovery, failure, on_saved=saved)
    assert raised.value is failure
    [note] = failure.__notes__
    assert "partial update cannot be saved" in note and "'previous'" in note
    service.wait_checkpoint.assert_not_awaited()
    saved.assert_not_called()
    assert "ready_to_use" not in capsys.readouterr().out


async def test_a_lost_trainer_has_no_save_and_keeps_the_loops_error():
    trainer, recovery, service = clients(0, 1, state=RunState.FAILED)
    failure = RuntimeError("the trainer is gone")
    with pytest.raises(RuntimeError) as raised:
        await fail(trainer, recovery, failure)
    assert raised.value is failure
    assert "could not be saved (RuntimeError)" in failure.__notes__[0]
    trainer.save_state.assert_not_awaited()


async def test_a_cancelled_loop_has_no_save():
    trainer, recovery, service = clients(0, 1)
    with pytest.raises(asyncio.CancelledError):
        await fail(trainer, recovery, asyncio.CancelledError())
    assert trainer.status.await_count == 1
    trainer.save_state.assert_not_awaited()


async def test_an_unconfirmed_upload_keeps_the_loops_error_and_names_no_checkpoint(capsys):
    trainer, recovery, service = clients(0, 1)
    service.wait_checkpoint.side_effect = TimeoutError()
    failure, saved = ValueError("bad row"), Mock()
    with pytest.raises(ValueError) as raised:
        await fail(trainer, recovery, failure, on_saved=saved)
    assert raised.value is failure
    assert "could not be saved (TimeoutError)" in failure.__notes__[0]
    assert "Checkpoints page" in failure.__notes__[0]
    saved.assert_not_called()
    assert "ready_to_use" not in capsys.readouterr().out


async def test_resume_checks_target_and_model_before_allocating():
    _, _, service = clients(1)
    resume = Recovery(service=service, resume_from="saved")
    config = TrainingConfig(model="fake/model", kind=Full(), max_seq_len=16, tokens_per_step=64)
    saved = service.get_checkpoint_by_name.return_value
    resumed = await resume.prepare(config, steps=3)
    assert resumed.model is None and resumed.init_checkpoint_id == saved.id
    with pytest.raises(ValueError, match="trains nothing"):
        await resume.prepare(config, steps=1)
    saved.model_spec = ModelSpec(model="other", kind=Full())
    with pytest.raises(ValueError, match="original training settings"):
        await resume.prepare(config, steps=3)


BATCH_CONFIG = train_sft.Config(learning_rate=0.001, steps_ahead=1)


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("loop", [train_sft, train_rl, train_rl_async])
async def test_completed_target_returns_no_reports_or_work(loop, steps):
    trainer, _, _ = clients(2)
    if loop is train_sft:
        reports = await loop.train(trainer, Mock(), BATCH_CONFIG, steps=steps)
    else:
        config = loop.Config(params=SAMPLED, group_size=2)
        reports = await loop.train(
            trainer, AsyncMock(), Mock(), config, steps=steps, formatter=RUNTIME.formatter
        )
    assert reports == []
    trainer.publish_weights.assert_not_called()
    trainer.optim_step.assert_not_called()
