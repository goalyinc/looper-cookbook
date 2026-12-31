"""Training targets include the steps inherited from a checkpoint."""

import pytest

from looper_cookbook.recipes._steps import require_remaining_steps


@pytest.mark.parametrize("target", [15, 63])
def test_target_must_leave_work_after_resume(target: int) -> None:
    with pytest.raises(ValueError, match=f"at step 63.*final step of {target}.*64 or higher"):
        require_remaining_steps(63, target)


def test_one_more_step_is_enough() -> None:
    require_remaining_steps(63, 64)
