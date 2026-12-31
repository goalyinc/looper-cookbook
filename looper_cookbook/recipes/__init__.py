"""The cookbook's entry points, each run as ``python -m looper_cookbook.recipes.<name>``."""

import argparse
import logging
from collections.abc import Mapping

from looper_sdk import Checkpoint


class RecipeHelp(argparse.ArgumentDefaultsHelpFormatter):
    """Show concrete defaults. The option's help explains values chosen at runtime."""

    def _get_help_string(self, action: argparse.Action) -> str:
        if action.default is None:
            return action.help or ""
        return super()._get_help_string(action) or ""


def tied_groups(metrics: Mapping[str, float]) -> str:
    """Describe ties in the final batch, excluding discarded replacement candidates."""
    groups = int(metrics.get("groups", 0))
    if not groups or "groups_trained" not in metrics:
        return ""
    tied = groups - int(metrics["groups_trained"])
    return f", tied groups {tied}/{groups} ({tied / groups:.0%})"


def show_resume(saved: Checkpoint, *, steps: int, notebook: bool) -> None:
    """Prints how to continue from ``saved``, a save made when training stopped
    before its final step ``steps``: a notebook's settings, or a script's flags."""
    if saved.version.step >= steps:
        print("All training steps completed. Use this checkpoint without repeating training.")
        if notebook:
            print(f"To try it, set CHECKPOINT_TO_TRY = {saved.name!r} in the sampling cell.")
    elif notebook:
        print(
            "After fixing the error, paste this line into Settings and rerun from there, "
            "keeping the other settings:\n"
            f"RESUME_FROM = {saved.name!r}"
        )
    else:
        print(f"After fixing the error, rerun with --resume-from {saved.name} --steps {steps}.")


_PROGRESS_HANDLER = "looper_cookbook.show_progress"


def show_progress() -> None:
    """Prints the SDK's startup progress, such as ``Run … is starting (35s
    elapsed).``: the SDK logs it on ``looper_sdk.progress`` and Python hides
    it by default. For a notebook cell or a script's entry point, since it
    changes how the whole program logs that name. Calling it again changes
    nothing."""
    progress = logging.getLogger("looper_sdk.progress")
    if any(handler.get_name() == _PROGRESS_HANDLER for handler in progress.handlers):
        return
    handler = logging.StreamHandler()
    handler.set_name(_PROGRESS_HANDLER)
    progress.addHandler(handler)
    progress.setLevel(logging.INFO)
    # A root handler that passes INFO, as a hosted notebook's may, would print each line again.
    progress.propagate = False
