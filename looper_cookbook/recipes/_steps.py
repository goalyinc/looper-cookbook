"""The final optimizer step includes progress inherited from a checkpoint."""


def require_remaining_steps(current: int, target: int) -> None:
    if target <= current:
        raise ValueError(
            f"Training is already at step {current}, so a final step of {target} trains nothing. "
            f"Set the final step to {current + 1} or higher."
        )
