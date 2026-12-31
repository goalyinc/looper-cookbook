"""What ``show_progress`` prints of the SDK's logging, and what it leaves
alone (looper_cookbook/recipes/__init__.py)."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from looper_cookbook.recipes import show_progress


@pytest.fixture(autouse=True)
def _progress_logger_as_found() -> Iterator[None]:
    progress = logging.getLogger("looper_sdk.progress")
    found = (progress.handlers[:], progress.level, progress.propagate)
    yield
    progress.handlers[:], progress.level, progress.propagate = found


def test_it_prints_each_progress_message_once(capsys: pytest.CaptureFixture[str]) -> None:
    show_progress()
    show_progress()
    logging.getLogger("looper_sdk.progress").info("Run r is ready (%ds elapsed).", 41)
    logging.getLogger("looper_sdk.progress").warning("Run r is waiting: it is queued for GPUs")
    printed = capsys.readouterr()
    assert printed.out == ""
    assert printed.err == "Run r is ready (41s elapsed).\nRun r is waiting: it is queued for GPUs\n"


def test_progress_is_hidden_until_it_is_called(capsys: pytest.CaptureFixture[str]) -> None:
    logging.getLogger("looper_sdk.progress").info("Run r is ready (41s elapsed).")
    assert capsys.readouterr().err == ""


def test_it_leaves_the_sdks_other_messages_hidden(capsys: pytest.CaptureFixture[str]) -> None:
    show_progress()
    logging.getLogger("looper_sdk.transport").info("POST /v1/runs: unavailable; sending it again")
    assert capsys.readouterr().err == ""


def test_a_root_handler_does_not_print_progress_a_second_time(
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = logging.getLogger()
    passes_info = logging.StreamHandler()
    root.addHandler(passes_info)
    try:
        show_progress()
        logging.getLogger("looper_sdk.progress").info("Run r is ready (41s elapsed).")
    finally:
        root.removeHandler(passes_info)
    assert capsys.readouterr().err == "Run r is ready (41s elapsed).\n"
