"""What a tutorial notebook keeps to, so the docs site can render it from the
file alone, and what a recipe notebook keeps to with it, so it runs in Colab
as it is."""

from __future__ import annotations

import ast
import copy
import getpass
import json
import logging
import os
import pathlib
import re
import sys
from collections.abc import Iterator
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from looper_cookbook._version import __version__ as cookbook_version
from looper_cookbook.recipes.health_rl import train
from looper_cookbook.tests import notebooks
from looper_sdk import __version__ as sdk_version

TUTORIALS = notebooks.tutorials()
RECIPES = notebooks.recipes()
every_tutorial = pytest.mark.parametrize("path", TUTORIALS, ids=lambda path: path.stem)
every_notebook = pytest.mark.parametrize(
    "path", TUTORIALS + RECIPES, ids=lambda path: f"{path.parent.name}/{path.stem}"
)


@pytest.fixture(autouse=True)
def _progress_logger_as_found() -> Iterator[None]:
    # A notebook run here calls ``show_progress``, which changes the logger for the whole process.
    progress = logging.getLogger("looper_sdk.progress")
    found = (progress.handlers[:], progress.level, progress.propagate)
    yield
    progress.handlers[:], progress.level, progress.propagate = found


def test_the_tutorials_and_recipes_are_found() -> None:
    assert TUTORIALS and RECIPES


@pytest.mark.parametrize("path", RECIPES, ids=lambda path: path.stem)
def test_recipe_recovery_is_enabled_and_starts_fresh(path: pathlib.Path) -> None:
    cells = notebooks.read(path)
    assert notebooks.parameters(cells)["RESUME_FROM"] is None
    code = "\n".join(c.source for c in cells if c.kind == "code")
    calls = [
        (n.func.attr, n.keywords)
        for n in ast.walk(
            ast.parse("\n".join(line for line in code.splitlines() if not line.startswith("%")))
        )
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    if path.stem in ("health_rl", "code_rl"):
        assert "--resume-from" in code
        assert any(
            name == "main"
            and any(
                arg.arg == "notebook" and ast.literal_eval(arg.value) is True for arg in keywords
            )
            for name, keywords in calls
        )
    else:
        assert any(name == "prepare" for name, _ in calls)
        assert any(name == "save_on_error" for name, _ in calls)


def test_a_recipe_notebook_is_named_by_its_recipe() -> None:
    names = {path.name for path in RECIPES}
    assert names == {
        "lora_sft.ipynb",
        "full_sft.ipynb",
        "lora_rl.ipynb",
        "full_rl.ipynb",
        "health_rl.ipynb",
        "code_rl.ipynb",
    }


@every_tutorial
def test_a_tutorial_is_named_by_its_number(path: pathlib.Path) -> None:
    assert re.fullmatch(r"[1-9]\d\d_[a-z0-9_]+\.ipynb", path.name)


@every_notebook
def test_a_tutorial_opens_with_its_only_title(path: pathlib.Path) -> None:
    cells = notebooks.read(path)
    assert cells[0].kind == "markdown" and cells[0].source.startswith("# ")
    markdown = "\n".join(notebooks.prose(cell.source) for cell in cells if cell.kind == "markdown")
    assert len(re.findall(r"^# ", markdown, flags=re.MULTILINE)) == 1


@every_notebook
def test_a_tutorials_markdown_attaches_nothing(path: pathlib.Path) -> None:
    # The site's build refuses raw HTML and images (test_docs.py builds it).
    for cell in notebooks.read(path):
        if cell.kind == "markdown":
            assert not cell.attachments


@every_notebook
def test_a_tutorial_links_to_tutorials_and_public_urls_alone(path: pathlib.Path) -> None:
    # A notebook beside it opens by its name in Colab and on GitHub alike.
    names = {notebook.name for notebook in path.parent.glob("*.ipynb")}
    for cell in notebooks.read(path):
        if cell.kind == "markdown":
            for target in re.findall(r"\]\(([^)\s]+)", notebooks.prose(cell.source)):
                # By file name alone: the site's heading anchors and Jupyter's differ.
                assert target.startswith("https://") or target in names, target


@every_notebook
def test_a_tutorials_outputs_are_text(path: pathlib.Path) -> None:
    for cell in notebooks.read(path):
        for output in cell.outputs:
            assert output["output_type"] in ("stream", "execute_result"), output["output_type"]
            # What the cell printed: a warning or a progress bar on stderr is not the tutorial's.
            assert output.get("name", "stdout") == "stdout"
            assert set(output.get("data", {})) <= {"text/plain"}


@every_notebook
def test_a_tutorials_parameters_are_literals(path: pathlib.Path) -> None:
    assert notebooks.parameters(notebooks.read(path))


@every_notebook
def test_a_tutorial_pins_its_package_in_the_first_code_cell(path: pathlib.Path) -> None:
    code = [cell.source for cell in notebooks.read(path) if cell.kind == "code"]
    # A notebook that imports the cookbook pins it, which installs the SDK; one with the SDK
    # alone pins the SDK.
    package, version = (
        ("goaly-looper-cookbook", cookbook_version)
        if re.search(r"^\s*(?:from|import) looper_cookbook\b", "\n".join(code), re.MULTILINE)
        else ("goaly-looper", sdk_version)
    )
    pins = re.findall(r"""\b(goaly-looper(?:-cookbook)?)==([^\s"']+)""", "\n".join(code))
    assert pins == [(package, version)]
    assert code[0].startswith("%pip install ")
    assert f'"{package}=={version}"' in code[0]


@every_notebook
def test_a_notebook_shows_the_sdks_startup_progress_before_it_starts_a_client(
    path: pathlib.Path,
) -> None:
    starts = ("create_training_client", "create_sampling_client", "train.main(", "train.sample(")
    cells = [cell for cell in notebooks.read(path) if cell.kind == "code"]
    started = [i for i, cell in enumerate(cells) if any(s in cell.source for s in starts)]
    if started:
        shown = next(i for i, cell in enumerate(cells) if "show_progress()" in cell.source)
        assert shown <= started[0]


@every_notebook
def test_training_cells_report_their_planned_final_step(path: pathlib.Path) -> None:
    for cell in notebooks.read(path):
        if cell.kind != "code":
            continue
        tree = ast.parse(notebooks.python(cell.source))
        for call in ast.walk(tree):
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute):
                if call.func.attr == "create_training_client":
                    assert any(arg.arg == "expected_steps" for arg in call.keywords)


@every_notebook
def test_a_tutorial_takes_the_key_from_its_placeholder(path: pathlib.Path) -> None:
    cells = notebooks.read(path)
    source = "\n".join(cell.source for cell in cells if cell.kind == "code")
    sessions = source.count("ServiceClient.Config(")
    # A notebook that runs a recipe's script passes the key in the environment the script reads.
    scripts = source.count('os.environ["LOOPER_API_KEY"] = API_KEY')
    # The reader pastes the key once, in the settings cell, and every session sends it.
    assert source.count("api_key=API_KEY") == sessions
    sessions += scripts
    assert notebooks.parameters(cells).get("API_KEY") == ("YOUR_API_KEY" if sessions else None)


async def test_health_colab_reads_the_judge_url_before_prompting_for_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def secret(name: str) -> str:
        assert name == "TRAINING_JUDGE_URL"
        return "https://judge.invalid:0/v1"

    colab = ModuleType("google.colab")
    monkeypatch.setattr(colab, "userdata", SimpleNamespace(get=secret), raising=False)
    monkeypatch.setitem(sys.modules, "google.colab", colab)
    with pytest.raises(ValueError, match="TRAINING_JUDGE_URL.*port"):
        await notebooks.run(notebooks.RECIPES / "health_rl.ipynb", {})


@pytest.mark.parametrize("port", ["bad", "0", "65536", ""])
async def test_health_trial_refuses_invalid_ports_before_key_entry(port: str) -> None:
    with pytest.raises(ValueError, match="TRAINING_JUDGE_URL.*port"):
        await notebooks.run(
            notebooks.RECIPES / "health_rl.ipynb",
            {"TRAINING_JUDGE_URL": f"https://judge.invalid:{port}/v1"},
        )


async def test_health_trial_leaves_looper_key_errors_to_the_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LOOPER_API_KEY", "original")
    monkeypatch.setattr(
        getpass, "getpass", lambda label: "bad key" if "Looper" in label else "judge"
    )
    with pytest.raises(ValueError, match="LOOPER_API_KEY") as error:
        await notebooks.run(
            notebooks.RECIPES / "health_rl.ipynb",
            {
                "TRAINING_JUDGE_URL": "https://judge.invalid/v1",
                "BASE_URL": "https://looper.invalid",
            },
        )
    assert "bad key" not in str(error.value)
    assert os.environ["LOOPER_API_KEY"] == "original"


@pytest.mark.parametrize(("conversations", "count"), [(0, 2), (10, 3)])
async def test_health_trial_prompts_only_for_needed_keys_and_restores_the_environment(
    conversations: int,
    count: int,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    path = notebooks.RECIPES / "health_rl.ipynb"
    prompts = []

    def enter(prompt: str) -> str:
        prompts.append(prompt)
        return "trial-secret" if len(prompts) < count else ""

    monkeypatch.setattr(getpass, "getpass", enter)
    monkeypatch.setenv("LOOPER_API_KEY", "original")
    monkeypatch.delenv("TRAINING_JUDGE_API_KEY", raising=False)
    missing = "BENCHMARK_JUDGE_API_KEY" if conversations else "TRAINING_JUDGE_API_KEY"
    with pytest.raises(SystemExit, match=missing):
        await notebooks.run(
            path,
            {
                "TRAINING_JUDGE_URL": "https://judge.invalid:8443/v1",
                "EVAL_CONVERSATIONS": conversations,
                "RESUME_FROM": "saved-run",
                "BASE_URL": "https://looper.invalid",
            },
        )
    assert len(prompts) == count
    assert prompts[0] == "Looper API key: "
    assert "Training judge (https://judge.invalid:8443/v1)" in prompts[1]
    if conversations:
        assert "HealthBench" in prompts[2]
    output = capsys.readouterr().out
    assert ("Resuming repeats the paid baseline" in output) == bool(conversations)
    assert "api.looper.goaly.ai" not in output
    assert "trial-secret" not in output
    assert "If training stops with an error, it tries to save completed steps." in output
    assert "save every" not in output.lower()
    assert ("HealthBench: off" in output) == (conversations == 0)
    assert os.environ["LOOPER_API_KEY"] == "original"
    assert "TRAINING_JUDGE_API_KEY" not in os.environ


async def test_health_sampling_needs_no_judge_settings_and_restores_the_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cells = notebooks.read(notebooks.RECIPES / "health_rl.ipynb")
    [cell] = [cell for cell in cells if cell.kind == "code" and "CHECKPOINT_TO_TRY" in cell.source]
    source = cell.source.replace("CHECKPOINT_TO_TRY = None", 'CHECKPOINT_TO_TRY = "saved"')
    asked = []

    async def sample(*arguments: str) -> None:
        asked.append((arguments, os.environ["LOOPER_API_KEY"]))

    monkeypatch.setattr(train, "sample", sample)
    monkeypatch.setattr(getpass, "getpass", lambda label: "trial-secret")
    monkeypatch.setenv("LOOPER_API_KEY", "original")
    # The settings cell alone has run: the review cell, which needs a judge URL, has not.
    namespace = notebooks.parameters(cells)
    code = compile(source, "sampling cell", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    await eval(code, namespace)
    question = "My ankle has been swollen for a week. Should I worry?"
    settings = ("https://api.looper.goaly.ai", "my-first-project", "Qwen/Qwen3.5-9B")
    assert asked == [((*settings, "saved", question), "trial-secret")]
    assert os.environ["LOOPER_API_KEY"] == "original"


@every_tutorial
def test_the_index_lists_a_tutorial(path: pathlib.Path) -> None:
    assert f"({path.name})" in (notebooks.TUTORIALS / "index.md").read_text()


def test_a_cells_python_skips_its_magics() -> None:
    source = '%pip install -q "goaly-looper"\n!ls\nx = 1\n    %time y = 2'
    assert notebooks.python(source) == "\n\nx = 1\n"


def test_prose_leaves_code_out() -> None:
    source = "# Title\n\n```text\n# not a title <b>\n```\n\nUse `<think>` here."
    assert notebooks.prose(source) == "# Title\n\n\n\nUse  here."


def code_cell(*lines: str, tags: tuple[str, ...] = ()) -> dict[str, Any]:
    metadata = {"tags": list(tags)} if tags else {}
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": metadata,
        "outputs": [],
        "source": list(lines),
    }


def saved_notebook(path: pathlib.Path, *cells: dict[str, Any]) -> dict[str, Any]:
    title = {"cell_type": "markdown", "metadata": {}, "source": ["# Example"]}
    notebook = {"cells": [title, *cells], "metadata": {}, "nbformat": 4, "nbformat_minor": 5}
    for number, cell in enumerate(notebook["cells"]):
        cell["id"] = f"cell-{number}"
    path.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    return notebook


async def test_record_saves_what_each_code_cell_printed(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "999_example.ipynb"
    saved = saved_notebook(
        path,
        code_cell('PROJECT = "my-first-project"', tags=("parameters",)),
        code_cell("import asyncio\n", "await asyncio.sleep(0)\n", "print(PROJECT)\nprint('done')"),
        code_cell("quiet = True"),
    )
    await notebooks.record(path, {"PROJECT": "another-project"})
    expected = copy.deepcopy(saved)
    for count, cell in enumerate(expected["cells"][1:], start=1):
        cell["execution_count"] = count
    stream = {"name": "stdout", "output_type": "stream", "text": ["another-project\n", "done\n"]}
    expected["cells"][2]["outputs"] = [stream]
    assert json.loads(path.read_text(encoding="utf-8")) == expected


async def test_record_writes_nothing_when_a_cell_fails(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "999_example.ipynb"
    saved_notebook(
        path,
        code_cell("X = 1", tags=("parameters",)),
        code_cell("print('printed before the failure')"),
        code_cell("raise RuntimeError('the service refused')"),
    )
    before = path.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="the service refused"):
        await notebooks.record(path, {})
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("path", RECIPES, ids=lambda path: path.stem)
def test_recipes_use_the_configured_endpoint_and_can_sample_a_saved_run(path):
    cells = notebooks.read(path)
    assert notebooks.parameters(cells)["BASE_URL"] == "https://api.looper.goaly.ai"
    source = "\n".join(cell.source for cell in cells if cell.kind == "code")
    if path.stem in {"code_rl", "health_rl"}:
        assert '"--url", BASE_URL' in source
    assert source.count("base_url=BASE_URL") == source.count("ServiceClient.Config(")
    assert "CHECKPOINT_TO_TRY" in source
