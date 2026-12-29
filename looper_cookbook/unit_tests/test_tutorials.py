"""What a tutorial notebook keeps to, so the docs site can render it from the
file alone, and what a recipe notebook keeps to with it, so it runs in Colab
as it is."""

from __future__ import annotations

import ast
import copy
import json
import pathlib
import re
from typing import Any

import pytest

from looper_cookbook._version import __version__ as cookbook_version
from looper_cookbook.tests import notebooks
from looper_sdk import __version__ as sdk_version

TUTORIALS = notebooks.tutorials()
RECIPES = notebooks.recipes()
every_tutorial = pytest.mark.parametrize("path", TUTORIALS, ids=lambda path: path.stem)
every_notebook = pytest.mark.parametrize(
    "path", TUTORIALS + RECIPES, ids=lambda path: f"{path.parent.name}/{path.stem}"
)


def test_the_tutorials_and_recipes_are_found() -> None:
    assert TUTORIALS and RECIPES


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
