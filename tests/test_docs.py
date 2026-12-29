"""The documentation holds: links, file names, commands, options and the code on its pages."""

import json
import os
import re
from pathlib import Path

import pytest
import typer

from judgeleague import load_results
from judgeleague.cli import app
from judgeleague.metrics.base import _REGISTRY

ROOT = Path(__file__).resolve().parent.parent
PAGES = [
    *ROOT.glob("*.md"),
    *ROOT.glob("docs/*.md"),
    *ROOT.glob("examples/*/README.md"),
]
PAGES = [p for p in PAGES if p.name not in ("CLAUDE.md", "AGENTS.md", "GEMINI.md", "SETUP.md")]
REPO = re.compile(
    r"https://(github\.com/tlgakpln/judgeleague/(blob|tree)|raw\.githubusercontent\.com/tlgakpln/judgeleague)/main/"
)
LINK = re.compile(r"\]\(([^)\s]+)\)|(?:href|src|srcset)=\"([^\"]+)\"")
PYTEST_OPTIONS = {"--judgeleague-update-baseline"}


def _split(page: Path) -> tuple[str, list[tuple[str, str]]]:
    """(prose, [(language, code)]) of a markdown page."""
    text = page.read_text("utf-8")
    blocks = re.findall(r"^```(\w*)\n(.*?)^```$", text, re.MULTILINE | re.DOTALL)
    return re.sub(r"^```.*?^```$", "", text, flags=re.MULTILINE | re.DOTALL), blocks


def _anchors(page: Path) -> set[str]:
    headings = re.findall(r"^#+ +(.+)$", _split(page)[0], re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in headings}


def _code(page: Path) -> list[str]:
    """Every inline code span and every line of every code block."""
    prose, blocks = _split(page)
    spans = [s.replace("\n", " ") for s in re.findall(r"`([^`]+)`", prose)]
    return spans + [line.strip() for _, code in blocks for line in code.splitlines()]


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_and_file_names_exist(page):
    for target in (a or b for a, b in LINK.findall(_split(page)[0])):
        if repo := REPO.match(target):  # the README is also the PyPI page: absolute links
            target = os.path.relpath(ROOT / target[repo.end() :], page.parent).replace("\\", "/")
        if "://" in target or target.startswith("mailto:"):
            continue
        name, _, anchor = target.partition("#")
        found = (page.parent / name).resolve() if name else page
        assert found.exists(), f"broken link {target}"
        if anchor:
            assert anchor in _anchors(found), f"no heading for {target}"
    for span in _code(page):
        if re.fullmatch(r"(src|tests|docs|examples|scripts|\.github)/[\w./-]+", span):
            assert (ROOT / span).exists(), f"no file {span}"
        if re.fullmatch(r"(importers|metrics|providers|trust)/[\w.]+\.py", span):
            assert (ROOT / "src" / "judgeleague" / span).exists(), f"no module {span}"


def _options(command) -> set[str]:
    return {o for p in command.params for o in [*p.opts, *p.secondary_opts]} | {"--help"}


def test_commands_and_options_exist():
    group = typer.main.get_command(app)
    every = set().union(*(_options(c) for c in group.commands.values()), _options(group))
    seen = set()
    for page in PAGES:
        for line in _code(page):
            line = line.split(" #")[0]
            call = re.match(r"(?:\$ )?(?:[A-Z_]+=\S+ )?judgeleague +(\S+)(.*)", line)
            options = set(re.findall(r"(?<![\w-])--[a-z][\w-]*", line))
            if call:
                name, rest = call.groups()
                if name.startswith("-"):
                    assert name in _options(group), f"{page.name}: {line}"
                    continue
                assert name in group.commands, f"{page.name}: no command in {line!r}"
                unknown = options - _options(group.commands[name])
                assert not unknown, f"{page.name}: {unknown} in {line!r}"
                seen.add(name)
            elif line.startswith("--"):
                first = line.split()[0]
                assert first in every | PYTEST_OPTIONS, f"{page.name}: unknown option {line!r}"
            elif line.startswith("pytest "):
                ours = {o for o in options if o.startswith("--judgeleague")}
                assert ours <= PYTEST_OPTIONS, f"{page.name}: {line}"
    assert seen == set(group.commands), "every command is documented"


@pytest.mark.parametrize("name", ["extending.md", "migrating.md"])
def test_python_on_the_page_runs(name, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assertion = {"type": "contains", "value": "30"}
    item = {
        "promptIdx": 0,
        "provider": {"id": "p"},
        "vars": {"question": "Returns?"},
        "response": {"output": "30 days."},
        "gradingResult": {"componentResults": [{"score": 1, "assertion": assertion}]},
    }
    other = item | {"provider": {"id": "q"}}
    data = {"results": {"results": [item, other]}}
    Path("promptfoo.json").write_text(json.dumps(data), encoding="utf-8")
    namespace = {"__name__": f"page_{name[:-3]}"}
    blocks = [code for language, code in _split(ROOT / "docs" / name)[1] if language == "python"]
    assert blocks
    try:
        for code in blocks:
            exec(compile(code, name, "exec"), namespace)
        if name == "migrating.md":
            run, _ = load_results("results.jsonl")
            assert [(s.metric, s.value) for s in run.scores] == [("contains", 1.0)]
    finally:
        for kind in ("fits_in_80_characters", "max_words"):
            _REGISTRY.pop(kind, None)


def test_the_listed_prompt_files_are_all_of_them():
    page = (ROOT / "docs" / "extending.md").read_text("utf-8")
    prompts = ROOT / "src" / "judgeleague" / "metrics" / "prompts"
    for folder in prompts.iterdir():
        if folder.is_dir():
            assert all(f"`{file.name}`" in page for file in folder.glob("*.yaml"))
            assert len(list(folder.glob("*.yaml"))) == 13
