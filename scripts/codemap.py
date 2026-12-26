"""Generate context/codemap.md from module docstrings and public signatures."""

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRS = ("src/judgeleague", "scripts")
OUTPUT = "context/codemap.md"
HEADER = """\
# Code Map (auto-generated — do not edit by hand)

> Regenerate: `python scripts/codemap.py`.
> Use: grep this file for a symbol, then open only that file and line range.

"""
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def _text(source: str, node: ast.AST) -> str:
    # Slice the source instead of ast.unparse, whose output varies between Python versions.
    return " ".join(ast.get_source_segment(source, node).split())


def _signature(source: str, node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    args = node.args

    def render(arg: ast.arg, default: ast.expr | None = None, prefix: str = "") -> str:
        out = prefix + arg.arg
        if arg.annotation:
            out += f": {_text(source, arg.annotation)}"
        if default:
            out += (" = " if arg.annotation else "=") + _text(source, default)
        return out

    positional = args.posonlyargs + args.args
    defaults = [None] * (len(positional) - len(args.defaults)) + args.defaults
    parts = [render(a, d) for a, d in zip(positional, defaults, strict=True)]
    if args.posonlyargs:
        parts.insert(len(args.posonlyargs), "/")
    if args.vararg:
        parts.append(render(args.vararg, prefix="*"))
    elif args.kwonlyargs:
        parts.append("*")
    parts += [render(a, d) for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True)]
    if args.kwarg:
        parts.append(render(args.kwarg, prefix="**"))
    returns = f" -> {_text(source, node.returns)}" if node.returns else ""
    return f"({', '.join(parts)}){returns}"


def _symbols(source: str, body: list[ast.stmt], depth: int = 1) -> list[str]:
    lines = []
    for node in body:
        if not isinstance(node, (ast.ClassDef, *_FUNCTIONS)) or node.name.startswith("_"):
            continue
        start = min(n.lineno for n in [node, *node.decorator_list])
        prefix = f"{'  ' * depth}L{start}-{node.end_lineno}"
        if isinstance(node, ast.ClassDef):
            bases = ", ".join(_text(source, b) for b in [*node.bases, *node.keywords])
            lines.append(f"{prefix} class {node.name}" + (f"({bases})" if bases else ""))
            lines += _symbols(source, node.body, depth + 1)
        else:
            kind = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
            lines.append(f"{prefix} {kind} {node.name}{_signature(source, node)}")
    return lines


def build(root: Path) -> str:
    """Return the code map text; raise ValueError if a module lacks a docstring."""
    paths = [p for d in SOURCE_DIRS for p in (root / d).rglob("*.py")]
    lines, undocumented = [], []
    for name, path in sorted((p.relative_to(root).as_posix(), p) for p in paths):
        source = path.read_text(encoding="utf-8-sig")
        tree = ast.parse(source, filename=name)
        doc = (ast.get_docstring(tree) or "").strip()
        if not doc:
            undocumented.append(name)
            continue
        lines.append(f"{name} — {doc.splitlines()[0]}")
        lines += _symbols(source, tree.body)
    if undocumented:
        raise ValueError(f"missing module docstring: {', '.join(undocumented)}")
    return HEADER + "".join(f"{line}\n" for line in lines)


def main(argv: list[str] | None = None, root: Path = ROOT) -> int:
    """Write the code map, or with --check report whether it is stale."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="fail if the code map is stale")
    check = parser.parse_args(argv).check
    try:
        content = build(root)
    except ValueError as error:
        print(f"codemap: {error}", file=sys.stderr)
        return 1
    target = root / OUTPUT
    if not check:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content.encode("utf-8"))
        print(f"codemap: wrote {OUTPUT}")
        return 0
    # read_text normalizes CRLF, so the checkout's line endings do not matter.
    if not target.is_file() or target.read_text(encoding="utf-8") != content:
        print(f"codemap: {OUTPUT} is stale; run `python scripts/codemap.py`", file=sys.stderr)
        return 1
    print(f"codemap: {OUTPUT} is up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
