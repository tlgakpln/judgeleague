"""Shared pieces of the text output: safe, narrow lines and missing values."""

import textwrap
import unicodedata
from collections.abc import Sequence

WIDTH = 100
MISSING = "not measured"
SHOWN = 8  # case ids listed before "and N more"


def safe(text: str) -> str:
    """Make outside text harmless on a terminal and printable on a cp1254 console."""
    visible = "".join(
        ch.encode("unicode_escape").decode("ascii") if unicodedata.category(ch)[0] == "C" else ch
        for ch in text
    )
    return visible.encode("cp1254", "backslashreplace").decode("cp1254")


def wrap(text: str, indent: str = "") -> list[str]:
    """Safe text as lines of at most WIDTH columns."""
    return textwrap.wrap(
        safe(text),
        WIDTH,
        initial_indent=indent,
        subsequent_indent=indent + "  ",
        break_on_hyphens=False,
    )


def row(cells: Sequence[tuple[str, int]]) -> str:
    """One table line of (text, width) cells."""

    def cell(text: str, width: int) -> str:
        text = safe(text)
        return (text if len(text) <= width else text[: width - 3] + "...").ljust(width)

    return "  ".join(cell(text, width) for text, width in cells).rstrip()


def number(value: float | None, spec: str = ".2f") -> str:
    """A value, or that it was not measured."""
    return MISSING if value is None else format(value, spec)


def span(low: float | None, high: float | None, spec: str = ".2f") -> str:
    """An interval as "low .. high"."""
    spec = spec.replace(".", "z.", 1)  # never "-0"
    return MISSING if low is None else f"{low:{spec}} .. {high:{spec}}"


def listed(items: Sequence[str]) -> str:
    """The first few items and how many more there are."""
    more = f" and {len(items) - SHOWN} more" if len(items) > SHOWN else ""
    return ", ".join(items[:SHOWN]) + more
