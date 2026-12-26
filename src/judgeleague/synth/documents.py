"""Read .txt and .md documents, cut them into passages and draw passages evenly."""

import random
import re
from collections.abc import Sequence
from pathlib import Path

SUFFIXES = (".txt", ".md")
_HEADING = r"#{1,6}[ \t]"
_HEADINGS_ONLY = re.compile(rf"(?:{_HEADING}[^\n]*\n?)+")


def _is_path(document: str) -> bool:
    """A single line that names a file; any other string is the document's text itself."""
    if "\n" in document or len(document) > 260:
        return False
    if document.strip().lower().endswith(SUFFIXES):
        return True
    try:
        return Path(document).is_file()
    except (OSError, ValueError):
        return False


def _read(document: str | Path) -> str:
    path = Path(document)
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"{path}: only {' and '.join(SUFFIXES)} documents can be read")
    if not path.is_file():
        raise ValueError(f"{path}: no such document")
    try:
        return path.read_text("utf-8-sig")
    except UnicodeError as error:
        raise ValueError(f"{path}: not UTF-8 text") from error


def _split(paragraph: str, size: int) -> list[str]:
    """A paragraph longer than size, cut after sentences, else at a space."""
    pieces = []
    for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
        while len(sentence) > size:
            cut = sentence.rfind(" ", 1, size)
            cut = cut if cut > 0 else size
            pieces.append(sentence[:cut])
            sentence = sentence[cut:].lstrip()
        pieces.append(sentence)
    return pieces


def passages(text: str, size: int) -> list[str]:
    """Passages of about size characters that do not cross a heading; headings stay with text."""
    found: list[str] = []
    headings = ""
    for section in re.split(rf"(?m)^(?={_HEADING})", text.replace("\r\n", "\n")):
        section = section.strip()
        if _HEADINGS_ONLY.fullmatch(section):
            headings += section + "\n"
            continue
        current = ""
        for paragraph in re.split(r"\n\s*\n", headings + section):
            paragraph = paragraph.strip()
            for piece in _split(paragraph, size) if len(paragraph) > size else [paragraph]:
                if (
                    current
                    and len(current) + len(piece) > size
                    and not (_HEADINGS_ONLY.fullmatch(current))
                ):
                    found.append(current)
                    current = ""
                current = f"{current}\n\n{piece}" if current else piece
        if current:
            found.append(current)
        headings = ""
    return found


def draw(
    documents: Sequence[str | Path], n: int, *, seed: int = 0, chunk_size: int = 1500
) -> list[tuple[str, str]]:
    """Up to n (document name, passage) pairs, taken from the documents in turn."""
    if isinstance(documents, str | Path):
        raise ValueError("documents must be a list of paths or texts")
    if n < 1:
        raise ValueError("n must be at least 1")
    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters")
    chooser = random.Random(seed)
    names: dict[str, int] = {}
    pools = []
    for number, document in enumerate(documents, 1):
        if isinstance(document, Path) or _is_path(document):
            name, text = Path(document).name, _read(document)
        else:
            name, text = f"document-{number}", document
        names[name] = names.get(name, 0) + 1
        if names[name] > 1:
            name = f"{name} ({names[name]})"
        if found := passages(text, chunk_size):
            chooser.shuffle(found)
            pools.append([(name, passage) for passage in found])
    if not pools:
        raise ValueError("the documents hold no text")
    chooser.shuffle(pools)
    drawn: list[tuple[str, str]] = []
    for turn in range(max(map(len, pools))):
        drawn += [pool[turn] for pool in pools if turn < len(pool)]
    return drawn[:n]
