"""The page next to a labels file: every row with its pictures and recordings."""

from collections.abc import Sequence
from pathlib import Path

from judgeleague.core.types import Attachment
from judgeleague.html_report import _asset, _hash
from judgeleague.report_assets.text import esc
from judgeleague.trust.labels import LabelFile


def file_problem(attachment: Attachment) -> str | None:
    """Why a local file cannot be shown as the one of the run; None if it can.

    A file without a recorded sha256 is only checked to be readable, and a network share is not
    contacted at all.
    """
    if attachment.uri.replace("\\", "/").startswith("//"):
        return None
    from judgeleague.providers.files import digest_attachment

    try:
        digest_attachment(attachment)
    except ValueError as error:
        return "missing" if isinstance(error.__cause__, OSError) else "changed since the run"
    return None


def _file(file: LabelFile) -> str:
    """A picture, a player or a link for a local file; only text for anything else."""
    _, address, attachment, problem = file
    name = esc(address)
    unsure = "" if attachment.sha256 else " (content not recorded: it may have changed)"
    if problem:
        return f'<li><span class="unreliable">({problem})</span> {name}</li>'
    if attachment.is_remote:
        return f'<li>{name} <span class="muted">(remote, not loaded)</span></li>'
    uri = Path(address).as_uri()
    src = esc(uri)
    shown = uri.startswith("file:///")  # a network share is not contacted just by opening
    if shown and attachment.kind == "image":
        player = f'<img src="{src}" alt="{name}" loading="lazy">'
    elif shown and attachment.kind == "audio":
        player = f'<audio controls preload="metadata" src="{src}"></audio>'
    else:
        return f'<li><a href="{src}" rel="noreferrer">{name}</a></li>'
    return f'<li class="media">{player}<span class="muted">{name}{unsure}</span></li>'


def _part(title: str, text: str, files: Sequence[LabelFile] = ()) -> str:
    items = "".join(map(_file, files))
    listed = f"<ul>{items}</ul>" if items else ""
    return f"<h3>{title}</h3><pre>{esc(text) or '(empty)'}</pre>{listed}"


def _row(number: int, row: dict, files: Sequence[LabelFile]) -> str:
    given, made = ([f for f in files if f[0] == side] for side in ("input", "output"))
    return (
        f"<section><h2>Row {number}: {esc(row['id'])}</h2>"
        f"{_part('Input', row['input'], given)}{_part('Output', row['output'], made)}"
        f"{_part('Expected', row['expected'])}</section>"
    )


def label_page_html(drawn: Sequence[tuple[dict, list[LabelFile]]], labels_name: str) -> str:
    """The rows of draw_for_labeling() as one page without scripts; no judge scores.

    Local files are referred to, not embedded; a remote address is never loaded. Rows are
    numbered as a spreadsheet numbers them, below the header row of labels_name.
    """
    css = _asset("report.css")
    policy = (
        f"default-src 'none'; style-src {_hash(css)}; img-src file:; media-src file:; "
        "base-uri 'none'; form-action 'none'"
    )
    body = "".join(_row(number, row, files) for number, (row, files) in enumerate(drawn, 2))
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        f'<meta http-equiv="Content-Security-Policy" content="{policy}">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        '<meta name="referrer" content="no-referrer">\n'
        "<title>Outputs to label · JudgeLeague</title>\n"
        f"<style>{css}</style>\n</head>\n<body>\n<header>{_asset('owl.svg')}<div>"
        "<p>JudgeLeague</p><h1>Outputs to label</h1></div></header>\n<main>"
        '<p class="note">This page only shows the rows: type each label in the label column of '
        f"{esc(labels_name)}. It shows the files as they are now, so do not change or replace them "
        f"until you have finished.</p>{body}</main>\n</body>\n</html>\n"
    )
