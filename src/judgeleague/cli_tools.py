"""judgeleague plan and judgeleague clean."""

import os
import sqlite3
import stat
from pathlib import Path
from typing import Annotated

import typer

from judgeleague.cli_base import CONFIG, ConfigOption, app, guarded, say, store_path

_DISCORDANCE = 0.2  # assumed share of cases that change between two pass/fail runs


@app.command()
@guarded
def plan(
    detect: Annotated[
        float | None, typer.Option(help="Difference between two runs to detect, e.g. 0.1.")
    ] = None,
    margin: Annotated[
        float | None, typer.Option(help="Half width of one mean's interval, e.g. 0.05.")
    ] = None,
    sd: Annotated[
        float | None,
        typer.Option(help="Spread: of per-case differences (--detect) or scores (--margin)."),
    ] = None,
    ref: Annotated[
        str | None, typer.Option("--run", metavar="REF", help="Use the spread of this run.")
    ] = None,
    config: ConfigOption = Path(CONFIG),
) -> None:
    """How many test cases are needed? Without options: to detect a difference of 0.1."""
    import numpy as np

    from judgeleague.baseline import resolve_run
    from judgeleague.trust.collect import collect_scores
    from judgeleague.trust.power import n_for_difference, n_for_half_width

    if ref and sd is not None:
        raise ValueError("give --sd or --run, not both")
    for option, value in (("--detect", detect), ("--margin", margin)):
        if value is not None and not 0 < value <= 1:
            raise ValueError(f"{option} must be above 0 and at most 1, not {value:g}")
    if detect is None and margin is None:
        detect = 0.1
    spreads = [("", sd, 0.5)]  # (label, spread, mean)
    if ref:
        spreads = []
        for metric, cases in collect_scores(resolve_run(ref, store_path(config))).items():
            values = np.array([np.mean(c.values) for c in cases.values() if c.values])
            if len(values) < 2:
                say(f"{metric}: too few scored cases to measure a spread")
                continue
            binary = bool(np.isin(values, (0, 1)).all())
            spread = None if binary else float(values.std(ddof=1))
            spreads.append((f"{metric}: ", spread, float(values.mean())))
    for label, spread, mean in spreads:
        if margin is not None:
            needed = n_for_half_width(margin, mean=mean, std=spread)
            basis = f"score spread {spread:.2f}" if spread is not None else "pass/fail scores"
            say(
                f"{label}To know a mean score to within {margin:g} you need about {needed} cases "
                f"({basis}, 95% confidence)."
            )
        if detect is not None:
            if spread:
                needed = n_for_difference(detect, sd=spread)
                basis = f"spread of the differences {spread:.2f}"
                if ref:
                    basis += ", a rough guess from the spread of one run"
            else:
                needed = n_for_difference(detect, discordance=_DISCORDANCE)
                basis = f"assuming {_DISCORDANCE:.0%} of cases change between pass and fail"
            say(
                f"{label}To detect a difference of {detect:g} between two runs you need about "
                f"{needed} cases ({basis}; 80% power)."
            )


def _is_link(path: Path) -> bool:
    """A symlink or a Windows junction."""
    info = os.lstat(path)
    reparse = getattr(info, "st_file_attributes", 0) & getattr(
        stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0
    )
    return stat.S_ISLNK(info.st_mode) or bool(reparse)


def _walk(folder: Path, files: list[Path], folders: list[Path], links: list[Path]) -> None:
    """Everything below folder, deepest folders first; links are noted, never entered."""
    for path in sorted(folder.iterdir()):
        if _is_link(path):
            links.append(path)
        elif path.is_dir():
            _walk(path, files, folders, links)
            folders.append(path)
        else:
            files.append(path)


@app.command()
@guarded
def clean(
    yes: Annotated[bool, typer.Option("--yes", help="Do not ask.")] = False,
    cache_only: Annotated[bool, typer.Option("--cache-only", help="Keep the runs.")] = False,
    keep: Annotated[
        int | None, typer.Option(min=0, help="Delete runs except the N newest; keep the cache.")
    ] = None,
    config: ConfigOption = Path(CONFIG),
) -> None:
    """Delete stored runs and cached answers in the .judgeleague folder."""
    from judgeleague.store import Store

    folder = config.parent / ".judgeleague"
    if cache_only and keep is not None:
        raise ValueError("give --cache-only or --keep, not both")
    if not os.path.lexists(folder):
        say(f"nothing to clean: {folder} does not exist")
        return
    if _is_link(folder) or not folder.is_dir():
        raise ValueError(f"{folder} is a link or not a folder; nothing was deleted")
    files: list[Path] = []
    folders: list[Path] = []
    links: list[Path] = []
    _walk(folder, files, folders, links)
    database = folder / "runs.db"
    try:
        stored = Store(database).list_runs() if database in files else []
    except (RuntimeError, ValueError, sqlite3.Error):
        if keep is not None:
            raise
        stored = []  # a damaged or newer database can still be deleted
        say(f"warning: {database} cannot be read", err=True)
    cache = [f for f in files if folder / "cache" in f.parents]
    size = sum(f.stat().st_size for f in files) / 1e6
    say(f"{folder}: {len(stored)} run(s), {len(cache)} cached answer(s), {size:.1f} MB")
    if links:
        say(f"{len(links)} link(s) are left alone")
    if keep is not None:
        old = stored[keep:]
        what = f"delete {len(old)} run(s), keeping the {min(keep, len(stored))} newest"
        if not old:
            say("nothing to delete")
            return
    else:
        what = "delete the cache" if cache_only else "delete everything in it"
    if not yes and not typer.confirm(f"Really {what}? This cannot be undone."):
        say("nothing was deleted")
        return
    if keep is not None:
        store = Store(database)
        for summary in old:
            store.delete_run(summary.id)
        db = sqlite3.connect(database, isolation_level=None)
        try:
            db.execute("VACUUM")  # or the deleted answers stay readable in the file
        finally:
            db.close()
    else:
        for path in cache if cache_only else files:
            path.unlink()
        inside = [f for f in folders if not cache_only or f.is_relative_to(folder / "cache")]
        for path in inside + ([] if cache_only else [folder]):
            if not any(path.iterdir()):
                path.rmdir()
    say("done")
