"""What the commands share: the typer app, error handling and paths."""

# Heavy modules are imported inside the commands, so that --help starts quickly.
import functools
import re
import sqlite3
import sys
import warnings
from pathlib import Path
from typing import Annotated

import typer

CONFIG = "judgeleague.yaml"
BASELINE = "judgeleague.baseline.json"
_HELP = """Evaluate LLM apps and see how far the scores can be trusted.

Exit codes: 0 fine (an inconclusive comparison is fine too, and says so); 1 proven regression,
critical violation or minimum pass rate missed; 2 usage or configuration error; 3 no answer: the
run stopped unfinished (cost limit or interrupt), over 10% of the scores are invalid, or
nothing could be compared.
"""
app = typer.Typer(
    help=_HELP,
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    rich_markup_mode=None,
)
ConfigOption = Annotated[
    Path, typer.Option("--config", help="Its folder holds the runs; thresholds are read from it.")
]
JsonOption = Annotated[bool, typer.Option("--json", help="Print only JSON on stdout.")]


def say(text: str, *, err: bool = False) -> None:
    typer.echo(text.rstrip("\n"), err=err)


def _show_warning(message, category, filename, lineno, file=None, line=None) -> None:
    """One plain line per warning, with command options instead of Python arguments."""
    text = re.sub(r"resume=['\"]?([\w-]+)['\"]?", r"--resume \1", str(message))
    say(f"warning: {text.replace('update_lock=True', '--update-lock')}", err=True)


def guarded(command):
    """Turn expected errors into one line and an exit code."""

    @functools.wraps(command)
    def wrapper(*args, **kwargs):
        from judgeleague.pipeline import BudgetExceededError
        from judgeleague.providers.base import ProviderError

        with warnings.catch_warnings():
            warnings.simplefilter("default")
            warnings.showwarning = _show_warning
            try:
                return command(*args, **kwargs)
            except (typer.Exit, typer.Abort):  # both are RuntimeErrors
                raise
            except BudgetExceededError as error:
                text = re.sub(r"resume=['\"]?([\w-]+)['\"]?", r"--resume \1", str(error))
                say(f"stopped: {text.replace('max_cost_usd', '--max-cost')}", err=True)
                raise typer.Exit(3) from None
            except KeyboardInterrupt:
                say("stopped: interrupted", err=True)
                raise typer.Exit(3) from None
            except FileNotFoundError as error:
                say(f"error: file not found: {error.filename}", err=True)
                raise typer.Exit(2) from None
            except (ValueError, OSError, RuntimeError, ProviderError, sqlite3.Error) as error:
                text = " ".join(str(error).split()).replace("pass api_key or ", "")
                say(f"error: {text}", err=True)
                raise typer.Exit(2) from None

    return wrapper


def _version(show: bool) -> None:
    if show:
        from judgeleague import __version__

        typer.echo(f"judgeleague {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show the version.")
    ] = False,
) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="backslashreplace")  # cp1254 consoles and pipes


def settings(config: Path):
    """The configuration if the file is there; None for the default name that is not."""
    from judgeleague.config import load_config

    return None if str(config) == CONFIG and not config.exists() else load_config(config)


def store_path(config: Path) -> Path:
    return config.parent / ".judgeleague" / "runs.db"
