"""judgeleague synth: a synthetic test set from documents."""

# Heavy modules are imported inside the command, so that --help starts quickly.
from pathlib import Path
from typing import Annotated

import typer

from judgeleague.cli_base import CONFIG, app, guarded, say, settings

_WARNING = (
    "Synthetic questions are easier and more uniform than real user questions: read them before "
    "use. Do not judge answers to them with the model that wrote them without human labels."
)


@app.command()
@guarded
def synth(
    documents: Annotated[list[Path], typer.Argument(help=".txt or .md files.")],
    provider: Annotated[
        str,
        typer.Option(help="Writer model: kind:model, or a name under providers in --config."),
    ],
    n: Annotated[int, typer.Option("--n", min=1, help="Test cases wanted.")] = 20,
    lang: Annotated[str, typer.Option(help="Language of the questions: en or tr.")] = "en",
    out: Annotated[
        Path, typer.Option(help="New .jsonl, .csv or .yaml file; never overwritten.")
    ] = Path("testset.jsonl"),
    seed: Annotated[int, typer.Option(help="Another seed draws other passages.")] = 0,
    chunk_size: Annotated[int, typer.Option(min=100, help="Characters per passage.")] = 1500,
    no_verify: Annotated[
        bool, typer.Option("--no-verify", help="Do not have each question answered again.")
    ] = False,
    max_cost: Annotated[float | None, typer.Option(help="Stop at this cost in USD.")] = None,
    config: Annotated[
        Path, typer.Option("--config", help="File whose providers --provider may name.")
    ] = Path(CONFIG),
) -> None:
    """Write test questions from DOCUMENTS, which are sent to the provider."""
    from judgeleague.core.dataset import _locate, save_dataset
    from judgeleague.execution import run_sync
    from judgeleague.providers.factory import create_provider
    from judgeleague.synth.documents import draw
    from judgeleague.synth.testset import generate, load_synth_prompt, summary

    def check_out() -> None:
        if out.exists():
            raise ValueError(f"{out} exists already; choose another --out")

    check_out()
    _locate(out)  # an unknown suffix or a missing folder must not cost a single call
    if not out.parent.is_dir():
        raise ValueError(f"{out.parent}: no such folder")
    load_synth_prompt(lang)
    drawn = draw(documents, n, seed=seed, chunk_size=chunk_size)
    configured = settings(config)
    model = (
        configured._provider(provider, "--provider", cached=True)
        if configured
        else create_provider(provider)
    )
    again = "" if no_verify else f" and up to {2 * len(drawn)} to verify them"
    say(
        f"{len(documents)} document(s), {len(drawn)} passage(s): {len(drawn)} call(s) to write "
        f"questions{again}, plus one repair for an unusable reply."
    )

    async def run():
        try:
            return await generate(
                drawn, model, lang=lang, verify=not no_verify, max_cost_usd=max_cost
            )
        finally:
            await model.aclose()

    cases, dropped, stopped = run_sync(run)
    if text := summary(len(cases), n, dropped, stopped):
        say(f"warning: {text}", err=True)
    if not cases:
        say(f"nothing to write to {out}", err=True)
        raise typer.Exit(3)
    check_out()
    save_dataset(cases, out)
    say(f"wrote {len(cases)} test case(s) to {out}")
    say(_WARNING)
    if stopped is not None:
        raise typer.Exit(3)
