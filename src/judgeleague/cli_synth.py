"""judgeleague synth and questions: test data that a model writes once, for a person to read."""

# Heavy modules are imported inside the commands, so that --help starts quickly.
from pathlib import Path
from typing import Annotated

import typer

from judgeleague.cli_base import CONFIG, app, guarded, say, settings

_WARNING = (
    "Synthetic questions are easier and more uniform than real user questions: read them before "
    "use. Do not judge answers to them with the model that wrote them without human labels."
)
_REVIEW = "A model drafted these questions: read and correct them in {out} before you use it."
_ProviderOption = Annotated[
    str, typer.Option(help="Writer model: kind:model, or a name under providers in --config.")
]
_ConfigOption = Annotated[
    Path, typer.Option("--config", help="File whose providers --provider may name.")
]
_CostOption = Annotated[float | None, typer.Option(help="Stop at this cost in USD.")]


def _check_out(out: Path) -> None:
    """Refuse a file that exists or cannot be written, before it costs a single call."""
    from judgeleague.core.dataset import _locate

    if out.exists():
        raise ValueError(f"{out} exists already; choose another --out")
    _locate(out)  # an unknown suffix
    if not out.parent.is_dir():
        raise ValueError(f"{out.parent}: no such folder")


def _writer(provider: str, config: Path):
    from judgeleague.providers.factory import create_provider

    configured = settings(config)
    if configured:
        return configured._provider(provider, "--provider", cached=True)
    return create_provider(provider)


@app.command()
@guarded
def synth(
    documents: Annotated[list[Path], typer.Argument(help=".txt or .md files.")],
    provider: _ProviderOption,
    n: Annotated[int, typer.Option("--n", min=1, help="Test cases wanted.")] = 20,
    lang: Annotated[str, typer.Option(help="Language of the questions; en is built in.")] = "en",
    out: Annotated[
        Path, typer.Option(help="New .jsonl, .csv or .yaml file; never overwritten.")
    ] = Path("testset.jsonl"),
    seed: Annotated[int, typer.Option(help="Another seed draws other passages.")] = 0,
    chunk_size: Annotated[int, typer.Option(min=100, help="Characters per passage.")] = 1500,
    no_verify: Annotated[
        bool, typer.Option("--no-verify", help="Do not have each question answered again.")
    ] = False,
    max_cost: _CostOption = None,
    config: _ConfigOption = Path(CONFIG),
) -> None:
    """Write test questions from DOCUMENTS, which are sent to the provider."""
    from judgeleague.core.dataset import save_dataset
    from judgeleague.execution import run_sync
    from judgeleague.synth.documents import draw
    from judgeleague.synth.testset import generate, load_synth_prompt, summary

    _check_out(out)
    load_synth_prompt(lang)
    drawn = draw(documents, n, seed=seed, chunk_size=chunk_size)
    model = _writer(provider, config)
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
    _check_out(out)
    save_dataset(cases, out)
    say(f"wrote {len(cases)} test case(s) to {out}")
    say(_WARNING)
    if stopped is not None:
        raise typer.Exit(3)


@app.command()
@guarded
def questions(
    dataset: Annotated[Path, typer.Argument(help="Test cases: .jsonl, .csv or .yaml.")],
    provider: _ProviderOption,
    out: Annotated[Path, typer.Option(help="New .jsonl file; never overwritten.")],
    max_questions: Annotated[int, typer.Option(min=1, max=30, help="Most per test case.")] = 6,
    lang: Annotated[str, typer.Option(help="Language of the questions; en is built in.")] = "en",
    max_cost: _CostOption = None,
    config: _ConfigOption = Path(CONFIG),
) -> None:
    """Draft the yes/no questions of the requirements metric; inputs go to the provider."""
    from judgeleague.core.dataset import load_dataset, save_dataset
    from judgeleague.execution import run_sync
    from judgeleague.synth.questions import draft, has_questions, summary, unseen_note
    from judgeleague.synth.testset import load_synth_prompt

    if out.suffix.lower() != ".jsonl":
        raise ValueError(f"{out}: --out must be a .jsonl file")
    _check_out(out)
    load_synth_prompt(lang, "questions")
    cases = load_dataset(dataset)
    model = _writer(provider, config)
    todo = [case for case in cases if not has_questions(case)]
    say(
        f"{len(cases)} test case(s): {len(todo)} call(s) to draft questions, plus one repair for "
        "an unusable reply."
    )
    if unseen := [case.id for case in todo if case.attachments]:
        say(f"warning: {unseen_note(unseen)}", err=True)

    async def run():
        try:
            return await draft(
                cases,
                model,
                lang=lang,
                max_questions=max_questions,
                max_cost_usd=max_cost,
            )
        finally:
            await model.aclose()

    result = run_sync(run)
    _check_out(out)
    save_dataset(result.cases, out)
    say(f"wrote {len(result.cases)} test case(s) to {out}")
    if result.failed or result.unasked:
        say(f"warning: {summary(result)}", err=True)
    else:
        say(summary(result))
    cost = result.cost_usd
    say("cost: unknown (no price for this model)" if cost is None else f"cost: ${cost:.4f}")
    say(_REVIEW.format(out=out))
    if result.unasked or not result.drafted + result.kept:
        raise typer.Exit(3)
