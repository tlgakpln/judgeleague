"""How often faithfulness agrees with people: 150 answers of RAGTruth (MIT licence).

Not part of the test suite. Get dataset/response.jsonl and dataset/source_info.jsonl from
https://github.com/ParticleMedia/RAGTruth into a folder, then run:
python tests/live/ragtruth.py FOLDER CACHE provider:model [calls_per_minute]

The sample and the rules were fixed before the first result was seen: test split, answers of good
quality, at most one per source, 25 with and 25 without a marked span for each of three tasks. A
person's label is "faithful" if no span is marked; the judge's if every statement is supported.
"""

import asyncio
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

from judgeleague import Cache, Faithfulness, Sample, TestCase, create_provider
from judgeleague.trust.agreement import agreement

PER_CELL = 25
TASKS = {
    "QA": None,
    "Summary": "Summarize the text.",
    "Data2txt": "Write an overview of this business from the data.",
}


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def pick(folder: Path) -> list[tuple[str, bool, dict, dict]]:
    """(task, faithful to a person, response, source), reproducible."""
    sources = {s["source_id"]: s for s in rows(folder / "source_info.jsonl")}
    pool = [
        r
        for r in rows(folder / "response.jsonl")
        if r["split"] == "test" and r["quality"] == "good"
    ]
    random.Random(0).shuffle(pool)
    counts: dict[tuple[str, bool], int] = {}
    used, chosen = set(), []
    for response in pool:
        source = sources[response["source_id"]]
        cell = (source["task_type"], not response["labels"])
        if source["source_id"] in used or counts.get(cell, 0) == PER_CELL:
            continue
        used.add(source["source_id"])
        counts[cell] = counts.get(cell, 0) + 1
        chosen.append((*cell, response, source))
    assert len(chosen) == PER_CELL * 2 * len(TASKS), counts
    return chosen


def to_case(task: str, response: dict, source: dict) -> tuple[TestCase, Sample]:
    info = source["source_info"]
    question = TASKS[task] or info["question"]
    if task == "QA":
        parts = re.split(r"(?m)^passage \d+:", info["passages"])
        contexts = [part.strip() for part in parts if part.strip()]
    else:
        contexts = [info if isinstance(info, str) else json.dumps(info, ensure_ascii=False)]
    case = TestCase(id=response["id"], input=question)
    return case, Sample(
        test_case_id=case.id, output=response["response"], retrieved_contexts=contexts
    )


def report(name: str, results: list[dict], cut: float = 1.0) -> None:
    human = [int(r["human"]) for r in results]
    judge = [int(r["value"] >= cut) for r in results]
    print(name, agreement(judge, human))


async def main() -> None:
    folder, cache, spec = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    rate = float(sys.argv[4]) if len(sys.argv) > 4 else None
    metric = Faithfulness(create_provider(spec, cache=Cache(cache), requests_per_minute=rate))

    async def score(task, faithful, response, source):
        try:
            result = await metric.score(*to_case(task, response, source))
            value, reason = result.value, result.reason
        except Exception as error:
            value, reason = None, f"{type(error).__name__}: {error}"
        labels = [(x["label_type"], x["implicit_true"], x["text"]) for x in response["labels"]]
        item = {"id": response["id"], "task": task, "human": faithful, "value": value}
        return item | {"reason": reason, "labels": labels}

    results = await asyncio.gather(*(score(*row) for row in pick(folder)))
    Path(cache, "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")
    scored = [r for r in results if r["value"] is not None]
    print(spec, "scored", len(scored), "of", len(results))
    report("all", scored)
    report("all, pass at 0.5", scored, 0.5)
    for task in TASKS:
        report(task, [r for r in scored if r["task"] == task])
    good = np.array([r["value"] for r in scored if r["human"]])
    bad = np.array([r["value"] for r in scored if not r["human"]])
    wins = (good[:, None] > bad).mean() + (good[:, None] == bad).mean() / 2
    print(f"AUC {wins:.3f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
