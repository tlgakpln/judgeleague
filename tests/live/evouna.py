"""How often correctness agrees with people: 150 answers of EVOUNA (Apache-2.0).

Not part of the test suite. Get EVOUNA/NQ.json from https://github.com/wangcunxiang/QA-Eval,
then run: python tests/live/evouna.py NQ.json CACHE provider:model [calls_per_minute]

The sample and the rules were fixed before the first result was seen: questions that the authors
did not mark as improper, at most one answer per question, 15 that people called right and 15
that they called wrong from each of five systems. "contains" is shown next to the judge: it says
what the judge adds to a plain text search for the expected answer.
"""

import asyncio
import json
import random
import sys
from pathlib import Path

from judgeleague import Cache, Contains, Correctness, Sample, TestCase, create_provider
from judgeleague.trust.agreement import agreement

PER_CELL = 15
SYSTEMS = ("fid", "gpt35", "chatgpt", "gpt4", "newbing")


def pick(path: Path) -> list[dict]:
    """One dict per answer: id, system, human (0 or 1), question, expected and output."""
    rows = json.loads(path.read_text(encoding="utf-8"))
    pool = [
        {
            "id": f"{number}-{system}",
            "question": row["question"],
            "expected": [a.strip() for a in row["golden_answer"].split("/") if a.strip()],
            "output": row[f"answer_{system}"].strip(),
            "system": system,
            "human": int(row[f"judge_{system}"]),
        }
        for number, row in enumerate(rows)
        for system in SYSTEMS
        if not row["improper"]
        and isinstance(row[f"judge_{system}"], bool)
        and (row[f"answer_{system}"] or "").strip()
    ]
    random.Random(0).shuffle(pool)
    counts: dict[tuple[str, int], int] = {}
    used, chosen = set(), []
    for item in pool:
        cell = (item["system"], item["human"])
        if item["question"] in used or counts.get(cell, 0) == PER_CELL or not item["expected"]:
            continue
        used.add(item["question"])
        counts[cell] = counts.get(cell, 0) + 1
        chosen.append(item)
    assert len(chosen) == PER_CELL * 2 * len(SYSTEMS), counts
    return chosen


def report(name: str, results: list[dict], key: str = "judge") -> None:
    print(name, agreement([r[key] for r in results], [r["human"] for r in results]))


async def main() -> None:
    path, cache, spec = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    rate = float(sys.argv[4]) if len(sys.argv) > 4 else None
    judge = Correctness(create_provider(spec, cache=Cache(cache), requests_per_minute=rate))

    async def score(item: dict) -> dict:
        case = TestCase(id=item["id"], input=item["question"], expected=item["expected"])
        sample = Sample(test_case_id=case.id, output=item["output"])
        result = await judge.score(case, sample)
        plain = await Contains().score(case, sample)
        return item | {"judge": result.value, "reason": result.reason, "contains": plain.value}

    results = await asyncio.gather(*map(score, pick(path)))
    await judge.aclose()
    Path(cache, "results.json").write_text(
        json.dumps(results, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    scored = [r for r in results if r["judge"] is not None]
    print(spec, "scored", len(scored), "of", len(results))
    report("judge", scored)
    report("contains", scored, "contains")
    for system in SYSTEMS:
        report(system, [r for r in scored if r["system"] == system])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    asyncio.run(main())
