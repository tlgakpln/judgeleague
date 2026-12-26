"""Write results.csv: SYNTHETIC results of an imaginary sum bot, with an over-generous judge.

No model and no person was involved. The "human" column is computed by this script, and the
judge is a rule that waves through most wrong answers.
"""

import csv
import random
from pathlib import Path

CASES = 100
WRONG = 30  # answers that are off
CAUGHT = 6  # of those, the ones the generous judge notices
FIELDS = ["id", "input", "output", "expected", "correctness", "human"]


def rows() -> list[dict]:
    """The same rows on every call."""
    rng = random.Random(7)
    wrong = rng.sample(range(CASES), WRONG)
    caught = set(rng.sample(wrong, CAUGHT))
    result = []
    for i in range(CASES):
        a, b = rng.randint(10, 99), rng.randint(10, 99)
        answer = a + b + (rng.choice([-10, -1, 1, 10]) if i in wrong else 0)
        result.append(
            {
                "id": f"sum-{i:03d}",
                "input": f"What is {a} + {b}?",
                "output": str(answer),
                "expected": str(a + b),
                "correctness": 0 if i in caught else 1,
                "human": "fail" if i in wrong else "pass",
            }
        )
    return result


def main() -> None:
    path = Path(__file__).with_name("results.csv")
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows())


if __name__ == "__main__":
    main()
