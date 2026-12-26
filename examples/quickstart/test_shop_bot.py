"""The quickstart as a pytest test: it fails only on a regression that is proven."""

from pathlib import Path

from shop_bot import answer

from judgeleague import Contains

HERE = Path(__file__).parent


def test_shop_bot(assert_eval):
    assert_eval(
        HERE / "dataset.jsonl",
        answer,
        [Contains(name="fact")],
        baseline=HERE / "judgeleague.baseline.json",
    )
