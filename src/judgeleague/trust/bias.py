"""Bias hints from stored data only: longer answers scored higher, judge of the app's vendor."""

import math
import re
from collections.abc import Iterable, Sequence

import numpy as np

from judgeleague.trust.dist import t_pvalue

# A hint needs enough cases, a correlation worth mentioning and strong evidence, because
# longer answers can truly be better and several metrics are looked at.
MIN_CASES = 30
MIN_CORRELATION = 0.3
ALPHA = 0.01
_KINDS = re.compile(r"^(anthropic|openai|gemini|ollama|openrouter|vllm):")
_FAMILIES = (
    ("Anthropic", r"claude"),
    ("OpenAI", r"gpt|(^|/)o[1345](-|$)"),
    ("Google", r"gemini|gemma"),
    ("Meta", r"llama"),
    ("Mistral", r"mistral|mixtral|magistral|ministral|codestral"),
    ("Alibaba", r"qwen"),
    ("DeepSeek", r"deepseek"),
    ("xAI", r"grok"),
)


def vendor_family(model: str) -> str | None:
    """Vendor family of a model name or "kind:model" id; None if it cannot be told."""
    name = _KINDS.sub("", model.strip().lower())
    return next((family for family, pattern in _FAMILIES if re.search(pattern, name)), None)


def _ranks(values: np.ndarray) -> np.ndarray:
    """Ranks, ties sharing their average."""
    _, where, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[where]


def length_correlation(
    lengths: Sequence[float], scores: Sequence[float], labels: Sequence[float] | None = None
) -> tuple[float, float] | None:
    """(rank correlation of length and score, p-value), the label held fixed if given.

    None when it cannot be computed: too few cases, or one of the two never varies.
    """
    n = len(lengths)
    columns = [np.ones(n)]
    if labels is not None and len(set(labels)) > 1:
        columns.append(_ranks(np.asarray(labels, dtype=float)))
    df = n - 1 - len(columns)
    if df < 1:
        return None
    base = np.stack(columns, 1)
    rest = []
    for values in (lengths, scores):
        ranks = _ranks(np.asarray(values, dtype=float))
        left = ranks - base @ np.linalg.lstsq(base, ranks, rcond=None)[0]
        if float(left @ left) < 1e-9:
            return None
        rest.append(left)
    x, y = rest
    r = float(np.clip(x @ y / math.sqrt((x @ x) * (y @ y)), -1, 1))
    t = math.inf if abs(r) > 1 - 1e-12 else abs(r) * math.sqrt(df / (1 - r * r))
    return r, 0.0 if math.isinf(t) else t_pvalue(t, df)


def length_hint(
    lengths: Sequence[float], scores: Sequence[float], labels: Sequence[float] | None = None
) -> tuple[bool, str | None]:
    """(checked, warning or None): do longer outputs get higher (or lower) judge scores?"""
    if len(lengths) < MIN_CASES:
        return False, None
    found = length_correlation(lengths, scores, labels)
    if found is None:
        return False, None
    r, p = found
    if abs(r) < MIN_CORRELATION or p >= ALPHA:
        return True, None
    held = (
        "with the human label held fixed, so length itself may sway the judge"
        if labels is not None
        else "longer answers may truly be better or worse; human labels can tell"
    )
    return True, (
        f"length hint: longer outputs get {'higher' if r > 0 else 'lower'} scores (rank "
        f"correlation {r:+.2f} on {len(lengths)} cases); {held}"
    )


def family_hint(judges: Iterable[str], models: Iterable[str]) -> tuple[bool, str | None]:
    """(checked, warning or None): is the judge of the same vendor family as the app's model?"""
    judged = {f: j for j in sorted(judges) if (f := vendor_family(j))}
    used = {f: m for m in sorted(models) if (f := vendor_family(m))}
    if not judged or not used:
        return False, None
    if not (shared := sorted(judged.keys() & used.keys())):
        return True, None
    family = shared[0]
    return True, (
        f"same family hint: judge {judged[family]} and app model {used[family]} are both "
        f"{family}; a judge may favour answers of its own family"
    )
