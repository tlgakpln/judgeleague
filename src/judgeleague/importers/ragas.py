"""Recognise the result files of Ragas; Ragas is not imported.

Ragas writes plain tables: result.to_pandas() saved as CSV or JSON lines, and the CSV and
JSONL backends of experiment(). The sample fields (user_input, response, reference,
retrieved_contexts, reference_contexts) are read through the common aliases of files.py and
every metric is a column of its own, so only the format needs recognising.
"""


def matches(names: list[str]) -> bool:
    """True for the columns of a Ragas single-turn sample."""
    return "user_input" in names and bool({"response", "retrieved_contexts"} & set(names))
