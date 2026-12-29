"""The "app" under test: it gives the answers written in the dataset, some of them wrong."""


def answer(case):
    reply = {"output": case.metadata["answer"]}
    if case.contexts:  # what a retriever would have found
        reply["retrieved_contexts"] = case.contexts
    return reply
