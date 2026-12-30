"""Tests of load_results() on the files of any tool."""

import json
import math

import pytest

from judgeleague import Store, compare, load_results, trust_report


def write(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def jsonl(path, rows):
    return write(path, "".join(json.dumps(r) + "\n" for r in rows))


def test_csv_with_aliases_labels_and_repeats(tmp_path):
    path = write(
        tmp_path / "r.csv",
        "id,question,answer,reference,contexts,faithfulness,human,topic\n"
        "a,q1,x,x,\"['c one', 'c two']\",1,pass,math\n"
        "a,q1,y,x,plain,0.5,fail,math\n"
        "b,q2,,z,,nan,,sport\n",
    )
    run, labels = load_results(path, labels={"faithfulness": "human"})

    assert [s.id for s in run.samples] == ["a:0", "a:1", "b:0"]
    assert run.cases[0].input == "q1" and run.cases[0].expected == "x"
    assert run.samples[0].output == "x"
    assert run.samples[0].retrieved_contexts == ["c one", "c two"]
    assert run.samples[1].retrieved_contexts == ["plain"]
    assert [(s.value, s.status) for s in run.scores][2] == (None, "invalid")
    assert {s.judge_id for s in run.scores} == {"unknown"}
    assert labels == {"faithfulness": {"a:0": 1, "a:1": 0}}
    assert run.cases[1].metadata == {"topic": "sport"}
    assert run.lock["import"]["scores"] == ["faithfulness"]
    assert run.lock["import"]["columns"]["output"] == "answer"
    report = trust_report(run, labels, by="topic")
    assert [r.segment for r in report] == ["topic=math", "topic=sport"]


def test_text_is_an_invalid_score_not_zero(tmp_path):
    path = jsonl(tmp_path / "r.jsonl", [{"input": "a", "s": 0.5}, {"input": "b", "s": "oops"}])

    run, _ = load_results(path, scores=["s"], judge=False)

    assert [s.value for s in run.scores] == [0.5, None]
    assert run.scores[0].judge_id is None


@pytest.mark.parametrize(
    "header, row",
    [("input,score", "q,abc"), ("input,human_score", "q,1"), ("input,output", "q,a")],
)
def test_unclear_scores_are_never_guessed(tmp_path, header, row):
    path = write(tmp_path / "r.csv", f"{header}\n{row}\nq2,0\n")

    with pytest.raises(ValueError, match="score|number"):
        load_results(path)


def test_out_of_range_and_bookkeeping_columns_are_left_out(tmp_path):
    path = jsonl(
        tmp_path / "r.jsonl",
        [{"input": "a", "temperature": 0, "stars": 4, "ok": 1}],
    )
    run, _ = load_results(path)

    assert run.lock["import"]["scores"] == ["ok"]
    notes = " ".join(run.lock["import"]["notes"])
    assert "temperature" in notes and "stars" in notes and "unchecked judge" in notes


def test_scale(tmp_path):
    path = jsonl(tmp_path / "r.jsonl", [{"input": "a", "s": 1}, {"input": "b", "s": 4}])

    run, _ = load_results(path, scores=["s"], scale=(1, 5))

    assert [s.value for s in run.scores] == [0, 0.75]
    with pytest.raises(ValueError, match="outside 0-1"):
        load_results(path, scores=["s"])
    with pytest.raises(ValueError, match="name the score columns"):
        load_results(path, scale=(1, 5))


@pytest.mark.parametrize("word, value", [("true", 1), ("No", 0), ("4", 4), ("", None)])
def test_label_words(tmp_path, word, value):
    path = write(tmp_path / "r.csv", f"input,s,h\na,1,{word}\nb,0,pass\n")

    _, labels = load_results(path, labels={"s": "h"})

    assert labels["s"].get(_first_id(path), None) == value


def _first_id(path):
    return load_results(path, scores=["s"])[0].samples[0].id


def test_a_bad_label_and_a_clashing_id_are_errors(tmp_path):
    bad = write(tmp_path / "a.csv", "input,s,h\na,1,maybe\n")
    with pytest.raises(ValueError, match="line 2.*maybe"):
        load_results(bad, labels={"s": "h"})
    clash = write(tmp_path / "b.csv", "id,input,s\n1,a,1\n1,b,1\n")
    with pytest.raises(ValueError, match="line 3.*another input"):
        load_results(clash)


def test_two_output_columns_need_a_choice(tmp_path):
    path = write(tmp_path / "r.csv", "input,response,completion,s\nq,a,b,1\n")

    with pytest.raises(ValueError, match="both|could"):
        load_results(path)
    run, _ = load_results(path, columns={"completion": "output"})
    assert run.samples[0].output == "b"


def test_ids_come_from_content_so_files_pair(tmp_path):
    old = jsonl(tmp_path / "old.jsonl", [{"input": f"q{i}", "s": 1} for i in range(8)])
    new = jsonl(tmp_path / "new.jsonl", [{"input": f"q{i}", "s": 0} for i in reversed(range(8))])

    result = compare(load_results(old)[0], load_results(new)[0])

    assert result.metrics[0].n == 8 and result.metrics[0].verdict == "worse"


def test_no_id_and_no_input_numbers_the_rows(tmp_path):
    run, _ = load_results(write(tmp_path / "r.csv", "s,t\n1,x\n1,x\n"))

    assert [c.id for c in run.cases] == ["row-1", "row-2"]
    assert run.lock["import"]["ids"] == "row"


def _imported(path, header, rows):
    text = "".join(",".join(map(str, row)) + "\n" for row in [header, *rows])
    return load_results(write(path, text), scores=["s"])[0]


def test_a_case_id_column_pairs_rows_in_any_order(tmp_path):
    rows = [(f"c{i}", i % 2) for i in range(8)]
    old = _imported(tmp_path / "old.csv", ["case_id", "s"], rows)
    new = _imported(tmp_path / "new.csv", ["case_id", "s"], rows[::-1])

    result = compare(old, new)

    (metric,) = result.metrics
    assert (metric.n, metric.regressed, metric.improved) == (8, [], [])
    assert not any("row position" in w for w in result.warnings)


@pytest.mark.parametrize(
    "header, rows, ids, ignored",
    [
        (["id", "case_id", "s"], [("a", "x", 1), ("b", "x", 0)], ["a", "b"], False),
        (["input", "case_id", "s"], [("q1", "x", 1), ("q2", "x", 0)], None, True),
        (["input", "case_id", "s"], [("q1", "x", 1), ("q2", "", 0)], None, True),
    ],
)
def test_case_id_is_left_alone_beside_an_id_or_input(tmp_path, header, rows, ids, ignored):
    run = _imported(tmp_path / "r.csv", header, rows)

    assert run.lock["import"]["ids"] == ("column" if ids else "content")
    assert len(run.cases) == 2
    assert ids is None or [c.id for c in run.cases] == ids
    values = [row[header.index("case_id")] or None for row in rows]
    assert [c.metadata.get("case_id") for c in run.cases] == values
    assert any("case_id was not used" in n for n in run.lock["import"]["notes"]) == ignored


def test_an_empty_case_id_names_the_column(tmp_path):
    with pytest.raises(ValueError, match="empty id in column 'case_id'"):
        _imported(tmp_path / "r.csv", ["case_id", "s"], [("a", 1), ("", 0)])


def test_a_case_id_that_numbers_the_rows_does_not_split_repeats(tmp_path):
    rows = [(f"q{i % 5}", i, 1) for i in range(40)]

    run = _imported(tmp_path / "r.csv", ["input", "case_id", "s"], rows)

    assert len(run.cases) == 5
    assert sorted(s.run_idx for s in run.samples) == sorted(list(range(8)) * 5)


def test_the_run_can_be_stored_and_read_back(tmp_path):
    path = jsonl(
        tmp_path / "r.jsonl",
        [{"input": "a", "output": "b", "steps": [{"name": "f"}], "latency_ms": 5, "s": 1}],
    )
    run, _ = load_results(path)
    store = Store(tmp_path / "runs.db")
    store.save_run(run)

    back = store.get_run(run.id)

    assert back.samples[0].tool_calls[0].name == "f" and back.samples[0].latency_ms == 5
    assert math.isclose(back.scores[0].value, 1)


@pytest.mark.parametrize(
    "name, text, message",
    [
        ("r.txt", "x", "unsupported results format"),
        ("r.jsonl", "[1]\n", "expected an object"),
        ("r.jsonl", "[" * 100_000 + "\n", "nested too deeply|line 1"),
        ("r.csv", "input,s\n", "no rows"),
        ("r.json", '{"a": 1}', "list of rows"),
    ],
)
def test_broken_files(tmp_path, name, text, message):
    with pytest.raises(ValueError, match=message):
        load_results(write(tmp_path / name, text))


def test_size_limit_and_encoding(tmp_path, monkeypatch):
    path = tmp_path / "r.csv"
    path.write_bytes("input,s\nş,1\n".encode("cp1254"))
    with pytest.raises(ValueError, match="cp1254"):
        load_results(path)
    assert load_results(path, encoding="cp1254")[0].cases[0].input == "ş"
    monkeypatch.setattr("judgeleague.importers.files.MAX_BYTES", 5)
    with pytest.raises(ValueError, match="larger than"):
        load_results(path)


def test_turkish_labels_and_decimal_commas(tmp_path):
    path = tmp_path / "r.csv"
    rows = [("0,85", "EVET"), ("0,2", "HAYIR"), ("1", "Doğru"), ("0", "yanlış"), ("1,0", "geçti")]
    lines = [f"s{i};c;{score};{word}" for i, (score, word) in enumerate(rows)]
    path.write_text("\n".join(["question;answer;puan;insan", *lines]), encoding="utf-8")
    run, labels = load_results(path, scores=["puan"], labels={"puan": "insan"})
    assert [s.value for s in run.scores] == [0.85, 0.2, 1, 0, 1]
    assert list(labels["puan"].values()) == [1, 0, 1, 0, 1]
