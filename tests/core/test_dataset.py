"""Tests for dataset loading and saving."""

import pytest

from judgeleague.core.dataset import load_dataset, save_dataset
from judgeleague.core.types import Attachment, Message, TestCase, ToolCall

_FORMATS = ["jsonl", "csv", "yaml", "yml"]


@pytest.mark.parametrize("suffix", _FORMATS)
def test_round_trip(tmp_path, suffix):
    attachment = Attachment(
        kind="audio", uri=(tmp_path / "ses.wav").as_posix(), mime="audio/wav", sha256="ab"
    )
    cases = [
        TestCase(
            id="1",
            input='Çığ "nasıl" oluşur?\nİkinci satır, virgüllü\r\nüçüncü\u2028dördüncü',
            attachments=[attachment],
            expected="Şöyle",
            contexts=["bağlam " * 30_000],
            metadata={"etiket": ["a", 1, None, True]},
        ),
        TestCase(id="null", input="", contexts=[]),
        TestCase(id="3", input="123", expected=" yes "),
        TestCase(id="4", input="[1, 2]", expected='["a"]', group="g", expected_tools=[]),
        TestCase(
            id="5",
            input=[
                Message(role="system", content="kısa"),
                Message(
                    role="user",
                    content=[
                        {"type": "text", "text": "bu ne?"},
                        {"type": "audio", "attachment": attachment},
                    ],
                ),
            ],
            expected=["kuş", "1", ""],
            expected_tools=[ToolCall(name="ara", arguments={"q": [1]}, result="ok")],
        ),
    ]
    path = tmp_path / f"d.{suffix}"
    save_dataset(cases, path)
    assert load_dataset(path) == cases
    assert "Şöyle" in path.read_text(encoding="utf-8")


def test_csv_cannot_keep_empty_expected(tmp_path):
    path = tmp_path / "d.csv"
    save_dataset([TestCase(id="a", input="x", expected="")], path)
    assert load_dataset(path)[0].expected is None


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("d.jsonl", '{"input": "soru"}\n\n{"input": "diğer"}\n'),
        ("d.csv", "id,input,expected\n,soru,\n,diğer,\n"),
        ("d.yaml", "- input: soru\n- input: diğer\n"),
    ],
)
def test_bom_and_derived_ids(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8-sig")
    first, second = load_dataset(path)
    assert first.input == "soru"
    assert first.id != second.id
    # Independent of row order and format.
    assert first.id.startswith("tc-")
    other = tmp_path / "other.jsonl"
    other.write_text('{"input": "diğer"}\n{"input": "soru"}\n', encoding="utf-8")
    assert [case.id for case in load_dataset(other)] == [second.id, first.id]


@pytest.mark.parametrize(
    ("name", "text", "where"),
    [
        ("d.jsonl", '{"id": "a", "input": "x"}\n{"id": "a", "input": "y"}\n', "line 2.*duplicate"),
        ("d.jsonl", '{"input": "x"}\n{bad\n', "line 2"),
        ("d.jsonl", "[1]\n", "line 1.*mapping"),
        ("d.csv", "id,input\na,x\nb,y,z\n", "line 3"),
        ("d.csv", "id,input,metadata\na,x,{oops\n", "line 2"),
        ("d.csv", "id,input,input\na,x,y\n", "line 1.*repeated"),
        ("d.csv", "id,expected\na,x\n", "(?s)line 2.*input"),
        ("d.yaml", "- input: x\n- expected: y\n", "row 2"),
        ("d.yaml", "input: x\n", "list"),
        ("d.yaml", "- [", "d.yaml"),
    ],
)
def test_errors_name_file_and_row(tmp_path, name, text, where):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match=where) as error:
        load_dataset(path)
    assert str(path) in str(error.value)


def test_unsupported_suffix(tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        load_dataset(tmp_path / "d.txt")
    with pytest.raises(ValueError, match="unsupported"):
        save_dataset([], tmp_path / "d.json")


@pytest.mark.parametrize("suffix", _FORMATS)
def test_empty_dataset_and_duplicate_save(tmp_path, suffix):
    path = tmp_path / f"d.{suffix}"
    save_dataset([], path)
    assert load_dataset(path) == []
    case = TestCase(id="a", input="x")
    with pytest.raises(ValueError, match="unique"):
        save_dataset([case, case], path)


def test_unquoted_numbers_become_text(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text('{"id": 1, "input": "6*7?", "expected": 42}\n', encoding="utf-8")
    (case,) = load_dataset(path)
    assert (case.id, case.expected) == ("1", "42")


def test_yaml_keeps_next_line_character(tmp_path):
    cases = [TestCase(id="a", input="one\x85two", expected="\x85")]
    save_dataset(cases, tmp_path / "data.yaml")
    assert load_dataset(tmp_path / "data.yaml") == cases


def _load(tmp_path, name, text, **options):
    path = tmp_path / name
    path.write_text(text, encoding=options.pop("write_as", "utf-8"))
    return load_dataset(path, **options)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("d.jsonl", '{"question": "s", "answer": "a", "ground_truth": "g", "context": ["c"]}'),
        ("d.csv", 'question,answer,ground_truth,context\ns,a,g,"[""c""]"\n'),
        ("d.yaml", "- {question: s, answer: a, ground_truth: g, context: [c]}"),
    ],
)
def test_ragas_names_keep_the_app_answer_out_of_expected(tmp_path, name, text):
    with pytest.warns(UserWarning, match="metadata: answer") as caught:
        (case,) = _load(tmp_path, name, text)
    assert len(caught) == 1
    assert (case.input, case.expected, case.contexts) == ("s", "g", ["c"])
    assert case.metadata == {"answer": "a"}


def test_answer_alone_is_expected_and_exact_names_win(tmp_path):
    (case,) = _load(tmp_path, "d.csv", "prompt,answer\ns,a\n")
    assert (case.input, case.expected, case.metadata) == ("s", "a", {})
    with pytest.warns(UserWarning, match="query"):
        (case,) = _load(tmp_path, "d.csv", "input,query\ns,q\n")
    assert (case.input, case.metadata) == ("s", {"query": "q"})


def test_column_mapping(tmp_path):
    with pytest.warns(UserWarning, match="ground_truth"):
        (case,) = _load(
            tmp_path,
            "d.csv",
            "soru,cevap,ground_truth\ns,c,g\n",
            columns={"soru": "input", "cevap": "expected"},
        )
    assert (case.input, case.expected) == ("s", "c")
    for columns, match in [
        ({"soru": "nope"}, "unknown fields"),
        ({"yok": "input"}, "does not have"),
        ({"soru": "input", "cevap": "input"}, "'soru' and 'cevap' both map to 'input'"),
    ]:
        with pytest.raises(ValueError, match=match):
            _load(tmp_path, "d.csv", "soru,cevap\ns,c\n", columns=columns)


@pytest.mark.parametrize(
    ("name", "text"),
    [("d.csv", "question,query\na,b\n"), ("d.jsonl", '{"question": "a", "query": "b"}')],
)
def test_two_aliases_for_one_field_clash(tmp_path, name, text):
    with pytest.raises(ValueError, match="'question' and 'query' both map to 'input'"):
        _load(tmp_path, name, text)


@pytest.mark.parametrize(
    ("name", "text"),
    [
        ("d.jsonl", '{"input": "x", "expcted": "y", "metadata": {"a": 1}}'),
        ("d.csv", 'input,expcted,metadata\nx,y,"{""a"": 1}"\n'),
        ("d.yaml", "- {input: x, expcted: y, metadata: {a: 1}}"),
    ],
)
def test_unknown_columns_go_to_metadata_with_a_warning(tmp_path, name, text):
    with pytest.warns(UserWarning, match="expcted"):
        (case,) = _load(tmp_path, name, text)
    assert case.metadata == {"a": 1, "expcted": "y"}
    with pytest.raises(ValueError, match="clash"):
        _load(tmp_path, name, text.replace("expcted", "a"))


@pytest.mark.parametrize("delimiter", [";", "\t", ","])
def test_turkish_spreadsheet_csv(tmp_path, delimiter):
    d = delimiter
    text = f'"input"{d}expected\n"a;b,c"{d}ışık\n{d}\n'
    (case,) = _load(tmp_path, "d.csv", text, write_as="cp1254", encoding="cp1254")
    assert (case.input, case.expected) == ("a;b,c", "ışık")
    with pytest.raises(ValueError, match='encoding="cp1254"'):
        _load(tmp_path, "d.csv", text, write_as="cp1254")


@pytest.mark.parametrize(
    ("line", "field"),
    [
        ("{input: x, expected: yes}", "expected"),
        ("{input: x, expected: [a, no]}", "expected"),
        ("{input: 2026-01-01}", "input"),
        ("{id: true, input: x}", "id"),
        ("{input: x, date: 2026-01-01}", "date"),
    ],
)
def test_yaml_booleans_and_dates_must_be_quoted(tmp_path, line, field):
    with pytest.raises(ValueError, match=f"row 1: {field}: .*quotes"):
        _load(tmp_path, "d.yaml", f"- {line}\n")


def test_numbers_in_expected_list_become_text(tmp_path):
    (case,) = _load(tmp_path, "d.yaml", "- {input: x, expected: [1, 2.5]}\n")
    assert case.expected == ["1", "2.5"]


@pytest.mark.parametrize("suffix", _FORMATS)
def test_attachment_paths_follow_the_dataset_folder(tmp_path, monkeypatch, suffix):
    row = (
        '{"input": [{"role": "user", "content": [{"type": "image", "attachment": '
        '{"kind": "image", "uri": "img/b.png", "mime": "image/png"}}]}], '
        '"attachments": [{"kind": "image", "uri": "img/a.png", "mime": "image/png"}]}'
    )
    ids = []
    for folder in ("one", "two"):
        (tmp_path / folder).mkdir()
        monkeypatch.chdir(tmp_path)
        (case,) = _load(tmp_path / folder, "d.jsonl", row)
        ids.append(case.id)
        assert case.attachments[0].uri == (tmp_path / folder / "img/a.png").as_posix()
        part = case.input[0].content[0]
        assert part.attachment.uri == (tmp_path / folder / "img/b.png").as_posix()
    assert ids[0] == ids[1]

    target = tmp_path / "two" / f"copy.{suffix}"
    save_dataset([case], target)
    written = target.read_text(encoding="utf-8")
    assert "img/a.png" in written and "img/b.png" in written
    assert tmp_path.name not in written
    assert load_dataset(target) == [case]


@pytest.mark.parametrize(
    ("cell", "expected"),
    [
        ("plain, text", ["plain, text"]),
        ("[1] Smith 2020", ["[1] Smith 2020"]),
        ("['it''s', \"b\"]".replace("''", "\\'"), ["it's", "b"]),  # pandas style
        ('["a", "b"]', ["a", "b"]),
    ],
)
def test_csv_contexts_accept_text_and_lists(tmp_path, cell, expected):
    path = tmp_path / "c.csv"
    path.write_text('question,context\nq,"{}"\n'.format(cell.replace('"', '""')), encoding="utf-8")
    assert load_dataset(path)[0].contexts == expected
