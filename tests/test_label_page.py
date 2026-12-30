"""The page that shows the files of the rows to label."""

import os

import pytest

from judgeleague.core.types import Attachment, Run, Sample, Score, Step, TestCase
from judgeleague.label_page import file_problem, label_page_html
from judgeleague.trust.labels import draw_for_labeling


def _file(folder, name):
    (folder / name).write_bytes(name.encode())
    return Attachment.from_path(folder / name)


def _page(run, n=10):
    return label_page_html(draw_for_labeling(run, n, check=file_problem), "labels.csv")


def test_pictures_and_players_in_the_order_of_the_rows(tmp_path):
    cases = [TestCase(id=f"q{i}", input=f"question {i}", expected="a cat") for i in range(3)]
    samples = [
        Sample(
            test_case_id=c.id,
            output=f"answer {c.id}",
            attachments=[_file(tmp_path, f"{c.id}.png"), _file(tmp_path, f"{c.id}.wav")],
            steps=[Step(kind="action", attachments=[_file(tmp_path, f"{c.id}.pdf")])],
        )
        for c in cases
    ]
    run = Run(id="r", config_hash="c", cases=cases, samples=samples)
    drawn = draw_for_labeling(run, 3, check=file_problem)

    page = label_page_html(drawn, "labels.csv")

    ids = [row["id"] for row, _ in drawn]
    spots = [page.index(f"<h2>Row {n}: {i}</h2>") for n, i in enumerate(ids, 2)]
    assert spots == sorted(spots)
    for case_id in ids:
        assert f'<img src="{(tmp_path / f"{case_id}.png").as_uri()}"' in page
        assert (
            f'<audio controls preload="metadata" src="{(tmp_path / f"{case_id}.wav").as_uri()}"'
            in page
        )
        assert f'<a href="{(tmp_path / f"{case_id}.pdf").as_uri()}"' in page
    assert "type each label in the label column of labels.csv" in page
    assert "a cat" in page and "<script" not in page
    assert "default-src 'none'; style-src 'sha256-" in page
    assert "img-src file:; media-src file:;" in page


def test_text_is_escaped_and_judge_scores_are_left_out(tmp_path):
    case = TestCase(id="<i>", input="<script>in</script>", expected='"><b>')
    sample = Sample(
        test_case_id="<i>",
        output="<script>alert(1)</script>",
        attachments=[_file(tmp_path, "a&b.png")],
    )
    score = Score(sample_id=sample.id, metric="secret-metric", value=0.25, reason="secret-reason")
    run = Run(id="r", config_hash="c", cases=[case], samples=[sample], scores=[score])

    page = _page(run)

    assert "<script" not in page and "<i>" not in page and "<b>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page and "a&amp;b.png" in page
    assert "secret" not in page and "0.25" not in page


def test_remote_missing_and_changed_files_are_text_only(tmp_path):
    gone, edited = _file(tmp_path, "gone.png"), _file(tmp_path, "edited.png")
    (tmp_path / "gone.png").unlink()
    (tmp_path / "edited.png").write_bytes(b"other")
    remote = Attachment(kind="image", uri="https://example.com/a.png", mime="image/png")
    case = TestCase(id="q", input="x")
    sample = Sample(test_case_id="q", attachments=[gone, edited, remote])
    run = Run(id="r", config_hash="c", cases=[case], samples=[sample])

    page = _page(run)

    assert "<img" not in page and "href=" not in page.split("<main>")[1]
    assert "(missing)</span> " in page
    assert "(changed since the run)</span> " in page
    assert "https://example.com/a.png <span" in page and "remote, not loaded" in page


@pytest.mark.skipif(os.name != "nt", reason="UNC paths are a Windows notion")
def test_a_network_share_is_linked_not_loaded():
    share = Attachment(kind="image", uri=r"\\server\share\a.png", mime="image/png")
    address = os.path.abspath(share.uri)
    row = {"id": "q", "input": "", "output": "", "expected": ""}

    page = label_page_html([(row, [("output", address, share, None)])], "labels.csv")

    assert "<img" not in page and 'href="file://server/share/a.png"' in page


def test_a_file_without_a_digest_only_has_to_exist(tmp_path):
    path = tmp_path / "a.png"
    plain = Attachment(kind="image", uri=str(path), mime="image/png")
    assert file_problem(plain) == "missing"
    path.write_bytes(b"x")
    assert file_problem(plain) is None
    assert file_problem(plain.model_copy(update={"sha256": "0" * 64})) == "changed since the run"


def test_a_file_without_a_digest_says_so_and_a_share_is_not_contacted(tmp_path, monkeypatch):
    (tmp_path / "a.png").write_bytes(b"a")
    old = Attachment(kind="image", uri=str(tmp_path / "a.png"), mime="image/png")
    sample = Sample(test_case_id="q", output="x", attachments=[old])
    case = TestCase(id="q", input="q")
    page = _page(Run(id="r", config_hash="c", cases=[case], samples=[sample]))
    assert "content not recorded: it may have changed" in page
    assert "do not change or replace them" in page

    def refuse(attachment):
        raise AssertionError("contacted")

    monkeypatch.setattr("judgeleague.providers.files.digest_attachment", refuse)
    assert file_problem(Attachment(kind="image", uri="//host/a.png", mime="image/png")) is None
