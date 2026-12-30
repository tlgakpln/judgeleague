"""judgeleague serve: the list, one run, a comparison, and what it refuses."""

import re
import threading
from pathlib import Path

import httpx
import pytest

from judgeleague import Attachment, Contains, TestCase, evaluate
from judgeleague.cli_serve import _page, make_server


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cases = [TestCase(id="1", input="<b>q</b>", expected="yes")]
    for answer in ("yes", "no"):
        evaluate(
            cases,
            lambda case, answer=answer: answer,
            [Contains()],
            name=f"<{answer}>",
            store=tmp_path / ".judgeleague" / "runs.db",
            lock=None,
        )
    running = make_server(Path("judgeleague.yaml"), 0)
    threading.Thread(target=running.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{running.server_address[1]}"
    running.shutdown()
    running.server_close()


def test_pages(server):
    index = httpx.get(server).text
    assert "&lt;yes&gt;" in index and "<yes>" not in index
    assert "<svg" in index and "<h2>contains</h2>" in index
    assert "<b>0 of 1</b> cases pass" in index
    first, second = dict.fromkeys(part.split('"')[0] for part in index.split("/run?id=")[1:])
    assert "JudgeLeague report" in httpx.get(f"{server}/run?id={first}").text
    both = httpx.get(f"{server}/compare?id={first}&baseline={second}").text
    assert "Before and after" in both


@pytest.mark.parametrize("path", ["/run?id=missing", "/run?id=../x.json", "/compare", "/other"])
def test_unknown_addresses(server, path):
    assert httpx.get(server + path).status_code == 404


def test_start_page_gives_the_verdict_on_the_newest_run(server):
    assert "NOT PROVEN" in httpx.get(server).text


def test_only_files_of_a_run_are_served(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "p.png").write_bytes(b"picture")
    (tmp_path / "secret.txt").write_text("secret")
    files = [Attachment.from_path("p.png"), Attachment.from_path("secret.txt")]
    case = TestCase(id="1", input="q", expected="yes", attachments=files)
    run = evaluate([case], lambda case: "yes", [Contains()], lock=None)
    config = Path("judgeleague.yaml")
    page = _page("/run", {"id": [run.id]}, config)[0].decode()
    addresses = re.findall(r"/media\?id=[\w-]+(?:&|\\u0026)file=(\w+)", page)
    assert len(addresses) == 1
    query = {"id": [run.id], "file": addresses}
    assert _page("/media", query, config) == (b"picture", "image/png")
    assert _page("/media", {"id": [run.id], "file": ["secret.txt"]}, config) is None

    (tmp_path / "p.png").write_bytes(b"another picture")  # not what was judged
    assert "/media?" not in _page("/run", {"id": [run.id]}, config)[0].decode()


def test_other_host_names_are_refused(server):
    assert httpx.get(server, headers={"Host": "evil.example"}).status_code == 403
