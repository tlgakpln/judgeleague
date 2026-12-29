"""judgeleague serve: the list, one run, a comparison, and what it refuses."""

import threading
from pathlib import Path

import httpx
import pytest

from judgeleague import Contains, TestCase, evaluate
from judgeleague.cli_serve import make_server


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
    assert "<svg" in index and 'class="bar"' in index and "<h2>contains</h2>" in index
    first, second = dict.fromkeys(part.split('"')[0] for part in index.split("/run?id=")[1:])
    assert "JudgeLeague report" in httpx.get(f"{server}/run?id={first}").text
    both = httpx.get(f"{server}/compare?id={first}&baseline={second}").text
    assert "Before and after" in both


@pytest.mark.parametrize("path", ["/run?id=missing", "/run?id=../x.json", "/compare", "/other"])
def test_unknown_addresses(server, path):
    assert httpx.get(server + path).status_code == 404


def test_other_host_names_are_refused(server):
    assert httpx.get(server, headers={"Host": "evil.example"}).status_code == 403
