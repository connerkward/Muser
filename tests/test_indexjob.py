"""`muser index` and the MCP tool wait for the index run that the service does in the background: the real service, over HTTP."""
import json
import socket
import threading
import time
import urllib.request

import numpy as np
import pytest
import uvicorn
from PIL import Image
from typer.testing import CliRunner

from muser import aidet, c2pa, cli, color, indexjob, mcp, service


class Embedder:
    """Slow enough that the run is still going when the first answer comes."""

    def embed_images(self, paths, batch_size=16):
        time.sleep(0.3)
        return np.eye(8, dtype="float32")[[i % 8 for i in range(len(paths))]]


@pytest.fixture
def live(monkeypatch, tmp_path):
    from muser.index import MuserIndex
    embedder = Embedder()

    def warm(self):
        self.embedder, self.task = embedder, None
        self._ready.set()
        return embedder
    monkeypatch.setattr(service.State, "warm", warm)
    monkeypatch.setattr(c2pa, "available", lambda: False)
    monkeypatch.setattr(aidet, "available", lambda: False)
    monkeypatch.setattr(color, "scan", lambda *a, **kw: None)
    monkeypatch.setattr(service, "MuserIndex", lambda *a, **kw: MuserIndex(tmp_path / "db"), raising=False)
    monkeypatch.setattr(indexjob, "EVERY", 0.05)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(service.create_app(), host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    url = f"http://127.0.0.1:{port}"
    for _ in range(200):
        try:
            if json.load(urllib.request.urlopen(url + "/api/status")).get("task") is None:
                break
        except OSError:
            pass
        time.sleep(0.05)
    monkeypatch.setattr(cli, "SERVICE", url)
    monkeypatch.setattr(mcp, "SERVICE_URL", url)
    pics = tmp_path / "pics"
    pics.mkdir()
    for i in range(3):
        Image.new("RGB", (40, 40), (60 * i, 90, 120)).save(pics / f"{i}.png")
    yield pics
    server.should_exit = True


def test_the_command_waits_and_counts(live):
    r = CliRunner().invoke(cli.app, ["index", str(live)])
    assert r.exit_code == 0, r.output
    assert "+3 added" in r.output


def test_the_agent_tool_waits_and_counts(live):
    assert "+3 added" in mcp.index_folder(str(live))


def test_the_agent_tool_answers_before_its_client_gives_up(live, monkeypatch):
    monkeypatch.setattr(mcp, "INDEX_WAIT", 0)
    assert "Still indexing" in mcp.index_folder(str(live))


def test_errors_are_said_plainly(live, monkeypatch):
    from muser.index import MuserIndex
    pics = live
    r = CliRunner().invoke(cli.app, ["index", str(pics / "gone")])
    assert r.exit_code == 1 and "not a folder" in r.output
    assert "not a folder" in mcp.index_folder(str(pics / "gone"))

    def full(*a, **kw):
        raise OSError("no room left")
    monkeypatch.setattr(MuserIndex, "index_folder", full)
    r = CliRunner().invoke(cli.app, ["index", str(pics)])
    assert r.exit_code == 1 and "no room left" in r.output


def test_a_result_that_was_already_cleared_is_not_an_error():
    assert indexjob.follow(lambda: {"task": None}, "/a") is None
    assert indexjob.follow(lambda: {"task": {"kind": "indexing", "folder": "/b"}}, "/a") is None


def test_a_table_that_is_still_being_made_is_not_there_yet(tmp_path):
    from muser.index import MuserIndex
    idx = MuserIndex(tmp_path / "db")
    (tmp_path / "db" / "img__m.lance").mkdir()                             # what a reader sees before the first write is done
    assert "img__m" in idx.db.table_names() and idx.count("m") == 0 and idx.sizes("m") == {}
