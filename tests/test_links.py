import json
import subprocess

import pytest

from muser import records
from muser.feedback import Feedback, identify
from muser.imagerecord import validate
from muser.ingest import Whys
from muser.links import Names, links
from tests.test_records import _img

A, B, C = ("7AAEC511-4F8F-4D44-8583-2590C172C12C", "11111111-2222-4333-8444-555555555555",
           "99999999-2222-4333-8444-555555555555")


@pytest.fixture
def wiki(tmp_path, monkeypatch):
    root = tmp_path / "wikis"

    def page(at, text):
        f = root / at
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")

    page(f"notes-corpus/work/{A}.md", "# The house that hums at night\n\n- note_id\n")
    page(f"notes-corpus/blog/{B}.md", "# Red room\n")
    page(f"notes-corpus/blog/{C}.md", "# A list of good doors\n")
    page("projects/central/doors.md", "---\ntype: x\n---\n# A list of good doors\n")            # the same name again
    page("projects/central/todos.md", "# To-dos (CEN)\n")
    page("projects/blog/todos.md", "# To-dos (BLOG)\n")
    page("projects/central/decisions/CEN-D138.md", "# CEN-D138 · links only when named\n")
    page("projects/glass/lamp.md", "---\nredirect_to: proj-glass/lamp\n---\n\nMoved to [[proj-glass/lamp]].\n")
    page("projects/proj-glass/lamp.md", "# The house that hums at night in glass\n")
    page("securestore/keys.md", "# The secret list of all keys\n")
    monkeypatch.setenv("MUSER_WIKI", str(root))
    return root


@pytest.mark.parametrize("text, want", [
    ("for the house that hums at night, its light", [f"notes-corpus/work/{A}.md"]),
    ('goes with "red room"', [f"notes-corpus/blog/{B}.md"]),
    ("goes with [[Red room]]", [f"notes-corpus/blog/{B}.md"]),
    (f"see note {A.lower()}", [f"notes-corpus/work/{A}.md"]),
    ("see [[central/todos#Open|the list]] and projects/blog/todos.md.",
     ["projects/central/todos.md", "projects/blog/todos.md"]),
    ("https://wiki.ward.run/projects/central/todos", ["projects/central/todos.md"]),
    ("decided in CEN-D138", ["projects/central/decisions/CEN-D138.md"]),
    ("the lamp of glass/lamp", ["projects/proj-glass/lamp.md"]),                                    # the page was moved
    ("The house that hums at night in glass", ["projects/proj-glass/lamp.md"]),                    # not the shorter name too
    ("a red room with a lamp", []),                                                                 # ordinary words
    ('the "lamp" there', []),
    ("a house that hums, at night", []),                                                            # alike is not named
    ("https://example.com/central/todos", []),                                                      # somebody else's page
    (f"https://example.com/?id={A}&p=central/todos", []),
    ("The secret list of all keys", []),
])
def test_only_what_is_named(wiki, text, want):
    assert [at for at, _ in Names().find(text)] == want


@pytest.mark.parametrize("text", ["a list of good doors", '"A list of good doors"', "[[A list of good doors]]",
                                  "[[todos]]", "todos.md"])
def test_a_name_that_fits_more_than_one_links_nothing(wiki, text):
    names = Names()
    assert names.find(text) == []
    (wiki / "projects" / "central" / "doors.md").unlink()
    (wiki / "projects" / "blog" / "todos.md").unlink()
    assert len(Names().find(text)) == 1                         # with one of the two gone it is clear


def test_the_record_says_where_the_name_stood(wiki, tmp_path, monkeypatch):
    home = tmp_path / "home"
    named, plain = _img(tmp_path / "ideas" / "a.png", "red"), _img(tmp_path / "ideas" / "b.png", "blue")
    Whys(home).add(identify(named), "light of the house that hums at night", at="2026-12-01T00:00:00Z")
    Whys(home).add(identify(plain), "a list of good doors")
    b = Feedback(home).save_board("film", [{**identify(named), "why": "for [[central/todos]]"}])
    out = tmp_path / "records.jsonl"
    stats = records.write_records([named, plain], "m", out, root=home)
    recs = {r["path_history"][0]["path"]: r for r in map(json.loads, out.read_text().splitlines())}
    r = recs[named]
    assert (r["note_ids"], r["wiki_refs"]) == ([A], ["projects/central/todos.md"]) and validate(r) == []
    assert r["links"] == [
        {"kind": "note", "ref": A, "name": "the house that hums at night", "where": "why", "board_id": None,
         "at": "2026-12-01T00:00:00Z", "by": "conner"},
        {"kind": "wiki", "ref": "projects/central/todos.md", "name": "central/todos", "where": "board",
         "board_id": b["board_id"], "at": b["created_at"], "by": "agent"}]
    assert r["provenance"]["note_ids"] == "derived"
    assert not {"note_ids", "wiki_refs", "links"} & recs[plain].keys()
    assert (stats["wiki_pages"], stats["linked"]) == (8, 1)

    monkeypatch.setenv("MUSER_WIKI", str(tmp_path / "nowhere"))         # the checkout is not there today
    before = out.read_text()
    assert records.write_records([named, plain], "m", out, root=home)["wiki_pages"] == 0
    assert out.read_text() == before

    monkeypatch.setenv("MUSER_WIKI", str(wiki))                         # a second note of that name: the link goes
    (wiki / "projects" / "again.md").write_text("# The house that hums at night\n")
    records.write_records([named, plain], "m", out, root=home)
    r = next(r for r in map(json.loads, out.read_text().splitlines()) if r.get("wiki_refs"))
    assert "note_ids" not in r and "note_ids" not in r["provenance"] and len(r["links"]) == 1


def test_no_whys_no_links(wiki):
    assert links([], Names()) == []


def _git(at, *cmd):
    subprocess.run(["git", "-C", str(at), "-c", "user.name=t", "-c", "user.email=t@t.invalid", *cmd], check=True, capture_output=True)


def test_the_wiki_is_pulled_before_the_records_are_made(tmp_path, monkeypatch, capfd):
    origin, here = tmp_path / "origin", tmp_path / "here"
    (origin / "projects/central").mkdir(parents=True)
    _git(origin, "init", "-q")
    (origin / "projects/central/old.md").write_text("# The first page of all\n")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "1")
    _git(tmp_path, "clone", "-q", str(origin), str(here))
    (origin / "projects/central/new.md").write_text("# The lamp over the stairs\n")
    _git(origin, "add", ".")
    _git(origin, "commit", "-qm", "2")
    monkeypatch.setenv("MUSER_WIKI", str(here))
    root, img = tmp_path / "home", _img(tmp_path / "a.png", 9)
    Whys(root).add(identify(img), "like The lamp over the stairs", "conner")
    out = root / "records.jsonl"
    records.write_records([img], "m", out, root)
    assert json.loads(out.read_text())["wiki_refs"] == ["projects/central/new.md"] and "wiki: up to date" in capfd.readouterr().err

    _git(origin, "commit", "-q", "--amend", "-m", "other history")         # cannot be fast-forwarded: told, and it goes on
    _git(here, "commit", "-q", "--allow-empty", "-m", "local")
    records.write_records([img], "m", out, root)
    said = capfd.readouterr().err
    assert "FAILED" in said and "newer notes are not linked" in said and json.loads(out.read_text())["wiki_refs"]
    monkeypatch.setenv("MUSER_WIKI", str(tmp_path / "home"))               # a plain folder: nothing to pull, nothing to say
    records.write_records([img], "m", out, root)
    assert "wiki:" not in capfd.readouterr().err
