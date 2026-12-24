"""Export of labelled personal images to the main library: copies only, never into a folder that is not there (MUS-3)."""
import json

import pytest

from muser.personal import evaluate as ev


@pytest.fixture
def library(tmp_path, monkeypatch):
    lib = tmp_path / "library"
    monkeypatch.setattr(ev, "LIBRARY", str(lib))
    monkeypatch.setattr(ev, "EXPORT_ROOT", str(lib / "from-personal"))
    monkeypatch.setattr(ev, "EXPORT_MANIFEST", tmp_path / "export_manifest.json")
    monkeypatch.setattr(ev, "_snapshot_ref_vectors", lambda paths: 0)
    takeout = tmp_path / "takeout"
    labels = {}
    for folder, label in (("a", "reference"), ("b", "reference"), ("c", "in_between"), ("d", "personal")):
        f = takeout / folder / "IMG_1.jpg"
        f.parent.mkdir(parents=True)
        f.write_text(folder)
        labels[str(f)] = {"label": label}
    monkeypatch.setattr(ev, "_load_labels", lambda: labels)
    return lib, takeout


def test_every_original_stays_and_a_second_run_copies_nothing(library):
    lib, takeout = library
    lib.mkdir()
    r = ev.export_to_main()
    assert (r["copied_reference"], r["copied_in_between"]) == (2, 1)
    assert sorted(f.read_text() for f in takeout.rglob("*.jpg")) == ["a", "b", "c", "d"]
    assert sorted(f.read_text() for f in lib.rglob("*.jpg")) == ["a", "b", "c"]  # same names do not overwrite each other
    assert {v["mode"] for v in json.loads(ev.EXPORT_MANIFEST.read_text()).values()} == {"copy"}
    assert ev.export_status()["pending"] == {"reference": 0, "in_between": 0}
    assert ev.export_to_main()["copied_reference"] == 0


def test_a_missing_library_is_an_error_and_makes_no_folder(library):
    lib, _ = library
    with pytest.raises(FileNotFoundError, match="main library folder not found"):
        ev.export_to_main()
    assert not lib.exists() and not ev.EXPORT_MANIFEST.exists()
