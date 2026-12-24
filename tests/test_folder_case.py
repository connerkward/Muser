"""A folder typed in another case (macOS, Windows) still scopes the search."""
import os
from pathlib import Path

import pytest

from muser import index


def test_spelled_as_the_disk_does(tmp_path):
    real = tmp_path / "My Pictures" / "Été"
    real.mkdir(parents=True)
    typed = tmp_path / "my pictures" / "ÉTÉ"
    assert index.as_on_disk(real) == str(real)
    assert index.as_on_disk(tmp_path / "gone" / "X") == str(tmp_path / "gone" / "X")
    if typed.exists():      # the disk does not tell cases apart
        assert index.as_on_disk(typed) == str(real)
        assert index.MuserIndex._folder_where(str(real)) in index.MuserIndex._folder_where(str(typed))


def test_two_folders_that_differ_only_in_case_stay_two(tmp_path):
    (tmp_path / "a").mkdir()
    try:
        (tmp_path / "A").mkdir()
    except FileExistsError:
        pytest.skip("this disk does not tell cases apart")
    assert [Path(index.as_on_disk(tmp_path / n)).name for n in "aA"] == ["a", "A"]


@pytest.mark.skipif(os.sep != "/", reason="POSIX paths")
def test_on_a_disk_that_ignores_case(tmp_path, monkeypatch):
    """The same on Linux, by letting the disk open any spelling."""
    (tmp_path / "Ideas").mkdir()
    exists, same = Path.exists, os.path.samefile
    monkeypatch.setattr(Path, "exists", lambda self: exists(self) or self.name.lower() == "ideas")
    monkeypatch.setattr(os.path, "samefile", lambda a, b: str(a).lower() == str(b).lower())
    assert index.as_on_disk(tmp_path / "IDEAS") == str(tmp_path / "Ideas")
    where = index.MuserIndex._folder_where(str(tmp_path / "IDEAS"))
    assert "/Ideas/'" in where and "/IDEAS/'" in where and where.startswith("((")
