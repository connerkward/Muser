"""Two threads build the same thumbnail: on Windows the second may not replace a file that is open."""
from pathlib import Path

from tests.test_feedback import _Shade, client, imgs  # noqa: F401  (fixtures)


def test_the_slower_one_uses_the_others_thumb(client, imgs, monkeypatch, tmp_path):  # noqa: F811
    from muser.registry import DEFAULT_MODEL
    client.idx.add_images(DEFAULT_MODEL, _Shade(), imgs)

    def other_was_first(self, target):
        Path(target).write_bytes(self.read_bytes())
        raise PermissionError("in use")
    monkeypatch.setattr(Path, "replace", other_was_first)
    assert client.get("/api/thumb", params={"path": imgs[0]}).status_code == 200
    assert not list((tmp_path / "home" / "thumb_cache").glob("*.tmp"))

    def refused(self, target):
        raise PermissionError("no access")
    monkeypatch.setattr(Path, "replace", refused)
    assert client.get("/api/thumb", params={"path": imgs[1]}).status_code == 404
