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


def test_each_thumb_is_built_once(client, imgs, monkeypatch):  # noqa: F811
    import time
    from concurrent.futures import ThreadPoolExecutor

    from muser import embedders
    from muser.registry import DEFAULT_MODEL
    client.idx.add_images(DEFAULT_MODEL, _Shade(), imgs)
    built, load = [], embedders._load_rgb

    def slow(path, **kw):
        built.append(path)
        time.sleep(0.2)
        return load(path, **kw)
    monkeypatch.setattr(embedders, "_load_rgb", slow)
    with ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda _: client.get("/api/thumb", params={"path": imgs[0]}).status_code, range(8)))
    assert got == [200] * 8 and len(built) == 1
