"""Which notes and wiki pages a why or a board note names (CEN-79). Pure stdlib, reads a local folder only.

Conner's rule (CEN-D138): an image is tied to a note or page only when its why or a board note names it. Nothing is
guessed from likeness, because a guessed link could pass for his own thinking. So a name counts only when it is written as
  - a wiki path or link: [[central/todos]], projects/central/todos.md, https://wiki.ward.run/...
  - a note's id
  - the title (or the file name) inside [[ ]], or, from two words on, inside quotes
  - the title or file name of four words or more, or an id like CEN-D138, anywhere in the text
Shorter titles ("Hooks", "Red room") are ordinary words. A name that fits more than one note or page links nothing.

The notes and pages are the checkout of the wiki: <root>/<project>/<page>.md, the notes in the project notes-corpus.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

NOTES = "notes-corpus"
PLAIN = 4           # words a title needs to count without quotes or brackets
_UUID = r"[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}"
_KEY = re.compile(r"[A-Z]+-D\d+")
_URL = re.compile(r"https?://[^\s<>\"\])]+")
_PATH = re.compile(r"[\w.-]+(?:/[\w.-]+)+|[\w-][\w.-]*\.md\b")
_BRACKET = re.compile(r"\[\[([^\[\]]+)\]\]")
_QUOTED = re.compile(r"\"([^\"\n]+)\"|“([^”\n]+)”|‘([^’\n]+)’|«([^»\n]+)»|`([^`\n]+)`")


def folder() -> Path:
    return Path(os.environ.get("MUSER_WIKI") or "~/dev/wikis/wikis").expanduser()


def refresh() -> str | None:
    """Bring the wiki checkout up to date before its names are read, and say how that went. None: there is no checkout here.
    Only fast-forward: local work there is never touched. A failure is told and the copy is used as it is."""
    root = folder()
    git = ["git", "-C", str(root)]
    if not root.is_dir():
        return None
    # to a file, not a pipe: a helper that outlives git would keep a pipe open
    with tempfile.TemporaryFile() as out:
        def run(*cmd, wait=20):
            out.seek(0)
            out.truncate()
            code = subprocess.run([*git, *cmd], stdin=subprocess.DEVNULL, stdout=out, stderr=out, timeout=wait,
                                  env={**os.environ, "GIT_TERMINAL_PROMPT": "0"}).returncode
            out.seek(0)
            return code, out.read().decode("utf-8", "replace").strip()
        try:
            if run("rev-parse", "--is-inside-work-tree")[0]:
                return None
            code, said = run("pull", "--ff-only", wait=120)
            at = run("log", "-1", "--format=%h of %cI")[1]
        except (OSError, subprocess.TimeoutExpired) as e:
            code, said, at = 1, "no answer in time" if isinstance(e, subprocess.TimeoutExpired) else str(e), "unknown state"
    if code:
        return f"wiki: git pull --ff-only FAILED in {root}, going on with the copy as it is ({at}); newer notes are not linked. Git said: {' '.join(said.split())[-300:]}"
    return f"wiki: up to date, {at}"


def _words(text: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def _path(text: str) -> str:
    p = unicodedata.normalize("NFC", text).split("#")[0].strip().strip("/").rstrip(".").casefold()
    return p.removesuffix(".md")


class Names:
    """The names of every note and page under `root`. `pages` is 0 when there is no such folder."""

    def __init__(self, root: Path | None = None):
        root = Path(root) if root else folder()
        self.pages = 0
        self.titles: dict[tuple[str, ...], set[str]] = {}
        self.plain: dict[tuple[str, ...], set[str]] = {}
        self.paths: dict[str, set[str]] = {}
        self.full: dict[str, str] = {}
        self.notes: dict[str, set[str]] = {}
        moved = []
        for f in sorted(root.rglob("*.md")):
            at = unicodedata.normalize("NFC", f.relative_to(root).as_posix())
            project, _, page = at.partition("/")
            if not page or "securestore" in at.casefold() or any(p.startswith(".") for p in at.split("/")):
                continue
            try:
                with open(f, encoding="utf-8", errors="replace") as fh:
                    head = fh.read(4000)
            except OSError:
                continue
            front = re.match(r"---\n(.*?)\n---\n", head, re.S)
            to = front and re.search(r"^redirect_to:\s*(\S+)", front[1], re.M)
            if to:
                moved.append((at, f"{project}/{to[1].removesuffix('.md')}.md"))
                continue
            self.pages += 1
            self._path(at, at)
            stem = f.stem
            title = re.search(r"^#[ \t]+(.+)$", head[front.end() if front else 0:], re.M)
            if project == NOTES and re.fullmatch(_UUID, stem):
                self.notes.setdefault(stem.upper(), set()).add(at)
                names = {title[1]} if title else set()
            else:
                names = {stem, title[1]} if title else {stem}
            for name in names:
                w = _words(name)
                if w:
                    self.titles.setdefault(w, set()).add(at)
                    if len(w) >= PLAIN or _KEY.fullmatch(name):
                        self.plain.setdefault(w, set()).add(at)
        for old, new in moved:                  # the old address of a moved page still means that page
            if _path(new) in self.full:
                self._path(old, new)
        self.longest = max(map(len, self.plain), default=0)

    def _path(self, at: str, target: str) -> None:
        self.full[_path(at)] = target
        self.paths.setdefault(_path(at.partition("/")[2]), set()).add(target)

    def _by_path(self, text: str) -> set[str]:
        p = _path(text)
        return {self.full[p]} if p in self.full else self.paths.get(p, set())

    def _by_url(self, url: str) -> set[str]:
        host, _, path = url.split("://", 1)[1].split("?")[0].partition("/")
        parts = path.split("/")
        if host.lower() != "wiki.ward.run":
            return set()
        return next((hit for n in range(len(parts)) if (hit := self._by_path("/".join(parts[n:])))), set())

    def find(self, text: str) -> list[tuple[str, str]]:
        """[(page, the name as it stands in the text)], in the order they stand there."""
        found: list[tuple[int, str, str]] = []

        def take(pattern, look):
            """Each match is looked up once; what named something, also something ambiguous, is not read again as less."""
            nonlocal text
            for m in list(pattern.finditer(text)):
                name = next((g for g in m.groups() if g), m[0])
                hit = look(name)
                if len(hit) == 1:
                    found.append((m.start(), next(iter(hit)), name.strip()))
                if hit or pattern is _URL:
                    text = text[:m.start()] + "\n" * (m.end() - m.start()) + text[m.end():]

        def bracket(name):
            name = name.split("|")[0]
            return self._by_path(name) or self.notes.get(name.strip().upper(), set()) or self.titles.get(_words(name), set())

        take(_URL, self._by_url)
        take(_BRACKET, bracket)
        take(_PATH, lambda name: self._by_path(name) or (self.titles.get(_words(name[:-3]), set()) if "/" not in name else set()))
        take(re.compile(rf"(?<![\w-]){_UUID}(?![\w-])"), lambda name: self.notes.get(name.upper(), set()))
        take(_QUOTED, lambda name: self.titles.get(w, set()) if len(w := _words(name)) > 1 else set())

        words = list(re.finditer(r"\w+", text))
        plain = [_words(m[0]) for m in words]
        i = 0
        while i < len(words):
            for n in range(min(self.longest, len(words) - i), 0, -1):       # the longest name wins
                hit = self.plain.get(tuple(w for ws in plain[i:i + n] for w in ws))
                if hit:
                    if len(hit) == 1:
                        found.append((words[i].start(), next(iter(hit)), text[words[i].start():words[i + n - 1].end()]))
                    i += n
                    break
            else:
                i += 1
        return [(at, name) for _, at, name in sorted(found)]


def links(whys: list[dict], names: Names) -> list[dict]:
    """One entry per note or page and text that names it: what, the name, and where it stood."""
    out = []
    for w in whys:
        seen = set()
        for at, name in names.find(w["text"]):
            if at in seen:
                continue
            seen.add(at)
            stem = at.rsplit("/", 1)[1].removesuffix(".md")
            note = stem if stem.upper() in names.notes and at.startswith(NOTES + "/") else None
            out.append({"kind": "note" if note else "wiki", "ref": note or at, "name": name,
                        "where": "board" if w.get("board_id") else "why", "board_id": w.get("board_id"),
                        "at": w.get("at"), "by": w.get("provenance")})
    return out
