"""Where a saved file was downloaded from (CEN-79). Stdlib, local, reads only.

macOS writes the address into the file when a browser saves it (the ``kMDItemWhereFroms`` attribute: usually the picture's own address, then the
page it was on). It is lost when a program copies only the bytes, and other systems do not write it, so most files may well have none: the record
keeps what was once read. Provenance is ``harvested``: nobody chose these words.
"""
from __future__ import annotations

import ctypes
import os
import plistlib
import re
import sys
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

ATTR = "com.apple.metadata:kMDItemWhereFroms"
DRIVE = "com.google.drivefs.item-id#S"      # written by Google Drive for Desktop on the files it holds
# parts of an address that let whoever has it in, or say who the user is: never kept
_SECRET = ("token", "sig", "key", "auth", "secret", "passw", "session", "credential", "expires", "email", "code", "x-amz", "x-goog", "policy")
_SITES = {"pinimg.com": "pinterest", "pinterest": "pinterest", "twimg.com": "x", "twitter.com": "x", "x.com": "x", "cdninstagram.com": "instagram",
          "instagram.com": "instagram", "redd.it": "reddit", "reddit.com": "reddit", "tumblr.com": "tumblr", "are.na": "are.na", "cosmos.so": "cosmos"}


def _attribute(path: str, name: str = ATTR) -> bytes | None:
    """The raw attribute, or None. Python has no getxattr of its own on macOS, hence libc."""
    if sys.platform == "darwin":
        get = ctypes.CDLL(None, use_errno=True).getxattr
        get.restype = ctypes.c_ssize_t
        get.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int]
        file, attr = os.fsencode(path), name.encode()
        n = get(file, attr, None, 0, 0, 0)
        if n <= 0:
            return None
        buf = ctypes.create_string_buffer(n)
        n = get(file, attr, buf, n, 0, 0)
        return buf.raw[:n] if n > 0 else None
    return None


def clean(url: str) -> str | None:
    """A web address without login, keys and fragment; None for anything else (mail, AirDrop, files, this machine)."""
    try:
        u = urlsplit(url.strip())
        host, port = (u.hostname or "").lower(), u.port
    except (ValueError, AttributeError):
        return None
    if u.scheme not in ("http", "https") or "." not in host or host.endswith((".local", ".localhost")) or host.replace(".", "").isdigit():
        return None
    query = [(k, v) for k, v in parse_qsl(u.query) if not any(s in k.lower() for s in _SECRET)]
    return urlunsplit((u.scheme, host + (f":{port}" if port else ""), u.path, urlencode(query), ""))


def site(url: str) -> str:
    host = urlsplit(url).hostname.removeprefix("www.")
    if ".pinterest." in f".{host}":
        return "pinterest"
    return next((s for h, s in _SITES.items() if host == h or host.endswith("." + h)), host)


def source(path: str) -> dict:
    """{source_url, source_image_url, platform}, only what is known. The page is the source; the picture's own address if there is no page."""
    try:
        raw = _attribute(path)
        said = plistlib.loads(raw) if raw else []
    except Exception:       # a broken attribute says nothing; it must not stop a search
        return {}
    urls = [clean(u) for u in said if isinstance(u, str)] if isinstance(said, list) else []
    image, page = (urls + [None, None])[:2]
    if not (page or image):
        return {}
    out = {"source_url": page or image, "platform": site(page or image)}
    return {**out, "source_image_url": image} if image and page else out


def drive_id(path: str) -> str | None:
    """The file's id in Google Drive, or None: not in Drive, not uploaded yet ("local-..."), or not on macOS."""
    try:
        said = (_attribute(path, DRIVE) or b"").decode("ascii").strip("\0 \n")
    except Exception:
        return None
    return said if re.fullmatch(r"[\w-]{20,}", said) and not said.startswith("local") else None
