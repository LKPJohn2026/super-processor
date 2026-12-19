"""Fetch one pinned weights file from GitHub, keeping it only if it matches.

DPIR and SPAN both use this. The file comes from one pinned URL, over HTTPS,
from GitHub's hosts only (redirects included), and is put in place only if
its size and SHA-256 match: it is written to a private temp file beside the
target and renamed over it at the end, so a half-downloaded or wrong file is
never left where the loader looks.
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

# github.com redirects a release asset to its asset storage and a /raw/ path
# to raw.githubusercontent.com.
GITHUB_HOSTS = frozenset(
    {
        "github.com",
        "raw.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "objects.githubusercontent.com",
    }
)
TIMEOUT_S = 60.0
MAX_REDIRECTS = 5
CHUNK = 1 << 20


@dataclass(frozen=True)
class PinnedFile:
    """One file to fetch: ``name`` is how messages call it ("DPIR", "SPAN")."""

    name: str
    url: str
    size: int
    sha256: str
    error: type[Exception]


def sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(CHUNK), b""):
            hasher.update(block)
    return hasher.hexdigest()


@contextlib.contextmanager
def waiting_lock(
    lock: threading.Lock,
    should_stop: Callable[[], None] | None,
    poll_s: float,
) -> Iterator[None]:
    """Hold ``lock``, calling ``should_stop`` every ``poll_s`` while waiting.

    Another render may be downloading for many minutes; a Stop on this one
    must not wait for that to end.
    """
    while not lock.acquire(timeout=poll_s):
        if should_stop is not None:
            should_stop()
    try:
        yield
    finally:
        lock.release()


def require_github(url: str, name: str, error: type[Exception]) -> None:
    parts = urllib.parse.urlsplit(url)
    if parts.scheme != "https" or (parts.hostname or "") not in GITHUB_HOSTS:
        raise error(
            f"refusing to fetch the {name} weights from {parts.scheme}://"
            f"{parts.hostname or ''}: only GitHub over HTTPS is allowed"
        )


class GitHubOnly(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only over HTTPS to one of GitHub's hosts."""

    max_redirections = MAX_REDIRECTS
    name = "the"
    error: type[Exception] = RuntimeError

    def redirect_request(
        self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str
    ) -> Any:
        require_github(newurl, self.name, self.error)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def open_pinned(
    url: str, name: str, error: type[Exception]
) -> IO[bytes]:  # pragma: no cover - needs network
    require_github(url, name, error)
    handler = type("_Redirects", (GitHubOnly,), {"name": name, "error": error})()
    opener = urllib.request.build_opener(handler)
    request = urllib.request.Request(url, headers={"User-Agent": "super-processor"})
    response: IO[bytes] = opener.open(request, timeout=TIMEOUT_S)
    final = getattr(response, "geturl", lambda: url)()
    require_github(final, name, error)
    return response


def _make_private_dirs(folder: Path) -> None:
    """Create ``folder`` and any missing parents, each readable only by this
    user (existing folders are left as they are)."""
    missing: list[Path] = []
    current = folder.absolute()
    while not current.exists() and current != current.parent:
        missing.append(current)
        current = current.parent
    for item in reversed(missing):
        item.mkdir(mode=0o700, exist_ok=True)


def download(
    path: Path,
    pinned: PinnedFile,
    opener: Callable[[str], IO[bytes]],
    *,
    should_stop: Callable[[], None] | None,
    deadline_s: float,
    offline: Callable[[BaseException], str],
) -> None:
    """Fetch ``pinned.url`` into ``path``; only a file with the pinned size
    and hash is ever put there (an atomic rename of a private temp file).

    ``should_stop`` is called between chunks; whatever it raises ends the
    download, keeping nothing. ``offline`` words the error for a network
    failure or a download that took longer than ``deadline_s``.
    """
    error = pinned.error
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.part")
    hasher = hashlib.sha256()
    got = 0
    deadline = time.monotonic() + deadline_s
    try:
        try:
            _make_private_dirs(path.parent)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except OSError as exc:
            # Say what to do (e.g. start from a folder you can write to).
            raise error(offline(exc)) from exc
        with os.fdopen(fd, "wb") as out:
            try:
                response = opener(pinned.url)
            except (OSError, urllib.error.URLError, http.client.HTTPException) as exc:
                raise error(offline(exc)) from exc
            with contextlib.closing(response):
                while True:
                    if should_stop is not None:
                        should_stop()
                    if time.monotonic() > deadline:
                        raise error(offline(TimeoutError("the download took too long")))
                    try:
                        block = response.read(CHUNK)
                    except (OSError, http.client.HTTPException) as exc:
                        raise error(offline(exc)) from exc
                    if not block:
                        break
                    got += len(block)
                    if got > pinned.size:
                        raise error(
                            f"the {pinned.name} download from {pinned.url} is "
                            f"larger than {pinned.size} bytes; nothing was kept"
                        )
                    hasher.update(block)
                    out.write(block)
        if got != pinned.size or hasher.hexdigest() != pinned.sha256:
            raise error(
                f"the {pinned.name} download from {pinned.url} is not the expected "
                f"file ({got} bytes, sha256 {hasher.hexdigest()[:12]}...); nothing "
                "was kept"
            )
        os.replace(tmp, path)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()
