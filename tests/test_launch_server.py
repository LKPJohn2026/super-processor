"""How a browser logs in to the wizard from the address `review` opens, the
one-time open codes behind it, the weights download's failure paths and
doctor's SPAN line.

A browser leaves a SameSite=Strict cookie off a redirect in a navigation
another site started, so a cross-site launch gets a page that moves on from
the wizard's own origin instead of a 303.
"""

from __future__ import annotations

import hashlib
import http.client
import io
import os
import sys
import types
from collections.abc import Iterator
from http.client import HTTPConnection
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import pytest

from super_processor import doctor, review, span_sr
from super_processor.review import (
    OPEN_CODE_LIFETIME_S,
    OPEN_CODE_PARAM,
    OpenCodes,
    WizardServer,
    wizard_cookie_name,
)
from super_processor.span_sr import SpanError

TOKEN = "launch-server-token"


class Reply:
    def __init__(self, response: http.client.HTTPResponse) -> None:
        self.status = response.status
        self.raw = response.getheaders()
        self.headers = dict(self.raw)
        self.body = response.read()

    def all(self, name: str) -> list[str]:
        return [value for key, value in self.raw if key.lower() == name.lower()]


def _request(base: str, path: str, headers: dict[str, str] | None = None) -> Reply:
    parsed = urlparse(base)
    connection = HTTPConnection(parsed.hostname or "127.0.0.1", parsed.port)
    try:
        connection.request("GET", path, headers=dict(headers or {}))
        return Reply(connection.getresponse())
    finally:
        connection.close()


def _port(base: str) -> int:
    return int(urlparse(base).port or 0)


def _path(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.path}?{parsed.query}"


def _assert_login_cookie(reply: Reply, base: str) -> None:
    cookies = reply.all("Set-Cookie")
    assert len(cookies) == 1
    parts = [part.strip() for part in cookies[0].split(";")]
    assert parts[0] == f"{wizard_cookie_name(_port(base))}={TOKEN}"
    assert {"HttpOnly", "SameSite=Strict", "Path=/"} <= set(parts[1:])


@pytest.fixture
def server(tmp_path: Path) -> Iterator[WizardServer]:
    running = WizardServer(tmp_path, token=TOKEN)
    running.start()
    try:
        yield running
    finally:
        running.stop()


@pytest.fixture
def base(server: WizardServer) -> str:
    return server.url


# -- ?token= ---------------------------------------------------------------------


def test_a_cross_site_launch_gets_a_page_and_the_cookie(base: str) -> None:
    reply = _request(base, f"/?token={TOKEN}", {"Sec-Fetch-Site": "cross-site"})
    assert reply.status == 200
    assert reply.headers["Content-Type"].startswith("text/html")
    assert "Location" not in reply.headers
    _assert_login_cookie(reply, base)
    assert reply.all("Cache-Control") == ["no-store"]
    text = reply.body.decode()
    assert "<meta http-equiv='refresh' content='0;url=/'>" in text
    assert TOKEN not in text


def test_a_cross_site_launch_keeps_other_fields_and_escapes_them(base: str) -> None:
    reply = _request(
        base, f"/jobs/a?x=1&y=%27&token={TOKEN}", {"Sec-Fetch-Site": "cross-site"}
    )
    assert reply.status == 200
    text = reply.body.decode()
    assert "url=/jobs/a?x=1&amp;y=%27'" in text
    assert TOKEN not in text


@pytest.mark.parametrize("site", ["none", "same-origin", None])
def test_a_trusted_launch_still_redirects(base: str, site: str | None) -> None:
    headers = {} if site is None else {"Sec-Fetch-Site": site}
    reply = _request(base, f"/?token={TOKEN}", headers)
    assert reply.status == 303
    assert reply.headers["Location"] == "/"
    _assert_login_cookie(reply, base)
    assert reply.all("Cache-Control") == ["no-store"]
    assert reply.body == b""


@pytest.mark.parametrize("site", ["cross-site", "same-site"])
def test_a_wrong_token_from_another_site_sets_nothing(base: str, site: str) -> None:
    reply = _request(base, "/?token=guess", {"Sec-Fetch-Site": site})
    assert reply.status == 401
    assert "Set-Cookie" not in reply.headers
    assert TOKEN.encode() not in reply.body


# -- ?open= ----------------------------------------------------------------------


def test_the_open_url_carries_a_code_not_the_token(server: WizardServer) -> None:
    url = server.open_url()
    assert url.startswith(f"{server.url}/?{OPEN_CODE_PARAM}=")
    assert TOKEN not in url
    assert server.open_url() != url  # a new code each time


def test_an_open_code_logs_in_once(server: WizardServer, base: str) -> None:
    path = _path(server.open_url())
    reply = _request(base, path, {"Sec-Fetch-Site": "none"})
    assert reply.status == 303
    assert reply.headers["Location"] == "/"
    _assert_login_cookie(reply, base)
    assert reply.all("Cache-Control") == ["no-store"]
    # Spent: a second use (say, from the process list) gets nothing.
    again = _request(base, path, {"Sec-Fetch-Site": "none"})
    assert again.status == 401
    assert "Set-Cookie" not in again.headers
    assert TOKEN.encode() not in again.body


@pytest.mark.parametrize("code", ["made-up", ""])
def test_an_unknown_open_code_is_refused(base: str, code: str) -> None:
    reply = _request(base, f"/?{OPEN_CODE_PARAM}={code}", {"Sec-Fetch-Site": "none"})
    assert reply.status == 401
    assert "Set-Cookie" not in reply.headers


def test_the_run_token_is_not_an_open_code(base: str) -> None:
    reply = _request(base, f"/?{OPEN_CODE_PARAM}={TOKEN}", {"Sec-Fetch-Site": "none"})
    assert reply.status == 401
    assert "Set-Cookie" not in reply.headers


def test_an_expired_open_code_is_refused(server: WizardServer, base: str) -> None:
    server.open_codes._lifetime_s = -1.0  # every new code is already stale
    reply = _request(base, _path(server.open_url()), {"Sec-Fetch-Site": "none"})
    assert reply.status == 401
    assert "Set-Cookie" not in reply.headers


def test_a_cross_site_open_gets_a_page(server: WizardServer, base: str) -> None:
    code = server.open_url().rsplit("=", 1)[1]
    reply = _request(
        base, f"/?{OPEN_CODE_PARAM}={code}", {"Sec-Fetch-Site": "cross-site"}
    )
    assert reply.status == 200
    assert reply.headers["Content-Type"].startswith("text/html")
    _assert_login_cookie(reply, base)
    text = reply.body.decode()
    assert "<meta http-equiv='refresh' content='0;url=/'>" in text
    assert code not in text and TOKEN not in text


def test_an_open_keeps_other_fields(server: WizardServer, base: str) -> None:
    code = server.open_url().rsplit("=", 1)[1]
    reply = _request(
        base, f"/jobs/a?x=1&{OPEN_CODE_PARAM}={code}&y=2", {"Sec-Fetch-Site": "none"}
    )
    assert reply.status == 303
    assert reply.headers["Location"] == "/jobs/a?x=1&y=2"


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """A clock for OpenCodes only (no server runs in these tests)."""
    fake = _Clock()
    monkeypatch.setattr(review, "time", types.SimpleNamespace(monotonic=fake.monotonic))
    return fake


def test_spend_is_true_once() -> None:
    codes = OpenCodes()
    code = codes.mint()
    assert codes.spend(code) is True
    assert codes.spend(code) is False
    assert codes.spend("unknown") is False
    assert codes.spend("") is False


def test_codes_are_independent() -> None:
    codes = OpenCodes()
    first, second = codes.mint(), codes.mint()
    assert first != second
    assert codes.spend(second) is True
    assert codes.spend(first) is True


def test_a_code_lasts_its_lifetime(clock: _Clock) -> None:
    codes = OpenCodes()
    code = codes.mint()
    clock.now += OPEN_CODE_LIFETIME_S - 1
    assert codes.spend(code) is True
    late = codes.mint()
    clock.now += OPEN_CODE_LIFETIME_S + 1
    assert codes.spend(late) is False


def test_a_zero_lifetime_code_is_refused_once_time_moves(clock: _Clock) -> None:
    codes = OpenCodes(lifetime_s=0)
    code = codes.mint()
    clock.now += 0.001
    assert codes.spend(code) is False


# -- the weights download's failure paths ---------------------------------------

GOOD = b"the real SPAN weights, for this test"


class _Response(io.BytesIO):
    def __init__(self, data: bytes, error: BaseException | None = None) -> None:
        super().__init__(data)
        self.error = error

    def read(self, size: int | None = -1) -> bytes:
        if self.error is not None:
            raise self.error
        return super().read(size)


@pytest.fixture
def fetchable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """GOOD is the pinned file and the download is on; returns the models dir."""
    monkeypatch.setattr(span_sr, "SPAN_SHA256", hashlib.sha256(GOOD).hexdigest())
    monkeypatch.setattr(span_sr, "SPAN_SIZE", len(GOOD))
    monkeypatch.delenv(span_sr.SPAN_DOWNLOAD_ENV, raising=False)
    return tmp_path / "models"


def _leftovers(folder: Path) -> list[str]:
    if not folder.exists():
        return []
    return sorted(str(p.relative_to(folder)) for p in folder.rglob("*"))


def test_an_incomplete_read_is_a_network_error(fetchable: Path) -> None:
    def opener(url: str) -> _Response:
        return _Response(GOOD, http.client.IncompleteRead(b""))

    with pytest.raises(SpanError, match="could not download the SPAN weights"):
        span_sr.resolve_span_weights(fetchable, opener=opener)
    assert _leftovers(fetchable / span_sr.SPAN_DIR) == []


def test_an_http_exception_from_the_opener_is_a_network_error(
    fetchable: Path,
) -> None:
    def opener(url: str) -> Any:
        raise http.client.RemoteDisconnected("closed")

    with pytest.raises(SpanError, match="could not download the SPAN weights"):
        span_sr.resolve_span_weights(fetchable, opener=opener)
    assert _leftovers(fetchable / span_sr.SPAN_DIR) == []


def test_a_bad_status_line_is_a_network_error(fetchable: Path) -> None:
    def opener(url: str) -> _Response:
        return _Response(b"", http.client.BadStatusLine("garbage"))

    with pytest.raises(SpanError, match="could not download"):
        span_sr.resolve_span_weights(fetchable, opener=opener)
    assert _leftovers(fetchable / span_sr.SPAN_DIR) == []


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions that bind this user",
)
def test_an_unwritable_folder_is_a_span_error(tmp_path: Path, fetchable: Path) -> None:
    locked = tmp_path / "locked"
    locked.mkdir()
    models = locked / "models"
    opened: list[str] = []

    def opener(url: str) -> _Response:
        opened.append(url)
        return _Response(GOOD)

    locked.chmod(0o500)
    try:
        with pytest.raises(SpanError, match="could not download the SPAN weights"):
            span_sr.resolve_span_weights(models, opener=opener)
    finally:
        locked.chmod(0o700)
    assert opened == []  # nothing was fetched with nowhere to put it
    assert _leftovers(locked) == []


@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs POSIX permissions that bind this user",
)
def test_an_unwritable_span_folder_is_a_span_error(fetchable: Path) -> None:
    folder = fetchable / span_sr.SPAN_DIR
    folder.mkdir(parents=True)
    folder.chmod(0o500)
    try:
        with pytest.raises(SpanError, match="could not download"):
            span_sr.resolve_span_weights(fetchable, opener=lambda url: _Response(GOOD))
    finally:
        folder.chmod(0o700)
    assert _leftovers(folder) == []


def test_a_good_download_still_lands(fetchable: Path) -> None:
    path = span_sr.resolve_span_weights(fetchable, opener=lambda url: _Response(GOOD))
    assert path.read_bytes() == GOOD
    assert _leftovers(fetchable / span_sr.SPAN_DIR) == [span_sr.SPAN_FILE]


# -- doctor: SPAN weights --------------------------------------------------------


@pytest.fixture
def models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    folder = tmp_path / "models"
    monkeypatch.setenv("SUPER_PROCESSOR_MODELS", str(folder))
    return folder


def test_missing_span_weights_are_fetched(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(span_sr.SPAN_DOWNLOAD_ENV, raising=False)
    result = doctor.check_span_weights()
    assert result.name == "model:span"
    assert result.ok is True
    assert "fetched from" in result.detail and span_sr.SPAN_URL in result.detail
    assert result.path == str(span_sr.span_weights_path(models))


def test_span_weights_of_the_right_size(models: Path) -> None:
    path = span_sr.span_weights_path(models)
    path.parent.mkdir(parents=True)
    with path.open("wb") as handle:
        handle.truncate(span_sr.SPAN_SIZE)
    result = doctor.check_span_weights()
    assert result.ok is True
    assert result.detail == f"SPAN weights are at {path}"


def test_a_wrong_size_file_is_fetched_again(
    models: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(span_sr.SPAN_DOWNLOAD_ENV, raising=False)
    path = span_sr.span_weights_path(models)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"x" * 10)
    result = doctor.check_span_weights()
    assert result.ok is True
    assert "(10 bytes); it is fetched again" in result.detail


def test_missing_span_weights_with_the_download_off(models: Path) -> None:
    assert os.environ[span_sr.SPAN_DOWNLOAD_ENV] == "0"  # set by conftest
    result = doctor.check_span_weights()
    assert result.ok is False
    assert "no SPAN weights at" in result.detail


def test_a_pinned_missing_file_is_not_fetched(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(span_sr.SPAN_DOWNLOAD_ENV, raising=False)
    pinned = tmp_path / "mine.pth"
    monkeypatch.setenv(span_sr.SPAN_WEIGHTS_ENV, str(pinned))
    result = doctor.check_span_weights()
    assert result.ok is False
    assert result.path == str(pinned)
