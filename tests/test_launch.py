"""``review`` opens the wizard itself: which browser, and when not to.

No real browser is started: the browser search, the process start and
:func:`webbrowser.open` are all stand-ins here.
"""

from __future__ import annotations

import webbrowser

import pytest

from super_processor import launch

URL = "http://127.0.0.1:8765/?open=one-time-code"


# -- app_browser ----------------------------------------------------------------

WIN_ENV = {
    "ProgramFiles": "C:\\Program Files",
    "ProgramFiles(x86)": "C:\\Program Files (x86)",
    "LOCALAPPDATA": "C:\\Users\\me\\AppData\\Local",
}
CHROME_WIN = "C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"
EDGE_WIN = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe"
CHROME_USER = "C:\\Users\\me\\AppData\\Local\\Google\\Chrome\\Application\\chrome.exe"


def test_windows_prefers_chrome_over_edge() -> None:
    present = {CHROME_WIN, EDGE_WIN}
    found = launch.app_browser(
        platform="win32", environ=WIN_ENV, is_file=present.__contains__
    )
    assert found == (CHROME_WIN, "Chrome")


def test_windows_finds_a_per_user_chrome() -> None:
    present = {CHROME_USER}
    found = launch.app_browser(
        platform="win32", environ=WIN_ENV, is_file=present.__contains__
    )
    assert found == (CHROME_USER, "Chrome")


def test_windows_finds_edge_when_only_it_is_there() -> None:
    present = {EDGE_WIN}
    found = launch.app_browser(
        platform="win32", environ=WIN_ENV, is_file=present.__contains__
    )
    assert found == (EDGE_WIN, "Edge")


def test_windows_with_a_trailing_backslash_in_the_root() -> None:
    env = {"ProgramFiles": "C:\\Program Files\\"}
    present = {CHROME_WIN}
    found = launch.app_browser(
        platform="win32", environ=env, is_file=present.__contains__
    )
    assert found == (CHROME_WIN, "Chrome")


def test_windows_with_nothing_installed() -> None:
    asked: list[str] = []

    def is_file(path: str) -> bool:
        asked.append(path)
        return False

    found = launch.app_browser(platform="win32", environ=WIN_ENV, is_file=is_file)
    assert found is None
    assert asked  # it did look
    # An empty or missing root is never turned into a relative path.
    assert launch.app_browser(platform="win32", environ={}, is_file=is_file) is None
    assert all(path.startswith("C:\\") for path in asked)


def test_macos_prefers_chrome_then_edge() -> None:
    chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
    edge = "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"
    both = {chrome, edge}
    assert launch.app_browser(platform="darwin", is_file=both.__contains__) == (
        chrome,
        "Chrome",
    )
    only_edge = {edge}
    assert launch.app_browser(platform="darwin", is_file=only_edge.__contains__) == (
        edge,
        "Edge",
    )
    assert launch.app_browser(platform="darwin", is_file=lambda _: False) is None


def test_linux_respects_the_order_and_knows_brave_origin() -> None:
    asked: list[str] = []

    def which_none(command: str) -> str | None:
        asked.append(command)
        return None

    assert launch.app_browser(platform="linux", which=which_none) is None
    assert asked[0] == "google-chrome"
    assert "brave-origin" in asked
    assert asked.index("chromium") < asked.index("microsoft-edge")
    assert asked.index("microsoft-edge") < asked.index("brave-browser")

    installed = {"brave-origin": "/usr/bin/brave-origin", "vivaldi": "/usr/bin/v"}
    assert launch.app_browser(platform="linux", which=installed.get) == (
        "/usr/bin/brave-origin",
        "Brave",
    )
    installed["chromium"] = "/usr/bin/chromium"
    assert launch.app_browser(platform="linux", which=installed.get) == (
        "/usr/bin/chromium",
        "Chromium",
    )


# -- has_display ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("environ", "expected"),
    [
        ({}, False),
        ({"DISPLAY": ""}, False),
        ({"DISPLAY": ":0"}, True),
        ({"WAYLAND_DISPLAY": "wayland-0"}, True),
        ({"DISPLAY": "", "WAYLAND_DISPLAY": "wayland-0"}, True),
    ],
)
def test_linux_needs_a_display(environ: dict[str, str], expected: bool) -> None:
    assert launch.has_display(platform="linux", environ=environ) is expected


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_windows_and_macos_have_a_display_at_the_machine(platform: str) -> None:
    assert launch.has_display(platform=platform, environ={}) is True


@pytest.mark.parametrize("platform", ["win32", "darwin", "linux"])
@pytest.mark.parametrize(
    "ssh",
    [
        {"SSH_CONNECTION": "10.0.0.2 51000 10.0.0.1 22"},
        {"SSH_TTY": "/dev/pts/3"},
    ],
)
def test_over_ssh_there_is_no_display(platform: str, ssh: dict[str, str]) -> None:
    # Even with a desktop session's DISPLAY forwarded or left behind.
    environ = {"DISPLAY": ":0", "WAYLAND_DISPLAY": "wayland-0", **ssh}
    assert launch.has_display(platform=platform, environ=environ) is False


@pytest.mark.parametrize("platform", ["win32", "linux"])
def test_empty_ssh_variables_do_not_count(platform: str) -> None:
    environ = {"DISPLAY": ":0", "SSH_CONNECTION": "", "SSH_TTY": ""}
    assert launch.has_display(platform=platform, environ=environ) is True


# -- open_wizard --------------------------------------------------------------------


class Calls:
    def __init__(self) -> None:
        self.started: list[list[str]] = []
        self.opened: list[str] = []


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> Calls:
    """Stand-ins for everything that would start a browser."""
    seen = Calls()
    monkeypatch.setattr(launch, "has_display", lambda **_kw: True)
    monkeypatch.setattr(
        launch, "app_browser", lambda **_kw: ("/opt/chrome/chrome", "Chrome")
    )
    monkeypatch.setattr(launch, "_start_detached", seen.started.append)

    def fake_open(url: str, *_args: object, **_kw: object) -> bool:
        seen.opened.append(url)
        return True

    monkeypatch.setattr(webbrowser, "open", fake_open)
    return seen


def test_an_app_window_gets_the_address(calls: Calls) -> None:
    assert launch.open_wizard(URL) == "opened in a Chrome window"
    assert calls.started == [["/opt/chrome/chrome", f"--app={URL}"]]
    assert calls.opened == []


def test_a_tab_skips_the_app_browser(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_search(**_kw: object) -> tuple[str, str]:
        raise AssertionError("the app browser is not looked for")

    monkeypatch.setattr(launch, "app_browser", no_search)
    assert launch.open_wizard(URL, window=False) == "opened in your browser"
    assert calls.started == []
    assert calls.opened == [URL]


def test_no_app_browser_falls_back_to_the_default_one(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launch, "app_browser", lambda **_kw: None)
    assert launch.open_wizard(URL) == "opened in your browser"
    assert calls.started == []
    assert calls.opened == [URL]


def test_a_browser_that_fails_to_start_falls_back(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(argv: list[str]) -> None:
        raise OSError("exec format error")

    monkeypatch.setattr(launch, "_start_detached", broken)
    assert launch.open_wizard(URL) == "opened in your browser"
    assert calls.opened == [URL]


def test_no_display_opens_nothing(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launch, "has_display", lambda **_kw: False)
    assert launch.open_wizard(URL) is None
    assert launch.open_wizard(URL, window=False) is None
    assert calls.started == [] and calls.opened == []


def test_a_default_browser_that_does_not_open_is_reported(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(launch, "app_browser", lambda **_kw: None)
    monkeypatch.setattr(webbrowser, "open", lambda *_a, **_kw: False)
    assert launch.open_wizard(URL) is None


def test_a_webbrowser_error_is_reported_as_nothing_opened(
    calls: Calls, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*_a: object, **_kw: object) -> bool:
        raise webbrowser.Error("no runnable browser")

    monkeypatch.setattr(launch, "app_browser", lambda **_kw: None)
    monkeypatch.setattr(webbrowser, "open", failing)
    assert launch.open_wizard(URL) is None
