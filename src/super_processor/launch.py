"""Open the wizard for the person who started it.

``super-processor review`` opens the page itself, so nobody has to copy an
address out of a terminal. When Chrome, Edge, Brave or Vivaldi is installed,
the page opens in an app window (their ``--app`` mode: no tabs and no address
bar), so it looks like a desktop program; Edge is on every Windows 10 and 11
PC. Otherwise it opens in the default browser.

The browser gets the address as a command-line argument, which other users
of the machine can read in the process list, so the address carries a
one-time code (:class:`.review.OpenCodes`), not the run's token. A file to
forward from would avoid that, but browsers installed as Snaps or Flatpaks
cannot read files in hidden folders or /tmp.
"""

from __future__ import annotations

import os
import subprocess
import sys
import webbrowser
from collections.abc import Callable, Mapping

from .tools import find_tool, resolve_argv

_LINUX_BROWSERS = (
    ("google-chrome", "Chrome"),
    ("google-chrome-stable", "Chrome"),
    ("chromium", "Chromium"),
    ("chromium-browser", "Chromium"),
    ("microsoft-edge", "Edge"),
    ("microsoft-edge-stable", "Edge"),
    ("brave-browser", "Brave"),
    ("brave", "Brave"),
    ("brave-origin", "Brave"),
    ("vivaldi", "Vivaldi"),
    ("vivaldi-stable", "Vivaldi"),
)
_WINDOWS_BROWSERS = (
    (("Google", "Chrome", "Application", "chrome.exe"), "Chrome"),
    (("Microsoft", "Edge", "Application", "msedge.exe"), "Edge"),
    (("BraveSoftware", "Brave-Browser", "Application", "brave.exe"), "Brave"),
)
_MAC_BROWSERS = (
    ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "Chrome"),
    ("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge", "Edge"),
    ("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser", "Brave"),
)


def app_browser(
    *,
    platform: str | None = None,
    environ: Mapping[str, str] | None = None,
    which: Callable[[str], str | None] = find_tool,
    is_file: Callable[[str], bool] = os.path.isfile,
) -> tuple[str, str] | None:
    """A browser that can open an app window, as (program, name), or None."""
    platform = sys.platform if platform is None else platform
    env = os.environ if environ is None else environ
    if platform == "win32":
        roots = [
            env.get(name, "")
            for name in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA")
        ]
        for parts, name in _WINDOWS_BROWSERS:
            for root in roots:
                if root:
                    candidate = "\\".join((root.rstrip("\\"), *parts))
                    if is_file(candidate):
                        return candidate, name
        return None
    if platform == "darwin":
        for program, name in _MAC_BROWSERS:
            if is_file(program):
                return program, name
        return None
    for command, name in _LINUX_BROWSERS:
        found = which(command)
        if found:
            return found, name
    return None


def has_display(
    *, platform: str | None = None, environ: Mapping[str, str] | None = None
) -> bool:
    """False when no one is at this machine's screen to see a window.

    Over SSH a window would open on the remote machine's own screen, for
    whoever sits there, and on a Linux machine with no desktop
    :mod:`webbrowser` could start a text browser in the wizard's terminal.
    """
    platform = sys.platform if platform is None else platform
    env = os.environ if environ is None else environ
    if env.get("SSH_CONNECTION") or env.get("SSH_TTY"):
        return False
    if platform in {"win32", "darwin"}:
        return True
    return bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"))


def _start_detached(argv: list[str]) -> None:
    """Start the browser without tying it to this terminal or process."""
    quiet = subprocess.DEVNULL
    if sys.platform == "win32":
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0
        )
        subprocess.Popen(  # noqa: S603 - a found browser, no shell
            resolve_argv(argv),
            stdin=quiet,
            stdout=quiet,
            stderr=quiet,
            creationflags=flags,
        )
    else:
        subprocess.Popen(  # noqa: S603 - a found browser, no shell
            resolve_argv(argv),
            stdin=quiet,
            stdout=quiet,
            stderr=quiet,
            start_new_session=True,
        )


def open_wizard(url: str, *, window: bool = True) -> str | None:
    """Open ``url`` (a one-time address) for the user; say how, or None if
    nothing was opened. With ``window`` (the default) an app window is tried
    first."""
    if not has_display():
        return None
    if window:
        found = app_browser()
        if found is not None:
            program, name = found
            try:
                _start_detached([program, f"--app={url}"])
            except OSError:
                pass
            else:
                return f"opened in a {name} window"
    try:
        opened = webbrowser.open(url)
    except webbrowser.Error:
        opened = False
    return "opened in your browser" if opened else None
