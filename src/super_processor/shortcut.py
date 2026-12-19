"""``super-processor shortcut``: an icon that starts the wizard.

Someone who installed with pip would otherwise open a terminal, go to the
folder, activate its environment and type a command each time. The shortcut
runs this environment's own Python (``python -m super_processor review``)
directly, so no environment needs activating. Its start folder is the folder
the command was run in, so the program finds the same files (``.dogfood``)
as when it is started there by hand.

The wizard's terminal stays open, minimized on Windows: its messages are
there, and closing it stops Super Processor.

- Windows: "Super Processor" in the Start Menu and on the desktop, made
  through PowerShell (part of Windows), with the paths passed in environment
  variables, never pasted into the script.
- Linux: an entry in the applications menu (a ``.desktop`` file).
- macOS: ``Super Processor.command`` on the desktop.
"""

from __future__ import annotations

import base64
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path

from .tools import resolve_argv, windows_system_tool

NAME = "Super Processor"
COMMENT = "Restore old video, scene by scene"
DESKTOP_FILE = "super-processor.desktop"
COMMAND_FILE = f"{NAME}.command"


class ShortcutError(RuntimeError):
    """A shortcut could not be made or removed."""


def launch_argv() -> list[str]:
    """What the shortcut runs: this environment's Python, so no activation."""
    return [sys.executable, "-m", "super_processor", "review"]


# -- Linux --------------------------------------------------------------------


def applications_dir(environ: Mapping[str, str] | None = None) -> Path:
    env = os.environ if environ is None else environ
    data = env.get("XDG_DATA_HOME", "").strip()
    base = Path(data) if data else Path.home() / ".local" / "share"
    return base / "applications"


def _desktop_value(text: str) -> str:
    """``text`` as a desktop-entry string value (backslash escapes)."""
    if any(ch in text for ch in "\n\r\t"):
        raise ShortcutError(f"cannot put {text!r} in a shortcut")
    return text.replace("\\", "\\\\")


def _exec_arg(arg: str) -> str:
    """One argument of the ``Exec`` key, quoted as the desktop-entry spec
    asks: inside double quotes, ``"``, `````, ``$`` and ``\\`` take a
    backslash, and ``%`` is doubled (it starts field codes)."""
    quoted = "".join("\\" + ch if ch in '"`$\\' else ch for ch in arg)
    return _desktop_value('"' + quoted.replace("%", "%%") + '"')


def desktop_entry(argv: list[str], workdir: Path) -> str:
    return (
        "[Desktop Entry]\n"
        "Type=Application\n"
        f"Name={NAME}\n"
        f"Comment={COMMENT}\n"
        f"Exec={' '.join(_exec_arg(arg) for arg in argv)}\n"
        f"Path={_desktop_value(str(workdir))}\n"
        "Icon=video-x-generic\n"
        "Terminal=true\n"
        "Categories=AudioVideo;Video;\n"
    )


def _write_private(path: Path, text: str, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


# -- macOS ------------------------------------------------------------------


def _sh_quote(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def command_script(argv: list[str], workdir: Path) -> str:
    return (
        "#!/bin/sh\n"
        f"cd {_sh_quote(str(workdir))} || exit 1\n"
        f"exec {' '.join(_sh_quote(arg) for arg in argv)}\n"
    )


# -- Windows ------------------------------------------------------------------

# Run with -NoProfile, so nothing of the user's profile runs. Every path comes
# from an environment variable: a quote or $ in a folder name stays text.
_PS_CREATE = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$shell = New-Object -ComObject WScript.Shell
$folders = @(
  (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'),
  [Environment]::GetFolderPath('Desktop')
)
foreach ($folder in $folders) {
  if (-not $folder) { continue }
  $path = Join-Path $folder ($env:SP_NAME + '.lnk')
  $link = $shell.CreateShortcut($path)
  $link.TargetPath = $env:SP_TARGET
  $link.Arguments = $env:SP_ARGS
  $link.WorkingDirectory = $env:SP_WORKDIR
  $link.Description = $env:SP_COMMENT
  $link.WindowStyle = 7
  $link.Save()
  Write-Output $path
}
"""

_PS_REMOVE = r"""
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$folders = @(
  (Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'),
  [Environment]::GetFolderPath('Desktop')
)
foreach ($folder in $folders) {
  if (-not $folder) { continue }
  $path = Join-Path $folder ($env:SP_NAME + '.lnk')
  if (Test-Path -LiteralPath $path) {
    Remove-Item -LiteralPath $path
    Write-Output $path
  }
}
"""


def _windows_args(argv: list[str]) -> str:
    """The arguments after the program, for the shortcut's Arguments field."""
    return subprocess.list2cmdline(argv[1:])


def _powershell(script: str, extra_env: Mapping[str, str]) -> list[Path]:
    env = {**os.environ, **extra_env}
    argv = [
        windows_system_tool("WindowsPowerShell", "v1.0", "powershell.exe"),
        "-NoProfile",
        "-NonInteractive",
        "-ExecutionPolicy",
        "Bypass",
        # A multi-line script survives the command line only when encoded.
        "-EncodedCommand",
        base64.b64encode(script.encode("utf-16-le")).decode("ascii"),
    ]
    try:
        done = subprocess.run(  # noqa: S603 - Windows' own PowerShell
            resolve_argv(argv),
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ShortcutError(f"PowerShell did not run: {exc}") from exc
    if done.returncode != 0:
        detail = (done.stderr or done.stdout).strip().splitlines()
        raise ShortcutError(
            "PowerShell could not make the shortcut: "
            + (detail[-1] if detail else f"exit {done.returncode}")
        )
    return [Path(line.strip()) for line in done.stdout.splitlines() if line.strip()]


# -- both ways ---------------------------------------------------------------


def create(workdir: Path, *, platform: str | None = None) -> list[Path]:
    """Make the shortcut(s) for this system; returns where they are."""
    platform = sys.platform if platform is None else platform
    argv = launch_argv()
    workdir = workdir.resolve()
    if platform == "win32":
        return _powershell(
            _PS_CREATE,
            {
                "SP_NAME": NAME,
                "SP_COMMENT": COMMENT,
                "SP_TARGET": argv[0],
                "SP_ARGS": _windows_args(argv),
                "SP_WORKDIR": str(workdir),
            },
        )
    if platform == "darwin":
        path = Path.home() / "Desktop" / COMMAND_FILE
        _write_private(path, command_script(argv, workdir), 0o755)
        return [path]
    path = applications_dir() / DESKTOP_FILE
    _write_private(path, desktop_entry(argv, workdir), 0o644)
    return [path]


def remove(*, platform: str | None = None) -> list[Path]:
    """Remove the shortcut(s) made by :func:`create`; returns what was removed."""
    platform = sys.platform if platform is None else platform
    if platform == "win32":
        return _powershell(_PS_REMOVE, {"SP_NAME": NAME})
    path = (
        Path.home() / "Desktop" / COMMAND_FILE
        if platform == "darwin"
        else applications_dir() / DESKTOP_FILE
    )
    if path.is_file():
        path.unlink()
        return [path]
    return []
