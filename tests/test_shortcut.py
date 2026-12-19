"""``super-processor shortcut``: the menu entry, the .command file and the
Windows links, plus the CLI around them.

Nothing is written outside ``tmp_path`` and PowerShell never runs: the
Windows branch is checked through a stand-in :func:`subprocess.run`.
"""

from __future__ import annotations

import base64
import shlex
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from super_processor import cli, shortcut
from super_processor.shortcut import ShortcutError

# -- desktop entry quoting -------------------------------------------------------


@pytest.mark.parametrize(
    ("arg", "expected"),
    [
        ("plain", '"plain"'),
        ("/home/me/My Videos/py", '"/home/me/My Videos/py"'),
        ("/home/me/Dự án/py", '"/home/me/Dự án/py"'),
        # Each of " ` $ \ takes a backslash inside the quotes; the string-value
        # escape then doubles every backslash.
        ('a"b', '"a\\\\"b"'),
        ("a$b", '"a\\\\$b"'),
        ("a`b", '"a\\\\`b"'),
        ("a\\b", '"a\\\\\\\\b"'),
        # % starts a field code, so it is doubled.
        ("50%", '"50%%"'),
        ("%f", '"%%f"'),
    ],
)
def test_exec_arg_quotes_as_the_spec_asks(arg: str, expected: str) -> None:
    assert shortcut._exec_arg(arg) == expected


def _unquote_exec(value: str) -> list[str]:
    """Read an Exec value back the way a desktop reads it."""
    # The string-value level: \\ is one backslash.
    text = value.replace("\\\\", "\x00").replace("\x00", "\\")
    args: list[str] = []
    i = 0
    while i < len(text):
        if text[i] == " ":
            i += 1
            continue
        assert text[i] == '"', text
        i += 1
        out = []
        while text[i] != '"':
            if text[i] == "\\":
                assert text[i + 1] in '"`$\\'
                i += 1
            out.append(text[i])
            i += 1
        i += 1
        args.append("".join(out).replace("%%", "%"))
    return args


# Desktop entries are made only on Linux, where paths use "/"; on Windows
# the workdir and Python paths would have backslashes the expectations lack.
_POSIX_PATHS = pytest.mark.skipif(
    sys.platform == "win32", reason="Linux desktop entries hold POSIX paths"
)


@_POSIX_PATHS
def test_desktop_entry_round_trips_awkward_paths() -> None:
    argv = ['/opt/Dự án/a "b" $HOME `x` \\y 100%/python', "-m", "super_processor"]
    workdir = Path("/home/me/Dự án/a\\b")
    entry = shortcut.desktop_entry(argv, workdir)
    lines = dict(line.split("=", 1) for line in entry.splitlines()[1:])
    assert _unquote_exec(lines["Exec"]) == argv
    assert lines["Path"] == "/home/me/Dự án/a\\\\b"
    assert lines["Terminal"] == "true"
    assert entry.startswith("[Desktop Entry]\n")


@pytest.mark.parametrize("bad", ["/a\nb", "/a\rb", "/a\tb"])
def test_a_control_character_in_a_path_is_refused(bad: str) -> None:
    with pytest.raises(ShortcutError):
        shortcut._exec_arg(bad)
    with pytest.raises(ShortcutError):
        shortcut.desktop_entry(["/usr/bin/python"], Path(bad))
    with pytest.raises(ShortcutError):
        shortcut.desktop_entry([bad], Path("/tmp"))


# -- Linux -----------------------------------------------------------------------


@_POSIX_PATHS
def test_linux_create_and_remove(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = tmp_path / "data"
    monkeypatch.setenv("XDG_DATA_HOME", str(data))
    workdir = tmp_path / "Dự án work"
    workdir.mkdir()
    made = shortcut.create(workdir, platform="linux")
    path = data / "applications" / "super-processor.desktop"
    assert made == [path]
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o644
    text = path.read_text(encoding="utf-8")
    assert f"Exec={shortcut._exec_arg(sys.executable)} " in text
    assert '"-m" "super_processor" "review"' in text
    assert f"Path={workdir.resolve()}\n" in text
    assert "Terminal=true\n" in text
    # No temp file is left beside it.
    assert [p.name for p in path.parent.iterdir()] == [path.name]

    assert shortcut.remove(platform="linux") == [path]
    assert not path.exists()
    assert shortcut.remove(platform="linux") == []


def test_applications_dir_without_xdg_data_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    assert shortcut.applications_dir({}) == tmp_path / ".local/share/applications"
    assert (
        shortcut.applications_dir({"XDG_DATA_HOME": "  "})
        == tmp_path / ".local/share/applications"
    )


# -- macOS -----------------------------------------------------------------------


def test_macos_command_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    workdir = tmp_path / "John's videos"
    workdir.mkdir()
    made = shortcut.create(workdir, platform="darwin")
    path = tmp_path / "Desktop" / "Super Processor.command"
    assert made == [path]
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o755
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "#!/bin/sh"
    quoted = str(workdir.resolve()).replace("'", "'\\''")
    assert lines[1] == f"cd '{quoted}' || exit 1"
    # A POSIX shell reads both lines back to the same words.
    assert shlex.split(lines[1]) == ["cd", str(workdir.resolve()), "||", "exit", "1"]
    assert shlex.split(lines[2]) == ["exec", *shortcut.launch_argv()]

    assert shortcut.remove(platform="darwin") == [path]
    assert shortcut.remove(platform="darwin") == []


# -- Windows ---------------------------------------------------------------------


class FakeRun:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.argv: list[str] = []
        self.env: dict[str, str] = {}
        self.kwargs: dict[str, Any] = {}

    def __call__(self, argv: list[str], **kwargs: Any) -> Any:
        self.argv = argv
        self.env = kwargs["env"]
        self.kwargs = kwargs
        assert kwargs.get("shell") is not True
        return subprocess.CompletedProcess(
            argv, self.returncode, stdout=self.stdout, stderr=self.stderr
        )


POWERSHELL = "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe"


def _script(fake: FakeRun) -> str:
    """The script PowerShell was given, decoded from -EncodedCommand."""
    assert fake.argv[-2] == "-EncodedCommand"
    assert "-Command" not in fake.argv
    return base64.b64decode(fake.argv[-1], validate=True).decode("utf-16-le")


def _check_run(fake: FakeRun) -> str:
    assert fake.argv[0] == POWERSHELL
    assert "-NoProfile" in fake.argv and "-NonInteractive" in fake.argv
    assert fake.kwargs["encoding"] == "utf-8"
    assert fake.kwargs["errors"] == "replace"
    assert "text" not in fake.kwargs
    script = _script(fake)
    first = [line for line in script.splitlines() if line.strip()][:2]
    assert any("[Console]::OutputEncoding" in line for line in first)
    assert "UTF8" in script
    return script


def test_windows_create_passes_paths_only_in_the_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SYSTEMROOT", "C:\\Windows")
    fake = FakeRun(stdout="C:\\Users\\Dự án\\Super Processor.lnk\r\n\r\nD:\\x.lnk\n")
    monkeypatch.setattr("super_processor.shortcut.subprocess.run", fake)
    workdir = tmp_path / "it's $here"
    workdir.mkdir()
    made = shortcut.create(workdir, platform="win32")
    assert made == [
        Path("C:\\Users\\Dự án\\Super Processor.lnk"),
        Path("D:\\x.lnk"),
    ]
    script = _check_run(fake)
    assert fake.env["SP_TARGET"] == sys.executable
    assert fake.env["SP_ARGS"] == "-m super_processor review"
    assert fake.env["SP_WORKDIR"] == str(workdir.resolve())
    assert fake.env["SP_NAME"] == "Super Processor"
    for value in (str(workdir), str(workdir.resolve()), sys.executable):
        assert value not in script
        assert all(value not in arg for arg in fake.argv)
    assert "$env:SP_WORKDIR" in script


def test_windows_remove(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SYSTEMROOT", "C:\\Windows")
    fake = FakeRun(stdout="C:\\a.lnk\n")
    monkeypatch.setattr("super_processor.shortcut.subprocess.run", fake)
    assert shortcut.remove(platform="win32") == [Path("C:\\a.lnk")]
    script = _check_run(fake)
    assert fake.env["SP_NAME"] == "Super Processor"
    assert "Remove-Item" in script
    assert "$env:SP_NAME" in script


def test_windows_failure_reports_the_last_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SYSTEMROOT", "C:\\Windows")
    fake = FakeRun(returncode=1, stdout="ignored\n", stderr="first\nAccess denied\n")
    monkeypatch.setattr("super_processor.shortcut.subprocess.run", fake)
    with pytest.raises(ShortcutError, match="Access denied$"):
        shortcut.create(tmp_path, platform="win32")
    silent = FakeRun(returncode=5)
    monkeypatch.setattr("super_processor.shortcut.subprocess.run", silent)
    with pytest.raises(ShortcutError, match="exit 5"):
        shortcut.create(tmp_path, platform="win32")


def test_windows_powershell_that_cannot_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(*_a: object, **_kw: object) -> Any:
        raise FileNotFoundError("powershell.exe")

    monkeypatch.setattr("super_processor.shortcut.subprocess.run", missing)
    with pytest.raises(ShortcutError, match="PowerShell did not run"):
        shortcut.remove(platform="win32")


# -- CLI -------------------------------------------------------------------------


def test_cli_shortcut_makes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    seen: list[Path] = []

    def fake_create(workdir: Path, **_kw: object) -> list[Path]:
        seen.append(workdir)
        return [tmp_path / "a.desktop"]

    monkeypatch.setattr(shortcut, "create", fake_create)
    assert cli.main(["shortcut"]) == 0
    out = capsys.readouterr().out
    assert f"made {tmp_path / 'a.desktop'}" in out
    assert "keep this folder" in out
    assert seen == [Path.cwd()]


def test_cli_shortcut_remove(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(shortcut, "remove", lambda **_kw: [Path("/x/a.desktop")])
    assert cli.main(["shortcut", "--remove"]) == 0
    assert f"removed {Path('/x/a.desktop')}" in capsys.readouterr().out
    monkeypatch.setattr(shortcut, "remove", lambda **_kw: [])
    assert cli.main(["shortcut", "--remove"]) == 0
    assert "there was no shortcut to remove" in capsys.readouterr().out


@pytest.mark.parametrize("argv", [["shortcut"], ["shortcut", "--remove"]])
def test_cli_shortcut_error(
    argv: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(tmp_path)

    def broken(*_a: object, **_kw: object) -> list[Path]:
        raise ShortcutError("PowerShell could not make the shortcut: nope")

    monkeypatch.setattr(shortcut, "create", broken)
    monkeypatch.setattr(shortcut, "remove", broken)
    assert cli.main(argv) == 1
    captured = capsys.readouterr()
    assert "error: PowerShell could not make the shortcut: nope" in captured.err
    assert "made" not in captured.out


def test_review_parses_the_browser_flags() -> None:
    parser = cli.build_parser()
    plain = parser.parse_args(["review"])
    assert plain.no_browser is False and plain.tab is False
    args = parser.parse_args(["review", "--no-browser", "--tab"])
    assert args.no_browser is True and args.tab is True
    assert parser.parse_args(["shortcut"]).remove is False
    assert parser.parse_args(["shortcut", "--remove"]).remove is True
