"""The original video the Result plays beside the restored one."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
from wizard_client import get

from super_processor import original
from super_processor.original import Original, find_original
from super_processor.probe import ProbeError
from super_processor.review import WizardServer
from super_processor.segment_loop import GEMINI_COPY_NAME
from super_processor.wizard import WizardController, _original_view

TOKEN = "test-token"
_H264: dict[str, Any] = {
    "codec_type": "video",
    "codec_name": "h264",
    "pix_fmt": "yuv420p",
    "start_time": "0.000000",
}


def _probe(
    format_name: str = "mov,mp4,m4a,3gp,3g2,mj2", **video: Any
) -> dict[str, Any]:
    return {
        "format": {"format_name": format_name},
        "streams": [{"codec_type": "audio"}, {**_H264, **video}],
    }


@pytest.fixture
def job(tmp_path: Path) -> tuple[Path, Path]:
    original._plays_in_browsers.cache_clear()
    job_dir = tmp_path / "job"
    job_dir.mkdir()
    (job_dir / GEMINI_COPY_NAME).write_bytes(b"small copy")
    source = tmp_path / "film.mp4"
    source.write_bytes(b"the source")
    return job_dir, source


@pytest.mark.parametrize(
    ("probe", "plays"),
    [
        (_probe(), True),
        (_probe(pix_fmt="yuvj420p"), True),
        (_probe(start_time=None), True),
        (_probe("matroska,webm"), False),
        (_probe("avi", codec_name="mpeg4"), False),
        (_probe(codec_name="hevc"), False),
        (_probe(pix_fmt="yuv420p10le"), False),
        (_probe(pix_fmt="yuv422p"), False),
        # It would run out of step with the result, which starts at 0.
        (_probe(start_time="0.080000"), False),
        (_probe(start_time="N/A"), False),
        ({"format": {"format_name": "mov,mp4"}, "streams": []}, False),
        ({}, False),
    ],
)
def test_only_a_source_every_browser_plays_is_played_itself(
    job: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    probe: dict[str, Any],
    plays: bool,
) -> None:
    job_dir, source = job
    monkeypatch.setattr(original, "run_ffprobe_json", lambda _source: probe)
    copy = job_dir / GEMINI_COPY_NAME
    wanted = Original(source, False) if plays else Original(copy, True)
    assert find_original(job_dir, source) == wanted


def test_the_source_is_probed_once_until_it_changes(
    job: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    job_dir, source = job
    probed: list[Path] = []

    def probe(path: Path) -> dict[str, Any]:
        probed.append(path)
        return _probe()

    monkeypatch.setattr(original, "run_ffprobe_json", probe)
    for _ in range(3):
        find_original(job_dir, source)
    assert len(probed) == 1
    source.write_bytes(b"another, longer source")
    find_original(job_dir, source)
    assert len(probed) == 2


def test_a_source_that_is_gone_or_unreadable_leaves_the_copy(
    job: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    job_dir, source = job

    def broken(_source: Path) -> dict[str, Any]:
        raise ProbeError("ffprobe exited 1")

    monkeypatch.setattr(original, "run_ffprobe_json", broken)
    copy = Original(job_dir / GEMINI_COPY_NAME, True)
    assert find_original(job_dir, source) == copy
    source.unlink()
    assert find_original(job_dir, source) == copy
    copy.path.unlink()
    assert find_original(job_dir, source) is None
    assert _original_view(job_dir, source) is None


def test_a_copy_that_points_out_of_the_job_is_not_played(
    job: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    job_dir, source = job
    monkeypatch.setattr(original, "run_ffprobe_json", lambda _source: {})
    secret = tmp_path / "secret.mp4"
    secret.write_bytes(b"secret")
    copy = job_dir / GEMINI_COPY_NAME
    copy.unlink()
    try:
        copy.symlink_to(secret)
    except OSError:
        pytest.skip("symlinks need a privilege here")
    assert find_original(job_dir, source) is None


def test_the_route_serves_the_jobs_own_original(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original._plays_in_browsers.cache_clear()
    playable = True
    monkeypatch.setattr(
        original,
        "run_ffprobe_json",
        lambda _source: _probe() if playable else _probe("avi"),
    )
    controller = WizardController(tmp_path / "jobs")
    source = tmp_path / "film.mp4"
    source.write_bytes(b"the source")
    job_id = controller.store.create(source).job_id
    job_dir = controller.store.job_dir(job_id)
    (job_dir / GEMINI_COPY_NAME).write_bytes(b"small copy")
    server = WizardServer(controller.jobs_dir, controller=controller, token=TOKEN)
    base = server.start()
    try:
        view = _original_view(job_dir, source)
        assert view is not None and view["small_copy"] is False
        assert view["url"].startswith(f"/jobs/{job_id}/original.mp4?v=")
        with get(base + view["url"], TOKEN) as response:
            assert response.headers.get_content_type() == "video/mp4"
            assert response.read() == b"the source"

        playable = False
        stat = source.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 10**9))
        copied = _original_view(job_dir, source)
        assert copied is not None and copied["small_copy"] is True
        assert copied["url"] != view["url"]
        with get(base + copied["url"], TOKEN) as response:
            assert response.read() == b"small copy"
    finally:
        server.stop()
