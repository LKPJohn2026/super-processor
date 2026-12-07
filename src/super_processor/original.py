"""The original video the Result plays beside the restored one.

The source file itself when a browser can play it, so the comparison is at
the original's own quality. Otherwise the small copy made for Gemini
(:func:`super_processor.segment_loop.make_gemini_copy`): H.264 with the
source's frames and frame rate, so it stays in step, but up to 960 px and
compressed harder, which the page says.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from .jobs import JobError
from .probe import run_ffprobe_json
from .segment_loop import GEMINI_COPY_NAME

# 8-bit 4:2:0 H.264 in MP4/MOV: what every browser decodes. 10-bit, 4:2:2,
# HEVC and the rest depend on the browser and the system.
_PLAYABLE_PIXELS = frozenset({"yuv420p", "yuvj420p"})
# The restored video starts at 0. A source that starts later than this would
# play out of step with it; the copy starts at 0 too.
_MAX_START_S = 0.001


@dataclass(frozen=True, slots=True)
class Original:
    """The file to play as the original, and whether it is the small copy."""

    path: Path
    small_copy: bool


def find_original(job_dir: Path, source: Path) -> Original | None:
    """The original to play for a job, or ``None`` when there is none left."""
    try:
        stat = source.stat()
        if source.is_file() and _plays_in_browsers(
            source, (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        ):
            return Original(source, small_copy=False)
    except OSError:
        pass  # moved or unplugged since: the job's own copy is still here
    copy = job_dir / GEMINI_COPY_NAME
    if copy.is_file() and not copy.is_symlink():
        return Original(copy, small_copy=True)
    return None


@lru_cache(maxsize=32)
def _plays_in_browsers(source: Path, _identity: tuple[int, int, int, int]) -> bool:
    """Whether any browser can play ``source`` in step with the result.

    Cached by the file's identity: the page asks for the state, and the
    player for ranges of the file, many times over.
    """
    try:
        return _playable(run_ffprobe_json(source))
    except JobError:
        return False


def _playable(probe: dict[str, Any]) -> bool:
    readers = str((probe.get("format") or {}).get("format_name") or "").split(",")
    video = next(
        (s for s in probe.get("streams") or [] if s.get("codec_type") == "video"), None
    )
    if video is None or "mp4" not in readers:
        return False
    try:
        start = float(video.get("start_time") or 0.0)
    except ValueError:
        return False
    return (
        video.get("codec_name") == "h264"
        and video.get("pix_fmt") in _PLAYABLE_PIXELS
        and abs(start) <= _MAX_START_S
    )
