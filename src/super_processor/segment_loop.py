"""Segment loop: Gemini cuts the video into segments the editor approves.

Gemini watches an audio-free copy of the video (at most 960 pixels on its
long edge) uploaded through its File API and sampled at 1 fps; see
:func:`make_gemini_copy`. FFmpeg also saves a grid of small stills, about
one a second and never more than :data:`MAX_STILLS`, always including the
first and the last frame: the Segments screen shows them, and Gemini cuts
from them when the upload cannot be used. The editor approves the segments
before anything is planned.
"""

from __future__ import annotations

import json
import math
import re
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .atomic_io import read_text_retrying, unlink_quietly, write_text_atomic
from .cancel import stop_process
from .colour import read_colour
from .segments import SEGMENTS_FILE_NAME, STILLS_DIR_NAME, WIZARD_SEGMENTS_KIND
from .shots import (
    CONTENTS,
    Shot,
    ShotError,
    ShotList,
    extract_still,
    measure_range,
    shot_still,
)
from .textline import one_line
from .tools import FILE_INPUT, NO_METADATA, resolve_argv

MAX_STILLS = 120
STILLS_PER_S = 1.0
# Seeking to the exact duration finds no frame; the last still is taken this
# far before the end.
END_MARGIN_S = 0.1
# segments.json is shared with the older segment review, which writes
# schema 1 without a kind. Each side refuses the other's file.
SEGMENT_LIST_SCHEMA_VERSION = 2
SEGMENT_LIST_KIND = WIZARD_SEGMENTS_KIND
# The copy Gemini watches: no audio, at most this long edge. Gemini samples
# 1 frame a second and reads each at about 768 pixels, so a larger copy only
# makes the upload slower.
GEMINI_COPY_NAME = "gemini_upload.mp4"
GEMINI_COPY_LONG_EDGE = 960


def sample_times(
    duration_s: float, *, per_s: float = STILLS_PER_S, cap: int = MAX_STILLS
) -> list[float]:
    """Evenly spaced still times from the first frame to the last.

    About ``per_s`` stills a second; a long clip keeps the even spacing and
    stops at ``cap`` stills. Times are rounded to the millisecond, which is
    also how the still files are named.
    """
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("the video has no duration to sample")
    if per_s <= 0 or cap < 2:
        raise ValueError("sampling needs a positive rate and room for two stills")
    last = max(0.0, duration_s - END_MARGIN_S)
    if last == 0.0:
        return [0.0]
    # Round up so stills are never further apart than 1 / per_s.
    count = min(cap, math.ceil(last * per_s) + 1)
    times = [round(last * i / (count - 1), 3) for i in range(count)]
    return sorted(set(times))


class SegmentLoopError(RuntimeError):
    """Raised when the segment loop cannot sample or keep its segments."""


@dataclass(frozen=True, slots=True)
class SegmentStill:
    """One sampled still: its source time and its path inside the job."""

    t_s: float
    path: str


_STILL_NAME = re.compile(r"t_(\d{8})\.jpg")


def load_segment_stills(job_dir: Path) -> list[SegmentStill]:
    """The sampled stills already in the job, in time order."""
    folder = job_dir / STILLS_DIR_NAME
    if folder.is_symlink() or not folder.is_dir():
        return []
    stills: list[SegmentStill] = []
    for path in folder.iterdir():
        found = _STILL_NAME.fullmatch(path.name)
        if found and path.is_file() and not path.is_symlink():
            stills.append(
                SegmentStill(
                    t_s=int(found.group(1)) / 1000,
                    path=f"{STILLS_DIR_NAME}/{path.name}",
                )
            )
    return sorted(stills, key=lambda still: still.t_s)


def still_name(t_s: float) -> str:
    """File name for a still at ``t_s``; the time is in the name, in ms."""
    return f"t_{round(t_s * 1000):08d}.jpg"


def extract_segment_stills(
    source: Path,
    job_dir: Path,
    times: list[float],
    *,
    ffmpeg_bin: str = "ffmpeg",
    on_progress: Callable[[float], None] | None = None,
) -> list[SegmentStill]:
    """Save one still per time under ``job_dir`` and return them in order.

    Stills from an earlier sampling are removed first. Stills from the older
    segment review (``seg_NN.ppm``) share the folder and are left alone.
    ``on_progress`` gets the share of stills saved, 0 to 1.
    """
    folder = job_dir / STILLS_DIR_NAME
    if folder.is_symlink():
        raise SegmentLoopError(f"refusing {STILLS_DIR_NAME}: it is a symbolic link")
    folder.mkdir(parents=True, exist_ok=True)
    if not folder.resolve().is_relative_to(job_dir.resolve()):
        raise SegmentLoopError(f"{STILLS_DIR_NAME} is outside the job folder")
    for old in folder.glob("t_*.jpg"):
        old.unlink()
    stills: list[SegmentStill] = []
    for t_s in times:
        relative = f"{STILLS_DIR_NAME}/{still_name(t_s)}"
        try:
            extract_still(source, t_s, job_dir / relative, ffmpeg_bin=ffmpeg_bin)
        except ShotError as exc:
            raise SegmentLoopError(f"could not sample the video: {exc}") from exc
        stills.append(SegmentStill(t_s=t_s, path=relative))
        if on_progress is not None:
            on_progress(len(stills) / len(times))
    return stills


def gemini_copy_command(
    source: Path, dest: Path, *, ffmpeg_bin: str = "ffmpeg"
) -> list[str]:
    """The FFmpeg command for the copy Gemini watches (see make_gemini_copy).

    Only the first video stream goes in: no sound, subtitles, data or
    attachments, and none of the source's metadata or chapters (a phone
    video's GPS location, title, author, comments and creation time stay
    on this computer). It is labelled with the source's colours, because a
    player would guess others for an HD video made small.
    """
    colour = read_colour(source)
    edge = GEMINI_COPY_LONG_EDGE
    # Shrink only, keep the aspect ratio, and keep even dimensions.
    even = f"trunc(min({edge},%s)/2)*2"
    fit = f"scale='if(gte(iw,ih),{even % 'iw'},-2)':'if(gte(iw,ih),-2,{even % 'ih'})'"
    return [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-y",
        *FILE_INPUT,
        "-i",
        str(source),
        "-map",
        "0:v:0",
        "-an",
        "-sn",
        "-dn",
        *NO_METADATA,
        "-vf",
        ",".join(
            part
            for part in (colour.prepare, fit, "format=yuv420p", colour.label)
            if part
        ),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "28",
        "-movflags",
        "+faststart",
        "-progress",
        "pipe:1",
        str(dest),
    ]


def make_gemini_copy(
    source: Path,
    job_dir: Path,
    duration_s: float,
    *,
    ffmpeg_bin: str = "ffmpeg",
    on_progress: Callable[[float], None] | None = None,
) -> Path:
    """Write the audio-free, small copy of ``source`` that Gemini watches.

    The frame rate is kept: Gemini picks its own frames at 1 fps.
    ``on_progress`` gets the share of the video encoded, 0 to 1.
    """
    out = job_dir / GEMINI_COPY_NAME
    tmp = out.with_suffix(".part.mp4")
    command = gemini_copy_command(source, tmp, ffmpeg_bin=ffmpeg_bin)
    # Errors go to a file, not a pipe: a damaged source can print more than
    # a pipe holds, and ffmpeg would then stall while we read its progress.
    try:
        with (
            tempfile.TemporaryFile(mode="w+") as err,
            subprocess.Popen(
                resolve_argv(command),
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
            ) as proc,
        ):
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    key, _, value = line.strip().partition("=")
                    if key == "out_time_us" and on_progress and duration_s > 0:
                        try:
                            done = int(value) / 1e6 / duration_s
                        except ValueError:
                            continue
                        on_progress(min(1.0, max(0.0, done)))
                proc.wait()
            except BaseException:
                # A stop (the wizard raises Cancelled from ``on_progress``)
                # ends ffmpeg now, not when the copy is done, and throws the
                # half-written copy away. The last finished copy stays.
                stop_process(proc)
                unlink_quietly(tmp)
                raise
            err.seek(0)
            errors = err.read()
    except OSError as exc:
        raise SegmentLoopError(f"could not make the copy for Gemini: {exc}") from exc
    if proc.returncode != 0:
        tmp.unlink(missing_ok=True)
        last = errors.strip().splitlines()[-1:] or ["ffmpeg failed"]
        raise SegmentLoopError(f"could not make the copy for Gemini: {last[0]}")
    tmp.replace(out)
    return out


# Text kept from a saved list, the same caps a fresh proposal gets: a label
# of a few words, Gemini's reason, the editor's note, and an error line.
MAX_LABEL_LEN = 80
MAX_REASON_LEN = 240
MAX_NOTE_LEN = 500
MAX_ERROR_LEN = 500


@dataclass(frozen=True, slots=True)
class LoopSegment:
    """One span of the video that is planned and previewed on its own."""

    start_s: float
    end_s: float
    label: str = ""
    note: str = ""
    # Where restoration mistakes would be obvious (see :data:`.shots.CONTENTS`).
    contains: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        start, end = float(self.start_s), float(self.end_s)
        if not (math.isfinite(start) and math.isfinite(end)):
            raise SegmentLoopError("segment times must be finite")
        if start < 0 or end <= start:
            raise SegmentLoopError("segment end must be after its start")
        object.__setattr__(self, "start_s", start)
        object.__setattr__(self, "end_s", end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_s": self.start_s,
            "end_s": self.end_s,
            "label": self.label,
            "note": self.note,
            "contains": list(self.contains),
        }

    @classmethod
    def from_dict(cls, data: Any) -> LoopSegment:
        if not isinstance(data, dict):
            raise SegmentLoopError("each segment must be an object")
        start: Any = data.get("start_s")
        end: Any = data.get("end_s")
        if isinstance(start, bool) or isinstance(end, bool):
            raise SegmentLoopError("a segment is missing start_s or end_s")
        try:
            return cls(
                start_s=float(start),
                end_s=float(end),
                label=one_line(data.get("label"), MAX_LABEL_LEN),
                note=one_line(data.get("note"), MAX_REASON_LEN),
                contains=_contents(data.get("contains")),
            )
        except (TypeError, ValueError, OverflowError) as exc:
            raise SegmentLoopError("a segment is missing start_s or end_s") from exc


@dataclass(slots=True)
class SegmentList:
    """The proposed segments, and whether the editor approved them."""

    segments: list[LoopSegment] = field(default_factory=list)
    approved: bool = False
    error: str | None = None
    # The editor's reason for sending the last proposal back.
    note: str = ""
    # The output scale Gemini chose while watching the whole video, and why;
    # None when it gave none (the plan then starts at 2x).
    scale: int | None = None
    scale_reason: str = ""
    # Goes up by one each time the list itself changes (a new proposal or an
    # edit by hand), so a page that shows an older list cannot change this one.
    revision: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SEGMENT_LIST_SCHEMA_VERSION,
            "kind": SEGMENT_LIST_KIND,
            "revision": self.revision,
            "approved": self.approved,
            "error": self.error,
            "note": self.note,
            "scale": self.scale,
            "scale_reason": self.scale_reason,
            "segments": [segment.to_dict() for segment in self.segments],
        }

    @classmethod
    def from_dict(cls, data: Any) -> SegmentList:
        if not isinstance(data, dict) or data.get("kind") != SEGMENT_LIST_KIND:
            raise SegmentLoopError(
                f"{SEGMENTS_FILE_NAME} belongs to the older segment review; "
                "pick the file again in the wizard"
            )
        raw = data.get("segments")
        if not isinstance(raw, list):
            raise SegmentLoopError("the segment list is missing")
        error = data.get("error")
        scale = data.get("scale")
        # Lists saved while 4x existed may name it, with Gemini's reason for
        # 4x; both are dropped, so the plan's default 2x applies.
        chosen = (
            isinstance(scale, int) and not isinstance(scale, bool) and scale in (1, 2)
        )
        raw_revision = data.get("revision")
        # Lists saved before revisions existed start at 0.
        revision = (
            raw_revision
            if isinstance(raw_revision, int)
            and not isinstance(raw_revision, bool)
            and raw_revision >= 0
            else 0
        )
        return cls(
            segments=[LoopSegment.from_dict(item) for item in raw],
            approved=data.get("approved") is True,
            error=one_line(error, MAX_ERROR_LEN) if isinstance(error, str) else None,
            note=one_line(data.get("note"), MAX_NOTE_LEN),
            scale=scale if chosen else None,
            scale_reason=one_line(data.get("scale_reason"), MAX_REASON_LEN)
            if chosen
            else "",
            revision=revision,
        )


def save_segment_list(job_dir: Path, segments: SegmentList) -> Path:
    """Write ``segments.json`` atomically."""
    path = job_dir / SEGMENTS_FILE_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    return write_text_atomic(path, json.dumps(segments.to_dict(), indent=2) + "\n")


def load_segment_list(job_dir: Path) -> SegmentList | None:
    """Read ``segments.json``, or ``None`` when there is none yet."""
    path = job_dir / SEGMENTS_FILE_NAME
    if not path.is_file():
        return None
    try:
        data = json.loads(read_text_retrying(path))
    except RecursionError as exc:
        raise SegmentLoopError(
            f"cannot read {SEGMENTS_FILE_NAME}: nested too deep"
        ) from exc
    except (OSError, ValueError) as exc:
        # ValueError: bad JSON, or bytes that are not UTF-8.
        raise SegmentLoopError(f"cannot read {SEGMENTS_FILE_NAME}: {exc}") from exc
    return SegmentList.from_dict(data)


# Each segment is planned, previewed, and approved on its own, so fewer and
# longer segments mean less to review and fewer seams. Gemini is asked for
# this, and repair_coverage holds it whatever the reply.
MAX_LOOP_SEGMENTS = 10
MIN_LOOP_SEGMENT_S = 3.0


def _contents(raw: Any) -> tuple[str, ...]:
    """Known content names from a model reply, in order, without repeats."""
    if not isinstance(raw, list):
        return ()
    names = [str(item).strip().lower() for item in raw]
    return tuple(dict.fromkeys(name for name in names if name in CONTENTS))


_Span = tuple[float, float, str, tuple[str, ...]]


# Gemini is asked for at most MAX_LOOP_SEGMENTS; only this many of a longer
# reply are read, so repair_coverage's merging stays quick.
MAX_PROPOSED_SPANS = 100


def _proposed_spans(raw: list[dict[str, Any]], duration_s: float) -> list[_Span]:
    """Gemini's spans clamped to the clip, in start order; broken ones dropped."""
    spans: list[_Span] = []
    for item in raw[:MAX_PROPOSED_SPANS]:
        try:
            start = min(max(float(item["start_s"]), 0.0), duration_s)
            end = min(max(float(item["end_s"]), 0.0), duration_s)
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            continue
        label = one_line(item.get("label"), MAX_LABEL_LEN)
        spans.append((start, end, label, _contents(item.get("contains"))))
    return sorted(spans)


_Piece = tuple[float, float, str, tuple[str, ...]]


def _pieces(spans: list[_Span], duration_s: float) -> list[_Piece]:
    """Gemini's spans as pieces that cover the clip once, end to end.

    A gap is split down the middle; on an overlap the later span's start
    wins, since Gemini saw the change somewhere inside it. A span wholly
    inside an earlier one adds no cut.
    """
    cuts: list[float] = []
    names: list[tuple[str, tuple[str, ...]]] = [(spans[0][2], spans[0][3])]
    reach = spans[0][1]
    for start, end, label, contains in spans[1:]:
        if end <= reach:
            continue
        cut = (reach + start) / 2 if start > reach else start
        reach = end
        if cut >= duration_s:
            break
        if cut <= (cuts[-1] if cuts else 0.0):
            names[-1] = (label, contains)
            continue
        cuts.append(cut)
        names.append((label, contains))
    edges = [0.0, *cuts, duration_s]
    return [
        (start, end, label, contains)
        for start, end, (label, contains) in zip(
            edges[:-1], edges[1:], names, strict=True
        )
    ]


def _merge(first: _Piece, second: _Piece) -> _Piece:
    """Two neighbouring pieces as one: the longer one names it, both protect."""
    longer = first if first[1] - first[0] >= second[1] - second[0] else second
    contains = tuple(dict.fromkeys((*first[3], *second[3])))
    return (first[0], second[1], longer[2], contains)


def repair_coverage(raw: list[dict[str, Any]], duration_s: float) -> list[LoopSegment]:
    """Turn Gemini's proposal into segments covering 0 to the end exactly once.

    Each segment starts where the one before it ends; the first starts at 0
    and the last ends at ``duration_s``. There are at most
    :data:`MAX_LOOP_SEGMENTS`, and none is shorter than
    :data:`MIN_LOOP_SEGMENT_S` unless the whole clip is. While a rule is
    broken, the shortest segment is merged into its shorter neighbour; the
    merged segment keeps the longer one's label and what both contain, so
    faces and text stay protected.
    """
    if not math.isfinite(duration_s) or duration_s <= 0:
        raise SegmentLoopError("the video has no duration to segment")
    spans = _proposed_spans(raw, duration_s)
    if not spans:
        return [whole_video(duration_s)]
    pieces = _pieces(spans, duration_s)

    def length(index: int) -> float:
        return pieces[index][1] - pieces[index][0]

    while len(pieces) > 1:
        shortest = min(range(len(pieces)), key=length)
        if len(pieces) <= MAX_LOOP_SEGMENTS and length(shortest) >= MIN_LOOP_SEGMENT_S:
            break
        if shortest == 0:
            other = 1
        elif shortest == len(pieces) - 1:
            other = shortest - 1
        else:
            other = min(shortest - 1, shortest + 1, key=length)
        low, high = sorted((shortest, other))
        pieces[low : high + 1] = [_merge(pieces[low], pieces[high])]
    return [
        LoopSegment(round(start, 3), round(end, 3), label=label, contains=contains)
        for start, end, label, contains in pieces
    ]


def whole_video(duration_s: float) -> LoopSegment:
    """One segment for the whole clip, its end rounded like every other cut."""
    # A clip under half a millisecond would round to nothing; keep it as is.
    return LoopSegment(0.0, round(duration_s, 3) or duration_s, label="whole video")


# Edits by hand ------------------------------------------------------------
#
# The editor moves a cut, joins two neighbouring scenes, or splits one. Each
# edit is a pure function: it returns a new list and leaves the one it was
# given alone, and it refuses (SegmentLoopError) anything that would break
# the rules Gemini's proposals keep (see :func:`check_coverage`).


def check_coverage(segments: list[LoopSegment], duration_s: float) -> None:
    """Refuse segments that do not cover 0 to ``duration_s`` once, in order.

    The rules are the ones :func:`repair_coverage` holds Gemini to: at most
    :data:`MAX_LOOP_SEGMENTS` segments, each one starting where the one
    before it ends, the last ending at ``duration_s``, and none shorter than
    :data:`MIN_LOOP_SEGMENT_S` unless it is the only one. Times are compared
    to the millisecond, the precision they are saved at.
    """
    if not segments:
        raise SegmentLoopError("there must be at least one scene")
    if len(segments) > MAX_LOOP_SEGMENTS:
        raise SegmentLoopError(f"there can be at most {MAX_LOOP_SEGMENTS} scenes")
    reach = 0.0
    for segment in segments:
        if round(segment.start_s, 3) != round(reach, 3):
            raise SegmentLoopError("each scene must start where the one before ends")
        reach = segment.end_s
    if round(reach, 3) != round(duration_s, 3):
        raise SegmentLoopError("the last scene must end where the video ends")
    if len(segments) > 1 and any(
        round(segment.end_s - segment.start_s, 3) < MIN_LOOP_SEGMENT_S
        for segment in segments
    ):
        raise SegmentLoopError(
            f"each scene must be at least {MIN_LOOP_SEGMENT_S:g} seconds long"
        )


def rounded_segments(segments: list[LoopSegment]) -> list[LoopSegment]:
    """The same segments with their times rounded to the millisecond."""
    return [
        replace(
            segment, start_s=round(segment.start_s, 3), end_s=round(segment.end_s, 3)
        )
        for segment in segments
    ]


def _edit_time(at_s: float) -> float:
    at = float(at_s)
    if not math.isfinite(at):
        raise SegmentLoopError("the time must be a number of seconds")
    return round(at, 3)


def _checked(edited: list[LoopSegment], before: list[LoopSegment]) -> list[LoopSegment]:
    # An edit never moves the end of the video.
    check_coverage(edited, before[-1].end_s)
    return edited


def move_cut(segments: list[LoopSegment], index: int, at_s: float) -> list[LoopSegment]:
    """Move the cut between scene ``index`` and the next one to ``at_s``."""
    if not 0 <= index < len(segments) - 1:
        raise SegmentLoopError("there is no cut after that scene")
    at = _edit_time(at_s)
    pieces = rounded_segments(segments)
    first, second = pieces[index], pieces[index + 1]
    if not first.start_s < at < second.end_s:
        raise SegmentLoopError("a cut cannot move past the cuts on either side")
    pieces[index : index + 2] = [
        replace(first, end_s=at),
        replace(second, start_s=at),
    ]
    return _checked(pieces, segments)


def merge_segments(segments: list[LoopSegment], index: int) -> list[LoopSegment]:
    """Join scene ``index`` and the next one into one scene.

    The longer of the two names it and keeps its note; what either contains
    stays protected.
    """
    if not 0 <= index < len(segments) - 1:
        raise SegmentLoopError("there is no next scene to join that one with")
    pieces = rounded_segments(segments)
    first, second = pieces[index], pieces[index + 1]
    longer = (
        first
        if first.end_s - first.start_s >= second.end_s - second.start_s
        else second
    )
    pieces[index : index + 2] = [
        LoopSegment(
            first.start_s,
            second.end_s,
            label=longer.label,
            note=longer.note,
            contains=tuple(dict.fromkeys((*first.contains, *second.contains))),
        )
    ]
    return _checked(pieces, segments)


def split_segment(
    segments: list[LoopSegment], index: int, at_s: float
) -> list[LoopSegment]:
    """Cut scene ``index`` in two at ``at_s``; both halves keep what it had."""
    if not 0 <= index < len(segments):
        raise SegmentLoopError("there is no such scene")
    if len(segments) >= MAX_LOOP_SEGMENTS:
        raise SegmentLoopError(f"there can be at most {MAX_LOOP_SEGMENTS} scenes")
    at = _edit_time(at_s)
    pieces = rounded_segments(segments)
    whole = pieces[index]
    if not whole.start_s < at < whole.end_s:
        raise SegmentLoopError("the split must be inside the scene")
    pieces[index : index + 1] = [
        replace(whole, end_s=at),
        replace(whole, start_s=at),
    ]
    return _checked(pieces, segments)


def shots_from_segments(
    source: Path,
    job_dir: Path,
    segments: list[LoopSegment],
    *,
    ffmpeg_bin: str = "ffmpeg",
) -> ShotList:
    """Measure and still each approved segment, as the shot planner expects.

    The planner works on shots; in the segment loop each segment is one.
    """
    shots: list[Shot] = []
    for segment in segments:
        try:
            metrics = measure_range(
                source, segment.start_s, segment.end_s, ffmpeg_bin=ffmpeg_bin
            )
            still = shot_still(
                source, job_dir, segment.start_s, segment.end_s, ffmpeg_bin=ffmpeg_bin
            )
        except ShotError as exc:
            raise SegmentLoopError(f"could not measure a segment: {exc}") from exc
        shots.append(
            Shot(
                start_s=segment.start_s,
                end_s=segment.end_s,
                metrics=metrics,
                label=segment.label,
                issues=metrics.hints(),
                contains=segment.contains,
                still=still,
            )
        )
    return ShotList(shots=shots)
