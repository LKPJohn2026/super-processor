"""Every file made from a video says what that video's colours are."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest

from super_processor import colour, upscale
from super_processor.colour import Colour, read_colour, stream_colour
from super_processor.probe import StreamFacts
from super_processor.segment_loop import make_gemini_copy
from super_processor.tools import resolve_argv
from super_processor.upscale import (
    FakeUpscaleEngine,
    UpscalePlan,
    UpscaleRequest,
    UpscaleSpan,
    apply_range_revise,
    encode_delivery,
    plain_delivery,
    render_shots,
    trim_source,
    yuv420_frame_bytes,
)

needs_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe required",
)

# What ffprobe says of a file: range, matrix, transfer, primaries.
SD = ("tv", "smpte170m", "smpte170m", "smpte170m")
HD = ("tv", "bt709", "bt709", "bt709")


def _facts(width: int, height: int, **fields: Any) -> StreamFacts:
    fields.setdefault("pix_fmt", "yuv420p")
    return StreamFacts(0, "video", width=width, height=height, **fields)


def _run(*args: str) -> bytes:
    done = subprocess.run(resolve_argv(list(args)), capture_output=True, check=False)
    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    return done.stdout


def _make(
    path: Path,
    picture: str,
    *,
    size: str = "320x240",
    seconds: int = 1,
    codec: tuple[str, ...] = ("-c:v", "libx264", "-qp", "0"),
) -> Path:
    """A clip of one ``picture`` (filters on a black source)."""
    _run(
        *("ffmpeg", "-v", "error", "-y", "-f", "lavfi"),
        *("-i", f"color=black:s={size}:r=24:d={seconds},{picture}"),
        *codec,
        str(path),
    )
    return path


def _label(path: Path) -> tuple[str, ...]:
    out = _run(
        *("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"),
        "stream=color_range,color_space,color_transfer,color_primaries",
        *("-of", "json", str(path)),
    )
    stream = json.loads(out)["streams"][0]
    keys = ("color_range", "color_space", "color_transfer", "color_primaries")
    return tuple(stream.get(key, "unknown") for key in keys)


def _frame_labels(path: Path) -> set[tuple[str, ...]]:
    """The label of each decoded frame, so a change mid-file shows."""
    out = _run(
        *("ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries"),
        "frame=color_range,color_space,color_transfer,color_primaries",
        *("-of", "json", str(path)),
    )
    keys = ("color_range", "color_space", "color_transfer", "color_primaries")
    return {
        tuple(frame.get(key, "unknown") for key in keys)
        for frame in json.loads(out)["frames"]
    }


def _yuv(path: Path) -> tuple[int, int, int]:
    """The stored Y, U, V at the middle of the first frame, not converted."""
    width, height = upscale._frame_size(path) or (0, 0)
    raw = _run(
        *("ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1"),
        *("-f", "rawvideo", "-"),
    )
    assert len(raw) == yuv420_frame_bytes(width, height)
    luma, half = width * height, (width // 2) * (height // 2)
    middle = (height // 4) * (width // 2) + width // 4
    return (
        raw[(height // 2) * width + width // 2],
        raw[luma + middle],
        raw[luma + half + middle],
    )


@pytest.mark.parametrize(
    ("facts", "matrix", "primaries", "transfer"),
    [
        # No label: what a player guesses for the size.
        (_facts(640, 480), "smpte170m", "smpte170m", "smpte170m"),
        (_facts(720, 576), "smpte170m", "smpte170m", "smpte170m"),
        (_facts(1280, 544), "bt709", "bt709", "bt709"),
        (_facts(960, 720), "bt709", "bt709", "bt709"),
        (_facts(480, 854), "bt709", "bt709", "bt709"),
        # Its own label wins over its size, and is filled in.
        (_facts(640, 480, color_space="bt709"), "bt709", "bt709", "bt709"),
        (
            _facts(1920, 1080, color_space="bt470bg"),
            "bt470bg",
            "bt470bg",
            "smpte170m",
        ),
        (_facts(640, 480, color_primaries="bt709"), "bt709", "bt709", "bt709"),
        # A phone: BT.709 numbers with wider primaries.
        (
            _facts(
                1920,
                1080,
                color_space="bt709",
                color_primaries="smpte432",
                color_transfer="bt709",
            ),
            "bt709",
            "smpte432",
            "bt709",
        ),
        (
            _facts(
                1920,
                1080,
                pix_fmt="yuv420p10le",
                color_space="bt2020nc",
                color_primaries="bt2020",
                color_transfer="arib-std-b67",
            ),
            "bt2020nc",
            "bt2020",
            "arib-std-b67",
        ),
        # ffprobe and setparams call this one by different names.
        (
            _facts(640, 480, color_transfer="gamma28"),
            "smpte170m",
            "smpte170m",
            "bt470bg",
        ),
        # Names this does not know are as good as none.
        (
            _facts(
                640,
                480,
                color_space="reserved",
                color_primaries="reserved",
                color_transfer="reserved",
            ),
            "smpte170m",
            "smpte170m",
            "smpte170m",
        ),
    ],
)
def test_a_label_is_kept_or_guessed_and_always_whole(
    facts: StreamFacts, matrix: str, primaries: str, transfer: str
) -> None:
    found = stream_colour(facts)
    assert (found.matrix, found.primaries, found.transfer) == (
        matrix,
        primaries,
        transfer,
    )
    assert not found.converts


def test_only_rgb_and_full_range_are_converted() -> None:
    assert not stream_colour(_facts(640, 480, color_range="tv")).converts
    assert stream_colour(_facts(640, 480, color_range="pc")).converts
    assert stream_colour(_facts(640, 480, pix_fmt="yuvj420p")).converts
    small = stream_colour(_facts(640, 480, pix_fmt="bgr0", color_space="gbr"))
    assert small.converts and small.matrix == "smpte170m"
    assert "out_color_matrix=bt601" in small.prepare
    large = stream_colour(_facts(1280, 720, pix_fmt="pal8", color_range="pc"))
    assert large.converts and large.matrix == "bt709"
    assert "out_color_matrix=bt709" in large.prepare
    # Converted with the matrix the file is labelled with, never another.
    wide = stream_colour(_facts(1280, 720, pix_fmt="gbrp", color_space="bt2020c"))
    assert wide.matrix == "bt2020nc" and "out_color_matrix=bt2020" in wide.prepare


def test_every_matrix_has_its_luma_weights_and_usual_label() -> None:
    assert set(colour._LUMA_WEIGHTS) == set(colour._WITH_MATRIX)
    assert set(colour._WITH_PRIMARIES.values()) <= set(colour._WITH_MATRIX)
    assert Colour("bt709").weights == (0.2126, 0.0722)
    assert Colour().weights == colour.BT601_WEIGHTS


def test_an_unreadable_file_adds_no_filters(tmp_path: Path) -> None:
    empty = read_colour(tmp_path / "gone.mp4")
    assert empty == Colour() and empty.label == "" and empty.prepare == ""


@needs_ffmpeg
def test_every_label_is_read_back_as_it_was_written(tmp_path: Path) -> None:
    """FFmpeg takes each name, and this FFmpeg's ffprobe spells it in a way
    that is understood again: two of them changed names between versions."""
    labels = [Colour(m, p, t) for m, (p, t) in colour._WITH_MATRIX.items()]
    labels += [Colour("bt709", p, "bt709") for p in sorted(colour._PRIMARIES)]
    transfers = sorted(set(colour._TRANSFERS.values()))
    labels += [Colour("bt709", "bt709", t) for t in transfers]
    for index, wanted in enumerate(labels):
        clip = tmp_path / f"{index}.mp4"
        _make(clip, f"format=yuv420p,trim=end_frame=1,{wanted.label}", size="64x48")
        got = read_colour(clip)
        assert (got.matrix, got.primaries, got.transfer) == (
            wanted.matrix,
            wanted.primaries,
            wanted.transfer,
        )


@needs_ffmpeg
def test_an_unlabelled_sd_film_keeps_its_colours_at_twice_the_size(
    tmp_path: Path,
) -> None:
    """The bug: 1280x960 without a label is drawn as BT.709 by a browser."""
    source = _make(
        tmp_path / "in.mp4",
        "format=yuv420p,lutyuv=y=110:u=90:v=170",
        size="640x480",
        seconds=4,
    )
    assert _label(source) == ("unknown",) * 4
    output = tmp_path / "output.mp4"
    render_shots(
        source,
        output,
        # A scene the engine upscales beside one that is only resized.
        (UpscaleSpan(0, 2), UpscaleSpan(2, 4, use_upscale=False)),
        engine=FakeUpscaleEngine(),
        duration_s=4,
    )
    assert upscale._frame_size(output) == (1280, 960)
    assert _label(output) == SD
    assert _frame_labels(output) == {SD}
    # Only the label is new: the numbers are the source's.
    assert all(
        abs(a - b) <= 1 for a, b in zip(_yuv(output), (110, 90, 170), strict=True)
    )


@needs_ffmpeg
def test_a_films_own_label_survives_every_kind_of_part(tmp_path: Path) -> None:
    label = "setparams=range=tv:colorspace=bt709:color_primaries=bt709:color_trc=bt709"
    source = _make(
        tmp_path / "in.mp4", f"format=yuv420p,lutyuv=y=110:u=90:v=170,{label}"
    )
    assert _label(source) == HD
    plain = tmp_path / "plain.mp4"
    plain_delivery(UpscaleRequest(source, plain, scale=1), plain)
    assert _label(plain) == HD
    blended = tmp_path / "blended.mp4"
    encode_delivery(source, blended, blend_with=source, strength=0.5)
    assert _label(blended) == HD
    width, height = 640, 480

    def feed(pipe: Any) -> None:
        pipe.write(bytes(yuv420_frame_bytes(width, height) * 3))

    piped = tmp_path / "piped.mp4"
    encode_delivery(
        None, piped, blend_with=source, frames_in=(width, height, "24/1", feed)
    )
    assert _label(piped) == HD


@needs_ffmpeg
def test_a_full_range_film_is_brought_into_video_range(tmp_path: Path) -> None:
    # Full-range white and black, which a limited-range reader would clip.
    for level, stored in ((255, 235), (0, 16)):
        source = _make(
            tmp_path / f"in{level}.mp4",
            f"format=yuvj420p,lutyuv=y={level}:u=128:v=128",
        )
        assert _label(source)[0] == "pc"
        clip = trim_source(source, tmp_path / f"clip{level}.mp4", 0, 1)
        assert _label(clip) == SD
        assert abs(_yuv(clip)[0] - stored) <= 1
        # Read again, it is not squeezed a second time.
        again = trim_source(clip, tmp_path / f"again{level}.mp4", 0, 1)
        assert _yuv(again) == _yuv(clip)
        output = tmp_path / f"out{level}.mp4"
        plain_delivery(UpscaleRequest(source, output), output)
        assert _label(output) == SD
        assert abs(_yuv(output)[0] - stored) <= 1


def test_the_clean_up_still_gets_the_sources_depth_and_chroma() -> None:
    for pix_fmt in ("yuv420p", "yuv444p", "yuv422p10le"):
        prepare = stream_colour(_facts(640, 480, pix_fmt=pix_fmt)).prepare
        assert prepare == f"scale=out_range=limited,format={pix_fmt}"
    full = stream_colour(_facts(640, 480, pix_fmt="yuvj422p")).prepare
    assert full == "scale=out_range=limited,format=yuv422p"


@needs_ffmpeg
def test_the_frames_say_their_range_not_the_file(tmp_path: Path) -> None:
    """10-bit, so the pixel format does not give full range away either."""
    full = _make(
        tmp_path / "full.mp4",
        "format=yuv420p10le,lutyuv=y=1023:u=512:v=512,setparams=range=full",
        codec=("-c:v", "libx264", "-pix_fmt", "yuv420p10le", "-qp", "0"),
    )
    assert _label(full)[0] == "pc"
    wrong = tmp_path / "wrong.mp4"
    _run(
        *("ffmpeg", "-v", "error", "-y", "-i", str(full), "-c", "copy"),
        *("-color_range", "tv", "-colorspace", "bt709"),
        *("-color_primaries", "bt709", "-color_trc", "bt709", str(wrong)),
    )
    for source in (full, wrong):
        clip = trim_source(source, tmp_path / f"clip_{source.name}", 0, 1)
        assert _label(clip)[0] == "tv"
        assert abs(_yuv(clip)[0] - 235) <= 1


@needs_ffmpeg
@pytest.mark.parametrize(
    ("picture", "old", "again"),
    [
        # Its numbers were never converted, or its strong colours clipped.
        ("format=yuvj420p", True, True),
        ("format=yuv420p,setparams=colorspace=bt709", True, True),
        # Only the label was missing: a range fits in.
        ("format=yuv420p", True, False),
        ("format=yuvj420p", False, False),
        ("format=yuv420p,setparams=colorspace=bt709", False, False),
    ],
)
def test_an_old_render_with_other_colours_is_made_again_not_spliced(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    picture: str,
    old: bool,
    again: bool,
) -> None:
    source = _make(tmp_path / "in.mp4", picture, seconds=6)
    output = tmp_path / "output.mp4"
    spans = (UpscaleSpan(0, 6),)
    render_shots(source, output, spans, engine=FakeUpscaleEngine(), duration_s=6)
    if old:
        marker = upscale.delivery_marker_path(output)
        data = json.loads(marker.read_text("utf-8"))
        marker.write_text(json.dumps(data | {"version": 3}), encoding="utf-8")
    calls: list[str] = []

    def spy(name: str) -> Any:
        def called(*_args: Any, **_kwargs: Any) -> Path:
            calls.append(name)
            return output

        return called

    for name in ("apply_range_revise", "render_shots"):
        monkeypatch.setattr(upscale, name, spy(name))
    pending = UpscaleSpan(2, 4)
    upscale.render_plan(
        source,
        output,
        UpscalePlan(spans=spans, pending=pending),
        engine=FakeUpscaleEngine(),
        duration_s=6,
    )
    assert calls == ["render_shots" if again else "apply_range_revise"]


@needs_ffmpeg
@pytest.mark.parametrize(
    ("size", "label", "red"),
    [("320x240", SD, (81, 90, 240)), ("1280x720", HD, (63, 102, 240))],
)
def test_an_rgb_film_is_converted_with_the_matrix_it_is_labelled_with(
    tmp_path: Path, size: str, label: tuple[str, ...], red: tuple[int, int, int]
) -> None:
    source = _make(
        tmp_path / "in.avi",
        "format=bgr24,lutrgb=r=255:g=0:b=0",
        size=size,
        codec=("-c:v", "huffyuv", "-pix_fmt", "rgb24"),
    )
    clip = trim_source(source, tmp_path / "clip.mp4", 0, 1)
    assert _label(clip) == label
    assert all(abs(a - b) <= 2 for a, b in zip(_yuv(clip), red, strict=True))


@needs_ffmpeg
def test_revising_an_output_from_before_labels_labels_all_of_it(
    tmp_path: Path,
) -> None:
    source = _make(
        tmp_path / "in.mp4",
        "format=yuv420p,lutyuv=y=110:u=90:v=170",
        size="640x480",
        seconds=6,
    )
    output = tmp_path / "output.mp4"
    engine = FakeUpscaleEngine()
    # What version 3 left: twice the size, and no label.
    _make(
        output,
        "format=yuv420p,lutyuv=y=110:u=90:v=170",
        size="1280x960",
        seconds=6,
        codec=("-c:v", "libx264", "-bf", "0"),
    )
    marker = upscale._delivery_marker(upscale.delivery_encoder("ffmpeg", (1280, 960)))
    upscale.delivery_marker_path(output).write_text(
        json.dumps(marker | {"version": 3}), encoding="utf-8"
    )
    apply_range_revise(
        source, output, UpscaleSpan(2, 4), output, engine=engine, duration_s=6
    )
    assert _frame_labels(output) == {SD}
    assert all(
        abs(a - b) <= 1 for a, b in zip(_yuv(output), (110, 90, 170), strict=True)
    )


@needs_ffmpeg
def test_the_small_copy_of_an_hd_film_keeps_the_hd_label(tmp_path: Path) -> None:
    source = _make(tmp_path / "in.mp4", "format=yuv420p", size="1920x1080")
    copy = make_gemini_copy(source, tmp_path, 1.0)
    assert upscale._frame_size(copy) == (960, 540)
    assert _label(copy) == HD
