"""What a video's colour numbers mean, so every file made from it says so.

A YUV file holds numbers, and a label (matrix, primaries, transfer, range)
that says how to turn them into colours. Old files often have no label. A
player then guesses from the picture's size: BT.601 for standard definition,
BT.709 for HD. The upscale keeps the source's numbers but doubles its size,
so an unlabelled 640x480 film came out as an unlabelled 1280x960 one, and a
browser drew the same numbers with other colours next to the original.

So the source's label, or the guess a player makes for the *source's* size,
goes on everything made from it. It is always whole: Chromium ignores a label
with only some of its parts and guesses instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .probe import ProbeError, StreamFacts, probe_file

# The size from which a player takes an unlabelled file for HD (as mpv does;
# Chromium goes by the height alone, from 720). 1280x544 is a cropped HD film.
_HD_WIDTH = 1280
_SD_HEIGHT = 576

# The primaries and transfer that go with a matrix, for a label that names
# only the matrix. BT.601 has one transfer for both of its line counts.
_WITH_MATRIX = {
    "bt709": ("bt709", "bt709"),
    "smpte170m": ("smpte170m", "smpte170m"),
    "bt470bg": ("bt470bg", "smpte170m"),
    "fcc": ("bt470m", "bt470m"),
    "smpte240m": ("smpte240m", "smpte240m"),
    "bt2020nc": ("bt2020", "bt2020-10"),
    "bt2020c": ("bt2020", "bt2020-10"),
}
# The matrix for a label that names only the primaries.
_WITH_PRIMARIES = {
    "bt709": "bt709",
    "smpte170m": "smpte170m",
    "bt470bg": "bt470bg",
    "bt470m": "fcc",
    "smpte240m": "smpte240m",
    "bt2020": "bt2020nc",
}
_PRIMARIES = frozenset({*_WITH_PRIMARIES, "film", "smpte428", "smpte431", "smpte432"})
# ffprobe's names to setparams' names. An older ffprobe calls two of them
# gamma22 and gamma28.
_TRANSFERS = {
    "gamma22": "bt470m",
    "gamma28": "bt470bg",
    **{
        name: name
        for name in (
            "bt709",
            "bt470m",
            "bt470bg",
            "smpte170m",
            "smpte240m",
            "linear",
            "log100",
            "log316",
            "iec61966-2-4",
            "bt1361e",
            "iec61966-2-1",
            "bt2020-10",
            "bt2020-12",
            "smpte2084",
            "smpte428",
            "arib-std-b67",
        )
    },
}
# The start of every RGB pixel format's name; a palette (pal8) is RGB too.
_RGB_FORMATS = (
    *("rgb", "bgr", "gbr", "argb", "abgr", "0rgb", "0bgr", "x2rgb", "x2bgr"),
    *("pal8", "bayer_"),
)
# The scale filter's names for the matrices it can convert RGB with.
_SWS_MATRIX = {
    "bt709": "bt709",
    "smpte170m": "bt601",
    "bt470bg": "bt601",
    "fcc": "fcc",
    "smpte240m": "smpte240m",
    "bt2020nc": "bt2020",
}
# How much red and blue count in each matrix's luma.
_LUMA_WEIGHTS = {
    "bt709": (0.2126, 0.0722),
    "smpte170m": (0.299, 0.114),
    "bt470bg": (0.299, 0.114),
    "fcc": (0.30, 0.11),
    "smpte240m": (0.212, 0.087),
    "bt2020nc": (0.2627, 0.0593),
    "bt2020c": (0.2627, 0.0593),
}
BT601_WEIGHTS = _LUMA_WEIGHTS["smpte170m"]


@dataclass(frozen=True, slots=True)
class Colour:
    """A label, and the FFmpeg filters that make a picture fit it.

    Empty (the default) for a file that could not be read: no filters, so
    the command that follows reports the real problem.
    """

    matrix: str = ""
    primaries: str = ""
    transfer: str = ""
    # Filters that turn the decoded frames into limited-range YUV, the only
    # kind the render works in. They change nothing in frames that are.
    prepare: str = ""
    # Whether ``prepare`` is known to change the colour numbers.
    converts: bool = False

    @property
    def weights(self) -> tuple[float, float]:
        """Red's and blue's share of the luma, for YUV to RGB and back."""
        return _LUMA_WEIGHTS.get(self.matrix, BT601_WEIGHTS)

    @property
    def label(self) -> str:
        """The last filter of an encode: labels the frames, changes no pixel."""
        if not self.matrix:
            return ""
        return (
            f"setparams=range=limited:color_primaries={self.primaries}"
            f":color_trc={self.transfer}:colorspace={self.matrix}"
        )


def stream_colour(stream: StreamFacts) -> Colour:
    """The colour of a video stream: its own label, filled in where it is not
    whole, by size when there is none."""
    pix_fmt = stream.pix_fmt or ""
    rgb = pix_fmt.startswith(_RGB_FORMATS)
    primaries = stream.color_primaries if stream.color_primaries in _PRIMARIES else None
    matrix = stream.color_space if stream.color_space in _WITH_MATRIX else None
    if matrix is None:
        matrix = None if rgb else _WITH_PRIMARIES.get(primaries or "")
    if matrix is None:
        hd = (stream.width or 0) >= _HD_WIDTH or (stream.height or 0) > _SD_HEIGHT
        matrix = "bt709" if hd else "smpte170m"
    if rgb and matrix not in _SWS_MATRIX:
        matrix = "bt2020nc"  # swscale has no constant-luminance BT.2020
    usual_primaries, usual_transfer = _WITH_MATRIX[matrix]
    full = stream.color_range == "pc" or pix_fmt.startswith("yuvj")
    # The frames' own range decides, not the file's word for it, which can be
    # wrong; limited or unlabelled frames pass as they are. (FFmpeg 7 and
    # newer keep full range through ``-pix_fmt yuv420p``.)
    prepare = "scale=out_range=limited"
    if rgb:
        # RGB has no matrix: convert with the one on the label, not with
        # swscale's default (BT.601 whatever the size).
        prepare = f"scale=out_color_matrix={_SWS_MATRIX[matrix]}:out_range=limited"
        pix_fmt = "yuv420p"
    if pix_fmt:
        # The depth and chroma size stay the source's until the clean-up is
        # done: left to FFmpeg, this scale would already make them 8-bit 4:2:0.
        prepare += f",format={pix_fmt.replace('yuvj', 'yuv')}"
    return Colour(
        matrix=matrix,
        primaries=primaries or usual_primaries,
        transfer=_TRANSFERS.get(stream.color_transfer or "", usual_transfer),
        prepare=prepare,
        converts=rgb or full,
    )


def read_colour(video: Path) -> Colour:
    """:func:`stream_colour` of ``video``'s picture; empty when unreadable."""
    try:
        stream = probe_file(video).primary_video()
    except ProbeError:
        return Colour()
    return Colour() if stream is None else stream_colour(stream)
