"""Per-shot FFmpeg settings around the SPAN upscale.

Every shot runs the same fixed pipeline. Only the numbers change:

1. clean: ``deblock`` then ``denoise``, on the source frames. SPAN reads
   compression blocks and noise as real detail and sharpens them, so removing
   them first leaves it less to sharpen. The plain-upscale base
   of the strength blend is cleaned the same way.
2. restore: SPAN at the shot's ``scale``, mixed with the cleaned base by
   ``strength`` (see :mod:`super_processor.upscale`).
3. finish: ``contrast``, ``brightness``, ``saturation``, ``gamma``, then
   ``grain``, on the restored picture.

Gemini and the editor only set values inside :data:`LOOK_BOUNDS`. Filter text
is built here from those numbers; no model output is ever passed to FFmpeg.
None of these filters add or drop frames.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any


class LookError(ValueError):
    """Raised when a shot look is missing a field or a value is out of bounds."""


# name: (low, high, neutral). The neutral value leaves the picture unchanged.
LOOK_BOUNDS: dict[str, tuple[float, float, float]] = {
    "deblock": (0.0, 1.0, 0.0),
    "denoise": (0.0, 1.0, 0.0),
    "contrast": (0.8, 1.3, 1.0),
    "brightness": (-0.1, 0.1, 0.0),
    "saturation": (0.7, 1.3, 1.0),
    "gamma": (0.8, 1.25, 1.0),
    "grain": (0.0, 1.0, 0.0),
}

# What each value does to the picture, in the words Gemini is given. Measured,
# not assumed (tests/test_look.py checks the directions): told only the ranges,
# Gemini lowered gamma when an editor asked it to lift the shadows.
LOOK_MEANINGS: dict[str, str] = {
    "deblock": "higher removes more compression blocks",
    "denoise": "higher removes more noise and grain, and some fine detail",
    "contrast": (
        "higher makes shadows darker and highlights brighter, which can burn "
        "out white; lower softens both, but turns black grey"
    ),
    "brightness": (
        "higher makes everything lighter by the same amount, which turns black "
        "grey and can burn out white; lower makes everything darker"
    ),
    "saturation": "higher gives more colour, lower takes colour out",
    "gamma": (
        "higher lifts the shadows and midtones and leaves white alone; lower "
        "darkens them"
    ),
    "grain": "higher adds more film grain",
}

# hqdn3d at denoise=1.0: luma/chroma spatial, luma/chroma temporal. Temporal
# stays near the filter default so moving edges do not ghost.
_DENOISE_MAX = (6.0, 4.5, 6.0, 4.5)
# noise strength at grain=1.0, on a 0-100 scale. Seeded so a re-render of the
# same shot is identical.
_GRAIN_MAX = 12
_GRAIN_SEED = 1
# Limited ("video") range for 8-bit YUV: luma 16-235, chroma 16-240.
_VIDEO_RANGE = (
    "format=yuv420p",
    "limiter=min=16:max=235:planes=1",
    "limiter=min=16:max=240:planes=6",
)


@dataclass(frozen=True, slots=True)
class ShotLook:
    """The clean and finish values for one shot. Defaults change nothing."""

    deblock: float = 0.0
    denoise: float = 0.0
    contrast: float = 1.0
    brightness: float = 0.0
    saturation: float = 1.0
    gamma: float = 1.0
    grain: float = 0.0

    def __post_init__(self) -> None:
        for field in fields(self):
            low, high, _neutral = LOOK_BOUNDS[field.name]
            value = getattr(self, field.name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise LookError(f"{field.name} must be a number")
            # Compared before float(): an int too big for a float is refused,
            # not an OverflowError.
            if not low <= value <= high:
                raise LookError(f"{field.name} must be between {low:g} and {high:g}")
            object.__setattr__(self, field.name, float(value))

    def is_neutral(self) -> bool:
        return self == ShotLook()

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Any) -> ShotLook:
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise LookError("look must be an object")
        unknown = set(data) - set(LOOK_BOUNDS)
        if unknown:
            raise LookError(f"unknown look settings: {', '.join(sorted(unknown))}")
        return cls(**data)

    def clean_filter(self, *, spatial: bool = True) -> str:
        """FFmpeg filters for step 1, or ``""`` when there is nothing to clean.

        ``spatial=False`` keeps only the temporal half of ``hqdn3d``: the
        smoothing between frames that a one-frame denoiser such as DPIR,
        running next, does not do.
        """
        parts: list[str] = []
        if self.deblock > 0:
            d = self.deblock
            parts.append(
                "deblock=filter=strong:block=8"
                f":alpha={0.05 + 0.15 * d:.4f}:beta={0.03 + 0.10 * d:.4f}"
                f":gamma={0.03 + 0.10 * d:.4f}:delta={0.03 + 0.10 * d:.4f}"
            )
        if self.denoise > 0:
            ls, cs, lt, ct = (limit * self.denoise for limit in _DENOISE_MAX)
            if not spatial:
                ls = cs = 0.0
            parts.append(f"hqdn3d={ls:.3f}:{cs:.3f}:{lt:.3f}:{ct:.3f}")
        return ",".join(parts)

    def finish_filter(self) -> str:
        """FFmpeg filters for step 3, or ``""`` when nothing changes."""
        parts: list[str] = []
        if (self.contrast, self.brightness, self.saturation, self.gamma) != (
            1.0,
            0.0,
            1.0,
            1.0,
        ):
            parts.append(
                f"eq=contrast={self.contrast:.4f}:brightness={self.brightness:.4f}"
                f":saturation={self.saturation:.4f}:gamma={self.gamma:.4f}"
            )
        strength = round(_GRAIN_MAX * self.grain)
        if strength > 0:
            parts.append(f"noise=alls={strength}:allf=t:all_seed={_GRAIN_SEED}")
        if parts:
            # eq works around the middle of 0-255, so contrast above 1 pulls
            # video black (16) down and white (235) up, and grain spills past
            # both. Next to a segment with another look, or none, black then
            # jumps at the cut. Keep the result inside video range.
            parts.extend(_VIDEO_RANGE)
        return ",".join(parts)
