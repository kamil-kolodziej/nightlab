"""The thresholds of the skin guard.

The guard keeps the skin of the faces of a photo natural. The colour of the skin is measured
in OkLCh (a perceptual space: a hue angle in degrees and a chroma) and compared with the
values below. They have sensible defaults and can be changed in the `[skin]` table of the
pipeline file, e.g. to be stricter or more forgiving on a set of photos.

The module holds nothing but the values, so that every part of nightlab can use them without
importing the guard itself.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class SkinSettings:
    """The thresholds of the skin guard, in OkLCh (hue in degrees, chroma of the OkLab axes).

    The skin of a face is *natural* when its hue lies between `hue_min` and `hue_max` and its
    chroma stays below `ceiling(hue)`. The ceiling is lower near the orange hue: the closer
    the hue is to `orange_hue`, the more colourful the skin may be before it reads as orange.
    """

    #: the lowest hue a natural skin tone may have
    hue_min: float = 20.0
    #: the highest hue a natural skin tone may have
    hue_max: float = 80.0
    #: the highest chroma of a natural skin tone far from the orange hue
    chroma_max: float = 0.13
    #: the hue that reads as "orange"
    orange_hue: float = 57.0
    #: how wide the orange zone is (degrees around `orange_hue`)
    orange_span: float = 20.0
    #: how much chroma is taken away at the heart of the orange zone
    orange_penalty: float = 0.015
    #: how much the edit may raise the chroma of the skin
    max_chroma_gain: float = 0.015
    #: how far the edit may pull the hue towards orange (degrees)
    max_orange_shift: float = 4.0
    #: slack for "does not get worse" of skin that was already odd (degrees)
    tolerance_hue: float = 1.0
    #: slack for "does not get worse" of skin that was already odd (chroma)
    tolerance_chroma: float = 0.003
    #: pull skin that is still outside the natural range back into it
    correct: bool = True
    #: how far the correction may move the hue (degrees)
    max_correct_hue: float = 12.0
    #: how much chroma the correction may take away
    max_correct_chroma: float = 0.03
    #: an image whose mean chroma is below this is black and white: it gets no colour
    monochrome_chroma: float = 0.005

    def ceiling(self, hue: float) -> float:
        """The highest chroma a skin tone at `hue` may keep."""
        if self.orange_span <= 0:
            return self.chroma_max
        distance = abs(_hue_distance(hue, self.orange_hue))
        if distance >= self.orange_span:
            return self.chroma_max
        return self.chroma_max - self.orange_penalty * (1.0 - distance / self.orange_span)

    def as_dict(self) -> dict[str, float | bool]:
        """The values as they are written to the report."""
        return {
            "hue_min": self.hue_min,
            "hue_max": self.hue_max,
            "chroma_max": self.chroma_max,
            "orange_hue": self.orange_hue,
            "orange_span": self.orange_span,
            "orange_penalty": self.orange_penalty,
            "max_chroma_gain": self.max_chroma_gain,
            "max_orange_shift": self.max_orange_shift,
            "correct": self.correct,
            "max_correct_hue": self.max_correct_hue,
            "max_correct_chroma": self.max_correct_chroma,
            "monochrome_chroma": self.monochrome_chroma,
        }


def _hue_distance(first: float, second: float) -> float:
    """The distance of two hue angles (0-360 degrees) on the circle."""
    return abs((first - second + 180.0) % 360.0 - 180.0)
