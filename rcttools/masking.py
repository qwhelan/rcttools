from dataclasses import dataclass
from functools import lru_cache
from typing import Iterable, Tuple

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .alphabet import NEGATIVE, NUMBERS, NUMBERS_OR_PERIOD
from .common import (
    CHAR_WIDTHS,
    DATA_X,
    DATA_Y,
    GLYPH_HEIGHT,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
)
from .text_format import GlyphPosition

MASK_MARGIN = 2


@dataclass(frozen=True)
class DetectedGlyph:
    position: GlyphPosition
    y: int


def _delimiter_mask(char: str) -> np.ndarray[Tuple[int, int], np.dtype[np.bool_]]:
    mask = np.zeros((GLYPH_HEIGHT, CHAR_WIDTHS[char]), dtype=bool)
    if char == "/":
        # These delimiters have no alphabet PNG; use their observed glyph outlines.
        rows = (
            (10,),
            (9, 10),
            (9,),
            (8, 9),
            (8, 9),
            (8,),
            (8,),
            (7, 8),
            (7, 8),
            (7,),
            (6, 7),
            (6, 7),
            (6,),
            (5, 6),
            (5, 6),
            (5,),
            (5,),
            (4, 5),
            (4, 5),
            (3, 4),
            (3, 4),
            (3, 4),
            (3,),
            (2, 3),
            (2, 3),
            (2,),
        )
        for y, xs in enumerate(rows, start=2):
            for x in xs:
                mask[y, x] = True
    elif char == ":":
        mask[9:12, 5:8] = True
        mask[20:24, 5:8] = True
    else:
        raise ValueError(f"No delimiter template for {char!r}")
    return mask


@lru_cache(maxsize=None)
def glyph_mask(char: str) -> Image.Image:
    if char in NUMBERS:
        template = NUMBERS[char]
    elif char == "-":
        template = NEGATIVE
    elif char == ".":
        template = NUMBERS_OR_PERIOD[char]
    elif char in ("/", ":"):
        mask = _delimiter_mask(char)
        return Image.fromarray(mask.astype(np.uint8) * 255).filter(
            ImageFilter.MaxFilter(2 * MASK_MARGIN + 1)
        )
    else:
        raise ValueError(f"No mask template for {char!r}")
    mask = np.any(template.mask, axis=2)
    return Image.fromarray(mask.astype(np.uint8) * 255).filter(
        ImageFilter.MaxFilter(2 * MASK_MARGIN + 1)
    )


def render_mask(
    glyphs: Iterable[DetectedGlyph],
    width: int = SOURCE_WIDTH,
    height: int = SOURCE_HEIGHT,
    invert: bool = False,
) -> Image.Image:
    mask = Image.new("L", (width, height))
    for glyph in glyphs:
        template = glyph_mask(glyph.position.char)
        x = DATA_X + glyph.position.x
        y = DATA_Y + glyph.y
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + template.width), min(height, y + template.height)
        if left < right and top < bottom:
            region = template.crop((left - x, top - y, right - x, bottom - y))
            mask.paste(255, (left, top), region)
    return ImageOps.invert(mask) if invert else mask
