from functools import lru_cache
from typing import Iterable

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .alphabet import GARMIN, NEGATIVE, NUMBERS, NUMBERS_OR_PERIOD
from .common import (
    CHAR_WIDTHS,
    DATA_X,
    DATA_Y,
    FLOAT_FRAME_TYPE,
    GLYPH_HEIGHT,
    GLYPH_Y,
    MASK_TYPE,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
)
from .text_format import DetectedGlyph as DetectedGlyph
from .text_format import GARMIN_GLYPHS as GARMIN_GLYPHS
from .text_format import GARMIN_MIN_GLYPH_SCORE as GARMIN_MIN_GLYPH_SCORE
from .text_format import GARMIN_MIN_SCORE as GARMIN_MIN_SCORE
from .text_format import GARMIN_X as GARMIN_X
from .text_format import GarminStateMachine

MASK_MARGIN = 2
MASK_BUFFER = 5


def _delimiter_mask(char: str) -> MASK_TYPE:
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
    if char in GARMIN:
        mask = GARMIN[char].mask_2d
    elif char in NUMBERS:
        template = NUMBERS[char]
        mask = template.mask_2d
    elif char == "-":
        template = NEGATIVE
        mask = template.mask_2d
    elif char == ".":
        template = NUMBERS_OR_PERIOD[char]
        mask = template.mask_2d
    elif char in ("/", ":"):
        mask = _delimiter_mask(char)
    else:
        raise ValueError(f"No mask template for {char!r}")
    return Image.fromarray(mask.astype(np.uint8) * 255).filter(
        ImageFilter.MaxFilter(2 * MASK_MARGIN + 1)
    )


@lru_cache(maxsize=None)
def _buffered_glyph_mask(char: str) -> Image.Image:
    template = ImageOps.expand(glyph_mask(char), border=MASK_BUFFER)
    return template.filter(ImageFilter.MaxFilter(2 * MASK_BUFFER + 1))


def detect_garmin(frame: FLOAT_FRAME_TYPE, y: int = GLYPH_Y) -> list[DetectedGlyph]:
    return GarminStateMachine(y=y).detect(frame)


def render_mask(
    glyphs: Iterable[DetectedGlyph],
    width: int = SOURCE_WIDTH,
    height: int = SOURCE_HEIGHT,
    invert: bool = False,
) -> Image.Image:
    mask = Image.new("L", (width, height))
    for glyph in glyphs:
        template = _buffered_glyph_mask(glyph.position.char)
        x = DATA_X + glyph.position.x - MASK_BUFFER
        y = DATA_Y + glyph.y - MASK_BUFFER
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + template.width), min(height, y + template.height)
        if left < right and top < bottom:
            region = template.crop((left - x, top - y, right - x, bottom - y))
            mask.paste(255, (left, top), region)
    return ImageOps.invert(mask) if invert else mask
