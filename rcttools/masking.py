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
from .speeds import SPEED_TEMPLATES, speed_template
from .text_format import GARMIN_GLYPHS as GARMIN_GLYPHS
from .text_format import GARMIN_MIN_GLYPH_SCORE as GARMIN_MIN_GLYPH_SCORE
from .text_format import GARMIN_MIN_SCORE as GARMIN_MIN_SCORE
from .text_format import GARMIN_X as GARMIN_X
from .text_format import DetectedGlyph as DetectedGlyph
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
def glyph_mask(char: str, glyph_field: str = "") -> Image.Image:
    if char in ("bicycle", "car") or (
        glyph_field in ("speed", "bike_speed", "vehicle_speed")
        and char in SPEED_TEMPLATES
    ):
        mask = speed_template(char)
    elif char in GARMIN:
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
def _buffered_glyph_mask(char: str, glyph_field: str) -> Image.Image:
    template = ImageOps.expand(glyph_mask(char, glyph_field), border=MASK_BUFFER)
    return template.filter(ImageFilter.MaxFilter(2 * MASK_BUFFER + 1))


def detect_garmin(frame: FLOAT_FRAME_TYPE, y: int = GLYPH_Y) -> list[DetectedGlyph]:
    return GarminStateMachine(y=y).detect(frame)


def _fill_small_holes(mask: MASK_TYPE) -> MASK_TYPE:
    padded = np.asarray(np.pad(mask, 1), dtype=bool).reshape(
        mask.shape[0] + 2, mask.shape[1] + 2
    )
    visited = np.zeros_like(padded)
    for y, x in np.ndindex(padded.shape):
        if padded[y, x] or visited[y, x]:
            continue
        pending = [(y, x)]
        visited[y, x] = True
        component = []
        exterior = False
        while pending:
            row, col = pending.pop()
            component.append((row, col))
            if row in (0, padded.shape[0] - 1) or col in (0, padded.shape[1] - 1):
                exterior = True
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = row + dy, col + dx
                if (
                    0 <= ny < padded.shape[0]
                    and 0 <= nx < padded.shape[1]
                    and not padded[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    pending.append((ny, nx))
        if not exterior and len(component) <= 2:
            for row, col in component:
                padded[row, col] = True
    return np.asarray(padded[1:-1, 1:-1], dtype=bool).reshape(mask.shape)


def stack_garmin_masks(frames: Iterable[FLOAT_FRAME_TYPE]) -> dict[str, MASK_TYPE]:
    samples: dict[str, list[FLOAT_FRAME_TYPE]] = {char: [] for char in GARMIN}
    for index, frame in enumerate(frames):
        glyphs = detect_garmin(frame)
        if not glyphs:
            raise ValueError(f"GARMIN wordmark not detected in sample {index}")
        for glyph in glyphs:
            char = glyph.position.char
            width = GARMIN_GLYPHS[char][1]
            x, y = glyph.position.x, glyph.y
            crop = frame[y : y + GLYPH_HEIGHT, x : x + width]
            samples[char].append(
                np.asarray(crop, dtype=np.float64).reshape(GLYPH_HEIGHT, width, 3)
            )
    if len(samples["G"]) < 2:
        raise ValueError("At least two aligned GARMIN samples are required")

    masks = {}
    for char, crops in samples.items():
        width = GARMIN_GLYPHS[char][1]
        stacked = np.mean(np.stack(crops), axis=0)
        foreground = np.asarray(np.all(stacked < 127.5, axis=2), dtype=bool).reshape(
            GLYPH_HEIGHT, width
        )
        masks[char] = _fill_small_holes(foreground)
    return masks


def render_mask(
    glyphs: Iterable[DetectedGlyph],
    width: int = SOURCE_WIDTH,
    height: int = SOURCE_HEIGHT,
    invert: bool = False,
) -> Image.Image:
    mask = Image.new("L", (width, height))
    for glyph in glyphs:
        template = _buffered_glyph_mask(glyph.position.char, glyph.position.field)
        x = DATA_X + glyph.position.x - MASK_BUFFER
        y = DATA_Y + glyph.y - MASK_BUFFER
        left, top = max(0, x), max(0, y)
        right, bottom = min(width, x + template.width), min(height, y + template.height)
        if left < right and top < bottom:
            region = template.crop((left - x, top - y, right - x, bottom - y))
            mask.paste(255, (left, top), region)
    return ImageOps.invert(mask) if invert else mask
