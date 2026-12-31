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
    FLOAT_FRAME_TYPE,
    GLYPH_HEIGHT,
    GLYPH_Y,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
)
from .speeds import SPEED_TEMPLATES, speed_template
from .text_format import GlyphPosition

MASK_MARGIN = 2
MASK_BUFFER = 5
GARMIN_X = 12
GARMIN_GLYPHS = {
    "G": (0, 30),
    "A": (32, 30),
    "R": (64, 28),
    "M": (96, 31),
    "I": (135, 8),
    "N": (148, 30),
}
GARMIN_MIN_SCORE = 0.65
GARMIN_MIN_GLYPH_SCORE = 0.5

# The logo is a different font from the data and is one pixel higher in v1.
GARMIN_TEMPLATES = {
    "G": (
        "          #############",
        "       #  ################",
        "     ######################",
        "    ####### #       #######",
        "    ######              ###",
        "   #####",
        "  ######",
        "  ####",
        "  ####",
        "  ####",
        "  ###",
        "  ####          #############",
        "  ####          #############",
        "  ####          #############",
        "  ####          ######## ####",
        "  ####                   ####",
        "  ####                   ####",
        "  ####                   ####",
        "  #####                  ####",
        "   #####                  ###",
        "   ### ###               ## #",
        "    #########        #######",
        "      ######################",
        "        ##################",
        "           ###########",
    ),
    "A": (
        "             ###",
        "            #####",
        "            #####",
        "           #######",
        "           #######",
        "          #########",
        "          #########",
        "         ####   ####",
        "         ###    #####",
        "        ####    #####",
        "        ####    #####",
        "       ####       ####",
        "       ####       ####",
        "       ###        ####",
        "      # ##        ####",
        "     ####          #####",
        "     ####          ######",
        "    #####          ######",
        "     #####     # #########",
        "   #######################",
        "   ## ####################",
        "  #####              ######",
        "   # ##               ######",
        "  ####                 #####",
        " ####                   ####",
    ),
    "R": (
        "  ###################",
        "  ######################",
        "  ######################",
        "  ### #           #######",
        "  ####               ####",
        "  ####                ####",
        "  ####                ####",
        "  ####                ####",
        "  ####                # ##",
        "  ####               #####",
        "  ####              ######",
        "  #######################",
        "  ######################",
        "  ####################",
        "  #### #############",
        "  ####         #####",
        "  ####          ####",
        "  ####           ####",
        "  ####            ####",
        "  ####            ####",
        "  ####            #####",
        "  ####             ## ##",
        "  ####              ####",
        "  ####              ######",
        "   ###                ###",
    ),
    "M": (
        "    ####                 # ####",
        "  ######                #######",
        "  #######               ## ####",
        "  ########              #######",
        "  ########             ########",
        "  ########            #########",
        "  #########           #########",
        "  #### #####         ##### ####",
        "  ####  ####         ####  ####",
        "  ####  ####        ####   ####",
        "  ####  #####       ####   ####",
        "  ####   #####     ####    ####",
        "  ####    ####     ####    ####",
        "  ####    #####   ####     ####",
        "  ####     # ##   ####     ####",
        "  ####     # ########      ####",
        "  ####       ########      ####",
        "  ####       #######       ####",
        "  ####       #######       ####",
        "  ####       ## ###        ####",
        "  ####        ### #        ####",
        "  ####        ####         ####",
        "  ####         ###         ####",
        "  ####          #          ####",
        "   ##                      ###",
    ),
    "I": (
        "  ## #",
        "  ####",
        "  ###",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ####",
        "  ## #",
        "   ###",
    ),
    "N": (
        "   #####                  ###",
        "   ######                # ###",
        "    ######               ####",
        "   #########             #####",
        "   #########             #####",
        "   ##########            #####",
        "   ###########           #####",
        "   ##### #######         #####",
        "   #####  ######         #####",
        "   #####   ######        #####",
        "   #####    #####        #####",
        "   #####     ######      #####",
        "   #####      ######     #####",
        "   #####      ######     #####",
        "   #####       ## ###    #####",
        "   #####        ### ###  #  ##",
        "   #####         ####### #####",
        "   #####           ###########",
        "   #####           ##### #####",
        "   #####             #########",
        "   #####             #########",
        "   #####              # ######",
        "   #####               #######",
        "   #####                ######",
        "   #####                  ###",
    ),
}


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
def _garmin_template(char: str) -> np.ndarray[Tuple[int, int], np.dtype[np.bool_]]:
    width = GARMIN_GLYPHS[char][1]
    mask = np.zeros((GLYPH_HEIGHT, width), dtype=bool)
    for y, row in enumerate(GARMIN_TEMPLATES[char], start=2):
        for x, pixel in enumerate(row):
            mask[y, x] = pixel == "#"
    return mask


@lru_cache(maxsize=None)
def glyph_mask(char: str, glyph_field: str = "") -> Image.Image:
    if char in ("bicycle", "car") or (
        glyph_field in ("speed", "bike_speed", "vehicle_speed")
        and char in SPEED_TEMPLATES
    ):
        mask = speed_template(char)
    elif char in GARMIN_TEMPLATES:
        mask = _garmin_template(char)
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


def detect_garmin(frame: FLOAT_FRAME_TYPE) -> list[DetectedGlyph]:
    foreground = np.all(frame < 127.5, axis=2)
    best_score = 0.0
    best_position = None
    for y in range(GLYPH_Y - 2, GLYPH_Y + 2):
        for x in range(GARMIN_X - 2, GARMIN_X + 3):
            intersection = union = 0
            glyph_scores = []
            for char, (offset, width) in GARMIN_GLYPHS.items():
                template = _garmin_template(char)
                region = foreground[
                    y : y + GLYPH_HEIGHT, x + offset : x + offset + width
                ]
                common = np.count_nonzero(template & region)
                combined = np.count_nonzero(template | region)
                intersection += common
                union += combined
                glyph_scores.append(common / combined)
            score = intersection / union
            if min(glyph_scores) >= GARMIN_MIN_GLYPH_SCORE and score > best_score:
                best_score = score
                best_position = (x, y)
    if best_position is None or best_score < GARMIN_MIN_SCORE:
        return []
    x, y = best_position
    return [
        DetectedGlyph(GlyphPosition("garmin", char, x + offset), y)
        for char, (offset, _) in GARMIN_GLYPHS.items()
    ]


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
