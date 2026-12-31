from dataclasses import dataclass
from functools import lru_cache
from importlib.resources import files
from typing import Literal

import numpy as np
from PIL import Image

from .alphabet import NUMBERS
from .common import DATA_WIDTH, FLOAT_FRAME_TYPE, GLYPH_HEIGHT, GLYPH_Y, MASK_TYPE
from .text_format import GlyphPosition, SpeedUnit

SpeedKind = Literal["bike", "vehicle"]


@dataclass
class SpeedReading:
    value: int
    unit: SpeedUnit
    kind: SpeedKind | None = None


@dataclass
class SpeedDetection:
    readings: list[SpeedReading]
    glyphs: list[tuple[GlyphPosition, int]]


UNIT_LAYOUTS: dict[SpeedUnit, tuple[tuple[str, int, int], ...]] = {
    "MPH": (("M", 0, 23), ("P", 30, 20), ("H", 52, 22)),
    "KM/H": (("K", 0, 22), ("M", 23, 23), ("/", 50, 14), ("H", 67, 22)),
}
ICONS = ("bicycle", "car")
SPEED_TEMPLATES = {char: f"{char}.png" for char in "0123456789MPHK"}
SPEED_TEMPLATES.update({"bicycle": "bicycle.png", "car": "car.png", "/": "slash.png"})
DIGIT_DATA = files("rcttools").joinpath("data")
SPEED_DATA = DIGIT_DATA.joinpath("speeds")


@lru_cache(maxsize=None)
def speed_template(char: str) -> MASK_TYPE:
    if char in NUMBERS:
        return NUMBERS[char].mask_2d
    with SPEED_DATA.joinpath(SPEED_TEMPLATES[char]).open("rb") as stream:
        with Image.open(stream) as image:
            grayscale = np.asarray(image.convert("L"), dtype=np.uint8)
            return (grayscale < 127.5).reshape(image.height, image.width)


def template_score(template: MASK_TYPE, foreground: MASK_TYPE) -> float:
    common = np.count_nonzero(template & foreground)
    combined = np.count_nonzero(template | foreground)
    return common / combined


def unit_at(foreground: MASK_TYPE, unit: SpeedUnit, x: int, y: int) -> float:
    scores = []
    for char, offset, width in UNIT_LAYOUTS[unit]:
        template = speed_template(char)
        region = foreground[
            y : y + GLYPH_HEIGHT, x + offset : x + offset + width
        ].reshape(GLYPH_HEIGHT, width)
        scores.append(template_score(template, region))
    return min(scores)


def find_units(foreground: MASK_TYPE, y: int) -> list[tuple[SpeedUnit, int, float]]:
    found = []
    for unit, layout in UNIT_LAYOUTS.items():
        _, offset, width = layout[-1]
        for x in range(900, DATA_WIDTH - offset - width):
            if not np.any(foreground[y + 3 : y + 27, x + 3 : x + 8]):
                continue
            score = unit_at(foreground, unit, x, y)
            if score >= 0.6:
                found.append((unit, x, score))
    found.sort(key=lambda item: -item[2])
    selected: list[tuple[SpeedUnit, int, float]] = []
    for match in found:
        if all(abs(match[1] - item[1]) >= 20 for item in selected):
            selected.append(match)
    return sorted(selected, key=lambda item: item[1])


def digit_at(frame: FLOAT_FRAME_TYPE, x: int, y: int) -> tuple[str, float]:
    if x < 0:
        return "", 0.0
    region = 1 - frame[y : y + GLYPH_HEIGHT, x : x + 19] / 255.0

    def score(char: str) -> float:
        mask = NUMBERS[char].mask
        return float(region[mask].sum() / np.count_nonzero(mask | (region > 0.5)))

    return max(((char, score(char)) for char in "0123456789"), key=lambda item: item[1])


def find_digits(frame: FLOAT_FRAME_TYPE, unit_x: int, y: int) -> list[GlyphPosition]:
    candidates = [(x, *digit_at(frame, x, y)) for x in range(unit_x - 36, unit_x - 25)]
    x, char, score = max(candidates, key=lambda item: item[2])
    if score < 0.55:
        return []
    digits = [GlyphPosition("speed", char, x)]
    for _ in range(2):
        candidates = [
            (position, *digit_at(frame, position, y))
            for position in range(x - 23, x - 18)
        ]
        position, char, score = max(candidates, key=lambda item: item[2])
        if score < 0.55:
            break
        digits.append(GlyphPosition("speed", char, position))
        x = position
    return list(reversed(digits))


def find_icon(
    foreground: MASK_TYPE, icon: str, digit_x: int, y: int
) -> tuple[GlyphPosition, int, float] | None:
    template = speed_template(icon)
    width = template.shape[1]
    best = None
    for x in range(digit_x - 105, digit_x - 25):
        if x < 0 or x + width >= DATA_WIDTH:
            continue
        for icon_y in range(
            max(0, y - 2), min(y + 3, len(foreground) - GLYPH_HEIGHT + 1)
        ):
            region = foreground[icon_y : icon_y + GLYPH_HEIGHT, x : x + width].reshape(
                GLYPH_HEIGHT, width
            )
            score = template_score(template, region)
            if score >= (0.5 if icon == "car" else 0.4) and (
                best is None or score > best[2]
            ):
                best = (GlyphPosition("speed", icon, x), icon_y, score)
    return best


def detect_speeds(frame: FLOAT_FRAME_TYPE, y: int = GLYPH_Y) -> SpeedDetection:
    foreground = np.asarray(np.all(frame < 127.5, axis=2), dtype=bool).reshape(
        frame.shape[0], frame.shape[1]
    )
    alignments = []
    for candidate_y in range(
        max(0, y - 2), min(y + 3, len(foreground) - GLYPH_HEIGHT + 1)
    ):
        units = find_units(foreground, candidate_y)
        if units:
            alignments.append(
                (
                    sum(unit[2] for unit in units),
                    -abs(candidate_y - y),
                    candidate_y,
                    units,
                )
            )
    if not alignments:
        return SpeedDetection([], [])
    _, _, y, units = max(alignments, key=lambda item: item[:2])
    readings: list[SpeedReading] = []
    glyphs: list[tuple[GlyphPosition, int]] = []
    used_icons: set[int] = set()
    for unit, unit_x, _ in units:
        layout = UNIT_LAYOUTS[unit]
        digits = find_digits(frame, unit_x, y)
        first_digit = digits[0].x if digits else unit_x - 32
        kind: SpeedKind | None = None
        icon = None
        for name in ICONS:
            found = find_icon(foreground, name, first_digit, y)
            if found is not None and all(abs(found[0].x - x) >= 10 for x in used_icons):
                if icon is None or found[2] > icon[2]:
                    icon = found
                    kind = "bike" if name == "bicycle" else "vehicle"
        if kind is None and (
            (readings and readings[-1].kind == "bike")
            or (not readings and first_digit >= 1200)
        ):
            kind = "vehicle"
        field = (
            "bike_speed"
            if kind == "bike"
            else "vehicle_speed"
            if kind == "vehicle"
            else "speed"
        )
        if icon is not None:
            used_icons.add(icon[0].x)
            glyphs.append((GlyphPosition(field, icon[0].char, icon[0].x), icon[1]))
        glyphs.extend(
            (GlyphPosition(field, digit.char, digit.x), y) for digit in digits
        )
        glyphs.extend(
            (GlyphPosition(field, char, unit_x + offset), y)
            for char, offset, _ in layout
        )
        if digits:
            readings.append(
                SpeedReading(int("".join(d.char for d in digits)), unit, kind)
            )
    return SpeedDetection(readings, glyphs)
