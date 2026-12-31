import datetime as dt
from dataclasses import dataclass
from decimal import Decimal
from typing import Dict, List, Literal, Optional, Tuple, TypedDict

import numpy as np

from .alphabet import (
    GARMIN,
    NEGATIVE_NUMBERS_OR_PERIOD,
    NEGATIVE_OR_NOTHING,
    NEGATIVE_OR_NUMBER,
    NUMBERS,
    NUMBERS_OR_PERIOD,
    Character,
)
from .common import CHAR_WIDTHS, FLOAT_FRAME_TYPE, GLYPH_HEIGHT, GLYPH_X, GLYPH_Y

GARMIN_X = 12
GARMIN_GLYPHS = {
    char: (offset, GARMIN[char].array.shape[1])
    for char, offset in zip("GARMIN", (0, 32, 64, 96, 135, 148))
}
GARMIN_MIN_SCORE = 0.65
GARMIN_MIN_GLYPH_SCORE = 0.5
GARMIN_ALIGNMENT_SCORE = 0.8

SpeedUnit = Literal["MPH", "KM/H"]


class Speed(TypedDict):
    value: int
    unit: SpeedUnit


class _BaseEmbeddedData(TypedDict):
    datetime: dt.datetime
    latitude: Optional[Decimal]
    longitude: Optional[Decimal]


class EmbeddedData(_BaseEmbeddedData, total=False):
    bike_speed: Optional[int]
    bike_speed_unit: Optional[SpeedUnit]
    vehicle_speed: Optional[int]
    vehicle_speed_unit: Optional[SpeedUnit]
    speeds: list[Speed]


@dataclass(frozen=True)
class GlyphPosition:
    field: str
    char: str
    x: int


@dataclass(frozen=True)
class DetectedGlyph:
    position: GlyphPosition
    y: int


class GarminStateMachine:
    def __init__(self, x: int = GARMIN_X, y: int = GLYPH_Y) -> None:
        self.reset(x, y)

    def reset(self, x: int, y: int) -> None:
        self.x = x
        self.y = y
        self.position = 0
        self.glyphs: list[DetectedGlyph] = []

    def get_alphabet(self) -> dict[str, Character]:
        if self.is_complete():
            return {}
        char = "GARMIN"[self.position]
        return {char: GARMIN[char]}

    def get_next_offset(self) -> int:
        char = "GARMIN"[self.position]
        return self.x + GARMIN_GLYPHS[char][0]

    def append(self, char: str) -> None:
        if char not in self.get_alphabet():
            raise ValueError(f"Unexpected GARMIN character: {char!r}")
        self.glyphs.append(
            DetectedGlyph(GlyphPosition("garmin", char, self.get_next_offset()), self.y)
        )
        self.position += 1

    def is_complete(self) -> bool:
        return self.position == len(GARMIN_GLYPHS)

    @staticmethod
    def score_glyph(
        frame: FLOAT_FRAME_TYPE, char: str, x: int, y: int
    ) -> tuple[int, int]:
        template = GARMIN[char].mask_2d
        width = template.shape[1]
        region = np.all(
            frame[y : y + GLYPH_HEIGHT, x : x + width] < 127.5, axis=2
        ).reshape(GLYPH_HEIGHT, width)
        return int(np.count_nonzero(template & region)), int(
            np.count_nonzero(template | region)
        )

    def detect(self, frame: FLOAT_FRAME_TYPE) -> list[DetectedGlyph]:
        expected_x, expected_y = self.x, self.y
        if frame.shape[1] < expected_x + GARMIN_GLYPHS["N"][0] + GARMIN_GLYPHS["N"][1]:
            return []
        best_common, best_combined = self.score_glyph(
            frame, "G", expected_x, expected_y
        )
        best_score = best_common / best_combined
        best_position = (expected_x, expected_y)
        if best_score < GARMIN_ALIGNMENT_SCORE:
            for dy in range(-2, 2):
                for dx in range(-2, 3):
                    if dx == dy == 0:
                        continue
                    x, y = expected_x + dx, expected_y + dy
                    if y < 0 or y + GLYPH_HEIGHT > frame.shape[0]:
                        continue
                    common, combined = self.score_glyph(frame, "G", x, y)
                    score = common / combined
                    if score > best_score:
                        best_score = score
                        best_common, best_combined = common, combined
                        best_position = (x, y)
        if best_score < GARMIN_MIN_GLYPH_SCORE:
            return []

        self.reset(*best_position)
        intersection = union = 0
        while not self.is_complete():
            alphabet = self.get_alphabet()
            char = next(iter(alphabet))
            if char == "G":
                common, combined = best_common, best_combined
            else:
                common, combined = self.score_glyph(
                    frame, char, self.get_next_offset(), self.y
                )
            if common / combined < GARMIN_MIN_GLYPH_SCORE:
                self.glyphs.clear()
                return []
            intersection += common
            union += combined
            self.append(char)
        if intersection / union < GARMIN_MIN_SCORE:
            self.glyphs.clear()
            return []
        return self.glyphs


class ValueStateMachine:
    def __init__(self) -> None:
        self.chars: List[str] = []
        self.alphabet_by_position: List[str] = []
        self.position = 0
        self.offset = 0
        self.offset_history: List[int] = []
        self.force_numbers = False

    def reset(self) -> None:
        self.chars = []
        self.position = 0
        self.offset = 0
        self.offset_history = []
        self.force_numbers = False

    def __repr__(self) -> str:
        return f"<{type(self).__name__} chars={self.chars} position={self.position} offset={self.offset}>"

    def __str__(self) -> str:
        return "".join(self.chars)

    def append(self, char: str, offset: int) -> None:
        if char.isdigit() or char == "-":
            self.force_numbers = True
        self.chars.append(char)
        if char == ".":
            while self.alphabet_by_position[self.position] != "PERIOD":
                self.chars.append("")
                self.position += 1
        self.position += 1
        if self.position > len(self.alphabet_by_position):
            raise ValueError(f"Unexpected character: {char} {type(self)}")
        self.offset += offset
        if char in NUMBERS:
            self.offset_history.append(self.offset)
        if CHAR_WIDTHS[char] > 0:
            self.offset += CHAR_WIDTHS[char] + 2

    def is_complete(self) -> bool:
        return self.position >= len(self.alphabet_by_position)

    def get_alphabet(
        self, implicit: Optional[List[Tuple[str, int]]] = None, parity: int = 0
    ) -> Dict[str, Character]:
        while True:
            if self.position >= len(self.alphabet_by_position):
                return {}
            alphabet = self.alphabet_by_position[self.position]
            if alphabet == "NUMBER":
                return NUMBERS
            elif alphabet == "NEGATIVE_OR_NUMBER":
                if self.force_numbers:
                    return NUMBERS
                return NEGATIVE_OR_NUMBER
            elif alphabet == "NUMBER_OR_PERIOD":
                if self.force_numbers:
                    return NUMBERS_OR_PERIOD
                return NEGATIVE_NUMBERS_OR_PERIOD
            elif alphabet == "NEGATIVE_OR_NOTHING":
                return NEGATIVE_OR_NOTHING
            elif alphabet == "PERIOD":
                if implicit is not None:
                    implicit.append((".", self.offset + parity))
                self.append(".", 0)
            elif alphabet == "SLASH":
                if implicit is not None:
                    implicit.append(("/", self.offset + parity))
                self.append("/", 0)
            elif alphabet == "COLON":
                if implicit is not None:
                    implicit.append((":", self.offset + parity))
                self.append(":", 0)
            elif alphabet == "SPACE":
                self.append(" ", 0)
            else:
                raise Exception("Unexpected alphabet")


class DateTime(ValueStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.alphabet_by_position = [
            "NUMBER",
            "NUMBER",
            "NUMBER",
            "NUMBER",
            "SLASH",
            "NUMBER",
            "NUMBER",
            "SLASH",
            "NUMBER",
            "NUMBER",
            "SPACE",
            "NUMBER",
            "NUMBER",
            "COLON",
            "NUMBER",
            "NUMBER",
            "COLON",
            "NUMBER",
            "NUMBER",
            "SPACE",
        ]

    def result(self) -> dt.datetime:
        assert self.is_complete()
        return dt.datetime.strptime(str(self), "%Y/%m/%d %H:%M:%S ")


class Coordinate(ValueStateMachine):
    def __init__(self) -> None:
        super().__init__()
        self.alphabet_by_position = [
            "NEGATIVE_OR_NOTHING",
            "NEGATIVE_OR_NUMBER",
            "NUMBER_OR_PERIOD",
            "NUMBER_OR_PERIOD",
            "PERIOD",
            "NUMBER",
            "NUMBER",
            "NUMBER",
            "NUMBER",
            "NUMBER",
            "SPACE",
        ]

    def result(self) -> Decimal:
        assert self.is_complete()
        return Decimal(str(self).strip())


class StateMachine:
    fields = ("datetime", "latitude", "longitude")

    def __init__(self, use_parity: bool = False) -> None:
        self.objects: Tuple[DateTime, Coordinate, Coordinate] = (
            DateTime(),
            Coordinate(),
            Coordinate(),
        )
        self.current_object = 0
        self.use_parity = use_parity
        self.parity_bit = 1
        self.cumulative_offset = 0
        self.glyphs: List[GlyphPosition] = []
        self.garmin = GarminStateMachine()

    def get_alphabet(self) -> dict[str, Character]:
        implicit: List[Tuple[str, int]] = []
        alphabet = self.objects[self.current_object].get_alphabet(
            implicit, self.parity_bit if self.use_parity else 0
        )
        for char, offset in implicit:
            self.glyphs.append(
                GlyphPosition(
                    self.fields[self.current_object],
                    char,
                    GLYPH_X + self.cumulative_offset + offset,
                )
            )
        return alphabet

    def get_next_offset(self) -> int:
        if self.use_parity:
            offset = self.parity_bit
        else:
            offset = 0

        result = (
            GLYPH_X + self.cumulative_offset + self.objects[self.current_object].offset
        )
        return result + offset

    def append(self, char: str) -> None:
        if char not in ("", " "):
            self.glyphs.append(
                GlyphPosition(
                    self.fields[self.current_object], char, self.get_next_offset()
                )
            )
        if char.isdigit() and self.use_parity:
            offset = self.parity_bit
            self.parity_bit *= -1
        else:
            offset = 0
        self.objects[self.current_object].append(char, offset)
        self.is_complete()

    def detect_garmin(
        self, frame: FLOAT_FRAME_TYPE, y: int = GLYPH_Y
    ) -> list[DetectedGlyph]:
        self.garmin.reset(GARMIN_X, y)
        return self.garmin.detect(frame)

    def is_complete(self) -> bool:
        if (
            self.current_object < len(self.objects)
            and self.objects[self.current_object].is_complete()
        ):
            self.cumulative_offset += self.objects[self.current_object].offset
            self.current_object += 1
        if self.current_object >= len(self.objects):
            return True
        return False

    def reset(self) -> None:
        self.current_object = 0
        self.cumulative_offset = 0
        self.parity_bit = 1
        self.glyphs = []
        self.garmin.reset(GARMIN_X, GLYPH_Y)
        for obj in self.objects:
            obj.reset()

    def result(self) -> EmbeddedData:
        assert self.is_complete()
        return EmbeddedData(
            datetime=self.objects[0].result(),
            latitude=self.objects[1].result(),
            longitude=self.objects[2].result(),
            bike_speed=None,
            bike_speed_unit=None,
            vehicle_speed=None,
            vehicle_speed_unit=None,
            speeds=[],
        )
