import os
from typing import Dict

import numpy as np
from PIL import Image

from .common import (
    FLOAT_FRAME_TYPE,
    FLOAT_VIDEO_TYPE,
    FRAME_MASK_TYPE,
    SCORE_TYPE,
    image_frame,
)

BASE_PATH = os.path.dirname(__file__)


class Character:
    def __init__(self, char: str, directory: str = "data") -> None:
        if char == ".":
            char = "dot"
        self.path = os.path.join(BASE_PATH, directory, f"{char}.png")
        with Image.open(self.path) as image:
            self.array = image_frame(image)
        self.mask = ((1 - 1.0 * self.array / 255) > 0.5).reshape(self.array.shape)
        self.mask_2d = np.asarray(np.any(self.mask, axis=2), dtype=bool).reshape(
            self.array.shape[0], self.array.shape[1]
        )
        self.mask_4d = self.mask.reshape(1, *self.mask.shape)

    def score_frame(self, frame: FLOAT_FRAME_TYPE) -> float:
        union_mask: FRAME_MASK_TYPE = np.asarray(
            np.logical_or(self.mask, frame > 0.5), dtype=bool
        ).reshape(self.mask.shape)
        return 1.0 * int(frame[self.mask].sum()) / int(union_mask.sum())

    def score_video(self, frame: FLOAT_VIDEO_TYPE) -> SCORE_TYPE:
        mask_4d = np.tile(self.mask_4d, (frame.shape[0], 1, 1, 1)).reshape(
            frame.shape[0], self.mask.shape[0], self.mask.shape[1], self.mask.shape[2]
        )
        union_mask = np.asarray(
            np.logical_or(mask_4d, frame > 0.5), dtype=bool
        ).reshape(mask_4d.shape)
        numerator = np.asarray((frame * mask_4d).sum(axis=(1, 2, 3)), dtype=np.float64)
        denominator = np.asarray(union_mask.sum(axis=(1, 2, 3)), dtype=np.float64)
        return (1.0 * numerator / denominator).reshape(frame.shape[0])


class FixedScore(Character):
    def __init__(self, score: float) -> None:
        self.score = score

    def score_frame(self, frame: FLOAT_FRAME_TYPE) -> float:
        return self.score

    def score_video(self, frame: FLOAT_VIDEO_TYPE) -> SCORE_TYPE:
        return np.full(frame.shape[0], self.score, dtype=np.float64)


NUMBERS = {str(x): Character(str(x)) for x in range(10)}
GARMIN = {char: Character(char, "data/garmin") for char in "GARMIN"}
NEGATIVE_NUMBERS_OR_PERIOD = {**NUMBERS, ".": Character("."), " ": FixedScore(0.6)}
NUMBERS_OR_PERIOD = {**NUMBERS, ".": Character(".")}

_number_shapes = {k: v.array.shape for k, v in NUMBERS.items()}
if len(set(_number_shapes.values())) > 1:
    formatted_output = "\n".join(f"{k} = {v}" for k, v in _number_shapes.items())
    raise ValueError(
        f"Numerical characters are not a consistent shape:\n{formatted_output}"
    )

NUMBERS_SHAPE = list(set(_number_shapes.values()))[0]

NEGATIVE = Character("-")
NEGATIVE_OR_NUMBER: Dict[str, Character] = {
    **NUMBERS,
    "-": NEGATIVE,
    " ": FixedScore(0.6),
}
NEGATIVE_OR_NOTHING: Dict[str, Character] = {
    "-": NEGATIVE,
    "": FixedScore(0.6),
}
