import os
from datetime import datetime
from decimal import Decimal
from typing import Dict

import numpy as np
import pandas as pd
from PIL import Image
from PIL.Image import Image as ImageType

from ..common import image_frame
from ..rct2gpx import (
    FLOAT_FRAME_TYPE,
    EmbeddedData,
    StateMachine,
    parsed_stacked_frames,
)


def load_example(file_name: str) -> ImageType:
    current_dir = os.path.dirname(__file__)
    file_path = os.path.join(current_dir, "parse_stacked_frames", file_name)
    return Image.open(file_path)


def test_parsed_stacked_frames() -> None:
    state_machine = StateMachine()
    dir = "v0_20230311_205904"
    stacked_frames: Dict[int, FLOAT_FRAME_TYPE] = {}
    for i, f in enumerate(["data_0.png", "data_6.png"]):
        img = load_example(f"{dir}/{f}")
        stacked_frames[i] = image_frame(img).astype(np.float64)
    selected_y = 0
    result, summary_stats = parsed_stacked_frames(
        state_machine, selected_y, stacked_frames
    )
    assert isinstance(result, dict)
    assert isinstance(summary_stats, pd.Series)

    assert result[0] == EmbeddedData(
        datetime=datetime(2023, 3, 11, 12, 59, 2),
        latitude=Decimal("47.64850"),
        longitude=Decimal("-122.16449"),
        bike_speed=None,
        bike_speed_unit=None,
        vehicle_speed=None,
        vehicle_speed_unit=None,
        speeds=[{"value": 19, "unit": "MPH"}],
    )

    assert result[1] == EmbeddedData(
        datetime=datetime(2023, 3, 11, 12, 59, 3),
        latitude=Decimal("47.64858"),
        longitude=Decimal("-122.16449"),
        bike_speed=None,
        bike_speed_unit=None,
        vehicle_speed=None,
        vehicle_speed_unit=None,
        speeds=[{"value": 19, "unit": "MPH"}],
    )


def test_parsed_stacked_frames_v1() -> None:
    state_machine = StateMachine(use_parity=True)
    dir = "v1_20250601_182753"
    stacked_frames: Dict[int, FLOAT_FRAME_TYPE] = {}
    for i, f in enumerate(["data_0.png"]):
        img = load_example(f"{dir}/{f}")
        stacked_frames[i] = image_frame(img).astype(np.float64)
    selected_y = -1
    result, summary_stats = parsed_stacked_frames(
        state_machine, selected_y, stacked_frames
    )
    assert isinstance(result, dict)
    assert isinstance(summary_stats, pd.Series)

    assert result[0] == EmbeddedData(
        datetime=datetime(2025, 6, 1, 14, 27, 52),
        latitude=Decimal("40.81531"),
        longitude=Decimal("-73.96433"),
        bike_speed=16,
        bike_speed_unit="KM/H",
        vehicle_speed=None,
        vehicle_speed_unit=None,
        speeds=[],
    )
