import csv
import sys
from pathlib import Path
from xml.etree import ElementTree

import exif  # type: ignore[import-untyped]
import ffmpeg  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
from PIL import Image

from .. import rct2gpx
from ..alphabet import NUMBERS
from ..common import DATA_Y, FLOAT_FRAME_TYPE, image_frame
from ..masking import DetectedGlyph, glyph_mask, render_mask
from ..speeds import (
    DIGIT_DATA,
    SPEED_DATA,
    SPEED_TEMPLATES,
    SpeedKind,
    detect_speeds,
    speed_template,
)
from ..text_format import SpeedUnit, StateMachine

FIXTURES = Path(__file__).parent / "parse_stacked_frames"


def fixture(path: str) -> FLOAT_FRAME_TYPE:
    with Image.open(FIXTURES / path) as image:
        return image_frame(image).astype(np.float64)


@pytest.mark.parametrize(
    "path,y,value,unit,kind,icon,positions",
    [
        (
            "v1_20250601_182753/data_0.png",
            4,
            16,
            "KM/H",
            "bike",
            "bicycle",
            [1015, 1037, 1067, 1090, 1117, 1134],
        ),
    ],
)
def test_speeds_and_masks(
    path: str,
    y: int,
    value: int,
    unit: SpeedUnit,
    kind: SpeedKind,
    icon: str,
    positions: list[int],
) -> None:
    source = fixture(path)
    detected = detect_speeds(source, y)
    assert [(s.value, s.unit, s.kind) for s in detected.readings] == [
        (value, unit, kind)
    ]
    assert [g.char for g, _ in detected.glyphs if g.char == icon] == [icon]
    assert [g.x for g, _ in detected.glyphs if g.char != icon] == positions
    mask = np.asarray(render_mask(DetectedGlyph(g, gy) for g, gy in detected.glyphs))
    assert not np.any(mask[:, :968])
    assert np.any(mask[:, 968])
    assert np.any(mask[DATA_Y + y : DATA_Y + y + 30, 1000:1200])
    for glyph, glyph_y in detected.glyphs:
        width = glyph_mask(glyph.char, glyph.field).width
        foreground = source[glyph_y : glyph_y + 30, glyph.x : glyph.x + width, 0] < 150
        masked = (
            mask[DATA_Y + glyph_y : DATA_Y + glyph_y + 30, glyph.x : glyph.x + width]
            > 0
        )
        assert np.sum(masked & foreground) / np.sum(foreground) >= 0.9
        if glyph.char in ("bicycle", "car"):
            assert not np.all(masked)


@pytest.mark.parametrize("frame", [0, 6])
def test_unrecognized_trailing_shape_is_not_a_car(frame: int) -> None:
    source = fixture(f"v0_20230311_205904/data_{frame}.png")
    detected = detect_speeds(source, 5)
    assert [(s.value, s.unit, s.kind) for s in detected.readings] == [(19, "MPH", None)]
    assert not any(g.char == "car" for g, _ in detected.glyphs)
    assert [g.x for g, _ in detected.glyphs] == [995, 1016, 1048, 1078, 1100]
    mask = np.asarray(render_mask(DetectedGlyph(g, y) for g, y in detected.glyphs))
    assert not np.any(mask[:, 1150:1180])


@pytest.mark.parametrize(
    "path,y,icon_region,value,unit",
    [
        ("v1_20250601_182753/data_0.png", 4, (970, 1008), 16, "KM/H"),
    ],
)
def test_speed_without_icon_is_returned_as_unidentified(
    path: str, y: int, icon_region: tuple[int, int], value: int, unit: SpeedUnit
) -> None:
    source = fixture(path)
    source[:, icon_region[0] : icon_region[1]] = 255
    detected = detect_speeds(source, y)
    assert [(s.value, s.unit, s.kind) for s in detected.readings] == [
        (value, unit, None)
    ]
    assert all(g.char not in ("bicycle", "car") for g, _ in detected.glyphs)
    results, _ = rct2gpx.parsed_stacked_frames(StateMachine(y == 4), y - 5, {0: source})
    assert results[0]["bike_speed"] is None
    assert results[0]["vehicle_speed"] is None
    assert results[0]["speeds"] == [{"value": value, "unit": unit}]


def test_speeds_are_optional_and_do_not_affect_data_parsing() -> None:
    source = fixture("v0_20230311_205904/data_0.png")
    source[:, 975:] = 255
    geometry: dict[int, list[DetectedGlyph]] = {}
    results, _ = rct2gpx.parsed_stacked_frames(StateMachine(), 0, {0: source}, geometry)
    assert list(results) == [0]
    assert results[0]["bike_speed"] is None
    assert results[0]["bike_speed_unit"] is None
    assert results[0]["vehicle_speed"] is None
    assert results[0]["vehicle_speed_unit"] is None
    assert results[0]["speeds"] == []
    assert not np.any(np.asarray(render_mask(geometry[0]))[:, 978:])


@pytest.mark.parametrize("unit,reference", [("MPH", "M"), ("KM/H", "K")])
def test_bike_speed_exif_uses_standard_unit_references(
    tmp_path: Path, unit: SpeedUnit, reference: str
) -> None:
    source = fixture("v1_20250601_182753/data_0.png")
    data, _ = rct2gpx.parsed_stacked_frames(StateMachine(True), -1, {0: source})
    data[0]["bike_speed"] = 0
    data[0]["bike_speed_unit"] = unit
    jpeg = tmp_path / "frame.jpg"
    Image.new("RGB", (20, 20)).save(jpeg)
    image = exif.Image(jpeg.read_bytes())
    rct2gpx.add_speed_exif(image, data[0])
    assert image.gps_speed == 0
    assert image.gps_speed_ref == reference


@pytest.mark.parametrize(
    "bike,unit,vehicle,reference",
    [(16, "KM/H", None, "K"), (0, "MPH", 19, "M"), (None, None, 19, None)],
)
def test_full_frame_exif_writes_only_identified_bicycle_speed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    bike: int | None,
    unit: SpeedUnit | None,
    vehicle: int | None,
    reference: str | None,
) -> None:
    source = fixture("v1_20250601_182753/data_0.png")
    parsed, _ = rct2gpx.parsed_stacked_frames(StateMachine(True), -1, {0: source})
    data = parsed[0]
    data["bike_speed"] = bike
    data["bike_speed_unit"] = unit
    data["vehicle_speed"] = vehicle
    data["vehicle_speed_unit"] = "MPH" if vehicle is not None else None
    jpeg = tmp_path / "source.jpg"
    Image.new("RGB", (20, 20)).save(jpeg)

    class FFmpegInput:
        def __init__(self) -> None:
            self.output_path = ""

        def filter(self, name: str, expression: str) -> "FFmpegInput":
            assert name == "select" and expression == "eq(n,0)"
            return self

        def output(
            self, path: str, vframes: int, format: str, vcodec: str, fps_mode: str
        ) -> "FFmpegInput":
            assert (vframes, format, vcodec, fps_mode) == (
                1,
                "image2",
                "mjpeg",
                "passthrough",
            )
            self.output_path = path
            return self

        def run(self, capture_stdout: bool, quiet: bool) -> tuple[bytes, bytes]:
            assert capture_stdout and quiet
            target = Path(self.output_path % 1)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(jpeg.read_bytes())
            return b"", b""

    monkeypatch.setattr(ffmpeg, "input", lambda path: FFmpegInput())
    rct2gpx.extract_full_frames(
        str(tmp_path / "footage.mp4"), rct2gpx.add_heading(parsed), str(tmp_path)
    )
    output = tmp_path / "footage" / "20250601_142752.jpg"
    image = exif.Image(output.read_bytes())
    if bike is None:
        assert "gps_speed" not in image.list_all()
        assert "gps_speed_ref" not in image.list_all()
    else:
        assert image.gps_speed == bike
        assert image.gps_speed_ref == reference
    assert image.gps_latitude_ref == "N"
    assert image.gps_longitude_ref == "W"


def test_both_speed_types_can_be_detected_independently() -> None:
    source = speed_overlay("car_20240630.png")
    bike = fixture("v1_20250601_182753/data_0.png")
    source[:, 970:1160] = bike[:, 970:1160]
    detected = detect_speeds(source)
    assert [(s.value, s.unit, s.kind) for s in detected.readings] == [
        (16, "KM/H", "bike"),
        (19, "MPH", "vehicle"),
    ]
    assert sum(g.char == "car" for g, _ in detected.glyphs) == 1
    assert sum(g.char == "bicycle" for g, _ in detected.glyphs) == 1


def speed_overlay(path: str) -> FLOAT_FRAME_TYPE:
    frame = np.full((40, 1450, 3), 255.0)
    frame[:, 950:1420] = fixture(path)
    return frame


@pytest.mark.parametrize(
    "path,bike,vehicle,unit,icon_x",
    [
        ("car_20240630.png", 5, 19, "MPH", 1164),
        ("car_20250520.png", 28, 48, "KM/H", 1200),
        ("car_20250601.png", 0, 9, "KM/H", 1158),
        ("car_retained_20240630.png", 0, 26, "MPH", None),
    ],
)
def test_real_car_glyphs_and_retained_speeds(
    path: str, bike: int, vehicle: int, unit: SpeedUnit, icon_x: int | None
) -> None:
    source = speed_overlay(path)
    detected = detect_speeds(source)
    assert [(s.value, s.unit, s.kind) for s in detected.readings] == [
        (bike, unit, "bike"),
        (vehicle, unit, "vehicle"),
    ]
    cars = [(g.x, y) for g, y in detected.glyphs if g.char == "car"]
    assert cars == ([] if icon_x is None else [(icon_x, 4)])
    assert all(g.field == "vehicle_speed" for g, _ in detected.glyphs if g.x >= 1158)
    mask = np.asarray(render_mask(DetectedGlyph(g, y) for g, y in detected.glyphs))
    for glyph, y in detected.glyphs:
        width = glyph_mask(glyph.char, glyph.field).width
        foreground = source[y : y + 30, glyph.x : glyph.x + width, 0] < 150
        masked = mask[DATA_Y + y : DATA_Y + y + 30, glyph.x : glyph.x + width] > 0
        assert np.sum(masked & foreground) / np.sum(foreground) >= 0.9
    if icon_x is not None:
        assert np.any(mask[DATA_Y + 4 : DATA_Y + 34, icon_x : icon_x + 56])
        source[:, icon_x : icon_x + 56] = 255
        without_icon = detect_speeds(source)
        assert [(s.value, s.unit, s.kind) for s in without_icon.readings] == [
            (bike, unit, "bike"),
            (vehicle, unit, "vehicle"),
        ]
        assert not any(g.char == "car" for g, _ in without_icon.glyphs)
        source = speed_overlay(path)
        source[:, 950 : icon_x - 5] = 255
        vehicle_only = detect_speeds(source)
        assert [(s.value, s.unit, s.kind) for s in vehicle_only.readings] == [
            (vehicle, unit, "vehicle")
        ]
        source[:, icon_x : icon_x + 56] = 255
        retained_only = detect_speeds(source)
        assert [(s.value, s.unit, s.kind) for s in retained_only.readings] == [
            (vehicle, unit, "vehicle")
        ]
    else:
        assert not np.any(mask[DATA_Y + 4 : DATA_Y + 34, 1160:1220])


def test_glyphless_historical_speed_remains_unidentified() -> None:
    source = speed_overlay("speed_glyphless_20230527.png")
    detected = detect_speeds(source)
    assert [(s.value, s.unit, s.kind) for s in detected.readings] == [(0, "MPH", None)]
    assert not any(g.char in ("bicycle", "car") for g, _ in detected.glyphs)
    assert all(g.field == "speed" for g, _ in detected.glyphs)


def test_speed_templates_match_extracted_glyphs() -> None:
    seen = set()
    for path in (
        "car_20240630.png",
        "car_20250520.png",
        "car_20250601.png",
        "car_retained_20240630.png",
        "speed_digits_20250601.png",
    ):
        source = speed_overlay(path)
        detected = detect_speeds(source)
        for glyph, y in detected.glyphs:
            template = speed_template(glyph.char)
            foreground = (
                source[y : y + 30, glyph.x : glyph.x + template.shape[1], 0] < 150
            )
            score = np.sum(template & foreground) / np.sum(template | foreground)
            assert score >= (0.88 if glyph.char == "/" else 0.9), (path, glyph, score)
            seen.add(glyph.char)
    assert set("0123456789MPHK/") | {"bicycle", "car"} <= seen


def test_speed_templates_are_packaged_pngs() -> None:
    widths = {char: 19 for char in "0123456789"}
    widths.update(
        {"M": 23, "P": 20, "H": 22, "K": 22, "/": 14, "bicycle": 35, "car": 56}
    )
    assert set(SPEED_TEMPLATES) == set(widths)
    for char, width in widths.items():
        is_digit = char.isdigit()
        data_dir = DIGIT_DATA if is_digit else SPEED_DATA
        with data_dir.joinpath(SPEED_TEMPLATES[char]).open("rb") as stream:
            with Image.open(stream) as image:
                assert image.format == "PNG"
                data = np.asarray(image.convert("L"))
        assert data.shape == (30, width)
        assert set(np.unique(data)) == {0, 255}
        assert np.array_equal(speed_template(char), data < 127.5)
        if is_digit:
            assert np.array_equal(
                speed_template(char), np.any(NUMBERS[char].mask, axis=2)
            )
            assert not SPEED_DATA.joinpath(SPEED_TEMPLATES[char]).is_file()


def test_retained_vehicle_speed_is_returned_and_masked() -> None:
    source = fixture("v0_20230311_205904/data_0.png")
    source[:, 975:] = 255
    source[:, 975:1420] = fixture("car_retained_20240630.png")[:, 25:]
    geometry: dict[int, list[DetectedGlyph]] = {}
    results, _ = rct2gpx.parsed_stacked_frames(StateMachine(), 0, {0: source}, geometry)
    assert results[0]["bike_speed"] == 0
    assert results[0]["bike_speed_unit"] == "MPH"
    assert results[0]["vehicle_speed"] == 26
    assert results[0]["vehicle_speed_unit"] == "MPH"
    assert results[0]["speeds"] == []
    assert not any(g.position.char == "car" for g in geometry[0])
    assert any(g.position.field == "vehicle_speed" for g in geometry[0])
    extensions = rct2gpx.speed_extensions(results[0])
    vehicle = next(
        element for element in extensions if element.tag.endswith("vehicle_speed")
    )
    assert vehicle.text == "26" and vehicle.get("unit") == "MPH"


def test_speed_outputs_preserve_units_in_csv_and_gpx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = fixture("v0_20230311_205904/data_0.png")
    source[:, 975:] = 255
    source[:, 975:1420] = fixture("car_20240630.png")[:, 25:]
    source[:, 975:1159] = 255
    bike = fixture("v1_20250601_182753/data_0.png")
    bike[:, 970:1008] = 255
    parsed, _ = rct2gpx.parsed_stacked_frames(StateMachine(), 0, {0: source})
    generic, _ = rct2gpx.parsed_stacked_frames(StateMachine(True), -1, {1: bike})
    known_bike, _ = rct2gpx.parsed_stacked_frames(
        StateMachine(True), -1, {2: fixture("v1_20250601_182753/data_0.png")}
    )
    parsed.update(generic)
    parsed.update(known_bike)
    monkeypatch.setattr(rct2gpx, "get_ffmpeg_version", lambda: [7])

    def parse(
        mp4_path: str,
        write_stacked_frames: bool = False,
        output_directory: str = "",
        mask_geometry: dict[int, list[DetectedGlyph]] | None = None,
    ) -> tuple[dict[int, rct2gpx.EmbeddedData], "pd.Series[float]"]:
        return parsed, pd.Series(dtype=float)

    monkeypatch.setattr(rct2gpx, "fast_parse", parse)
    path = tmp_path / "footage.mp4"
    path.touch()
    monkeypatch.setattr(
        sys, "argv", ["rct2gpx", str(path), "--types", "gpx", "--types", "csv"]
    )
    rct2gpx.main()

    with (tmp_path / "footage.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["vehicle_speed"] == "19"
    assert rows[0]["vehicle_speed_unit"] == "MPH"
    assert rows[0]["bike_speed"] == ""
    assert rows[0]["bike_speed_unit"] == ""
    assert rows[1]["speeds"] == "16 KM/H"
    assert rows[2]["bike_speed"] == "16"
    assert rows[2]["bike_speed_unit"] == "KM/H"
    root = ElementTree.parse(tmp_path / "footage.gpx")
    namespace = {
        "g": "http://www.topografix.com/GPX/1/1",
        "r": rct2gpx.SPEED_NAMESPACE,
        "gpxtpx": rct2gpx.GARMIN_SPEED_NAMESPACE,
    }
    points = root.findall(".//g:trkpt", namespace)
    vehicle = points[0].find("g:extensions/r:vehicle_speed", namespace)
    assert vehicle is not None and vehicle.text == "19" and vehicle.get("unit") == "MPH"
    unidentified = points[1].find("g:extensions/r:speed", namespace)
    assert (
        unidentified is not None
        and unidentified.text == "16"
        and unidentified.get("unit") == "KM/H"
    )
    known = points[2].find("g:extensions/r:bike_speed", namespace)
    assert known is not None and known.text == "16" and known.get("unit") == "KM/H"
    standard_speed = points[2].find(
        "g:extensions/gpxtpx:TrackPointExtension/gpxtpx:speed", namespace
    )
    assert standard_speed is not None and standard_speed.text is not None
    assert float(standard_speed.text) == pytest.approx(4.444444)
    assert (
        points[0].find(
            "g:extensions/gpxtpx:TrackPointExtension/gpxtpx:speed", namespace
        )
        is None
    )
