import logging
import shutil
import sqlite3
import struct
import subprocess
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import exif  # type: ignore[import-untyped]
import ffmpeg  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageFilter, ImageOps

from .. import rct2gpx
from ..common import (
    DATA_HEIGHT,
    DATA_WIDTH,
    DATA_Y,
    FLOAT_FRAME_TYPE,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    image_frame,
)
from ..masking import (
    GARMIN_GLYPHS,
    MASK_BUFFER,
    DetectedGlyph,
    detect_garmin,
    glyph_mask,
    render_mask,
)
from ..text_format import EmbeddedData, GlyphPosition, StateMachine

FIXTURES = Path(__file__).parent / "parse_stacked_frames"


def fixture_frame(path: str) -> FLOAT_FRAME_TYPE:
    with Image.open(FIXTURES / path) as image:
        return image_frame(image).astype(np.float64)


@pytest.mark.parametrize(
    "fixture,parity,y,first_x,latitude_x,longitude_x",
    [
        ("v0_20230311_205904/data_0.png", False, 5, 214, 602, 775),
        ("v0_20230311_205904/data_6.png", False, 5, 214, 602, 775),
        ("v1_20250601_182753/data_0.png", True, 4, 215, 603, 775),
    ],
)
def test_geometry_from_stacked_frames(
    fixture: str, parity: bool, y: int, first_x: int, latitude_x: int, longitude_x: int
) -> None:
    source = fixture_frame(fixture)
    geometry: dict[int, list[DetectedGlyph]] = {}
    results, _ = rct2gpx.parsed_stacked_frames(
        StateMachine(parity), y - 5, {7: source}, geometry
    )
    assert list(results) == [7]
    glyphs = geometry[7]
    assert glyphs[0] == DetectedGlyph(GlyphPosition("datetime", "2", first_x), y)
    assert [g.position.char for g in glyphs if g.position.field == "garmin"] == list(
        "GARMIN"
    )
    assert {g.position.x for g in glyphs if g.position.field == "latitude"} >= {
        latitude_x
    }
    assert {g.position.x for g in glyphs if g.position.field == "longitude"} >= {
        longitude_x
    }
    assert (
        sum(g.position.char == "/" and g.position.field == "datetime" for g in glyphs)
        == 2
    )
    assert sum(g.position.char == ":" for g in glyphs) == 2
    assert sum(g.position.char == "." for g in glyphs) == 2
    assert all(g.position.char not in ("", " ") for g in glyphs)
    assert all(g.y == y for g in glyphs)

    mask = np.asarray(render_mask(glyphs))
    assert mask.shape == (SOURCE_HEIGHT, SOURCE_WIDTH)
    assert set(np.unique(mask)) == {0, 255}
    assert not np.any(mask[: DATA_Y + y - MASK_BUFFER])
    assert not np.any(mask[DATA_Y + y + 35 :])
    assert not np.any(mask[:, :7])
    assert np.any(mask[:, 7])
    assert not np.any(mask[:, 195 : first_x - 4])
    assert not np.any(mask[:, 590])  # Gap between timestamp and latitude.
    assert np.any(mask[:, 105])  # The buffer bridges R and M.
    assert np.any(mask[DATA_Y + y : DATA_Y + y + 30, 12:192])

    for glyph in glyphs:
        if glyph.position.char not in ("/", ":"):
            continue
        x = glyph.position.x
        foreground = source[y : y + 30, x : x + 14, 0] < 150
        expected = np.asarray(glyph_mask(glyph.position.char)) > 0
        assert foreground.any()
        assert np.sum(foreground & expected) / np.sum(foreground) >= 0.9
        assert not expected[15, 0]
    assert np.any(mask[DATA_Y + y : DATA_Y + y + 30, first_x : first_x + 19])


@pytest.mark.parametrize(
    "fixture,y",
    [
        ("v0_20230311_205904/data_0.png", 5),
        ("v0_20230311_205904/data_6.png", 5),
        ("v1_20250601_182753/data_0.png", 4),
    ],
)
def test_garmin_detection_and_mask_follow_the_logo(fixture: str, y: int) -> None:
    source = fixture_frame(fixture)
    glyphs = detect_garmin(source)
    assert [g.position.char for g in glyphs] == list("GARMIN")
    assert [g.position.x for g in glyphs] == [12, 44, 76, 108, 147, 160]
    assert all(g.position.field == "garmin" and g.y == y for g in glyphs)

    mask = np.asarray(render_mask(glyphs))
    assert set(np.unique(mask)) == {0, 255}
    assert not np.any(mask[: DATA_Y + y - MASK_BUFFER])
    assert np.any(mask[DATA_Y + y - MASK_BUFFER])
    assert not np.any(mask[DATA_Y + y + 34 :])
    assert np.any(mask[DATA_Y + y + 33])
    assert not np.any(mask[:, :7])
    assert np.any(mask[:, 7])
    assert not np.any(mask[:, 195:])
    assert np.any(mask[:, 194])
    assert np.any(mask[:, 105])

    for glyph in glyphs:
        char = glyph.position.char
        x = glyph.position.x
        width = GARMIN_GLYPHS[char][1]
        foreground = source[y : y + 30, x : x + width, 0] < 150
        assert foreground.any()
        masked = mask[DATA_Y + y : DATA_Y + y + 30, x : x + width] > 0
        assert np.all(masked[foreground])
        if char == "A":
            assert not np.all(masked)


@pytest.mark.parametrize("dx,dy", [(-1, 1), (1, -1)])
def test_garmin_detection_tracks_small_offsets(dx: int, dy: int) -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    source[:, :200] = np.roll(source[:, :200], (dy, dx), axis=(0, 1))
    glyphs = detect_garmin(source)
    assert [g.position.x for g in glyphs] == [
        12 + dx,
        44 + dx,
        76 + dx,
        108 + dx,
        147 + dx,
        160 + dx,
    ]
    assert all(g.y == 5 + dy for g in glyphs)


def test_garmin_detection_rejects_blank_partial_and_solid_regions() -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    blank = np.full_like(source, 255)
    assert not detect_garmin(blank)
    assert not detect_garmin(source[:, ::-1].reshape(source.shape))
    blank[:, :190] = 0
    assert not detect_garmin(blank)
    source[:, 155:200] = 255
    assert not detect_garmin(source)


def test_parsed_data_without_garmin_does_not_mask_branding() -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    source[:, :200] = 255
    geometry: dict[int, list[DetectedGlyph]] = {}
    results, _ = rct2gpx.parsed_stacked_frames(StateMachine(), 0, {7: source}, geometry)
    assert list(results) == [7]
    assert not any(g.position.field == "garmin" for g in geometry[7])
    assert not np.any(np.asarray(render_mask(geometry[7]))[:, :200])


def test_delimiter_masks_are_not_bounding_boxes() -> None:
    slash = np.asarray(glyph_mask("/")) > 0
    colon = np.asarray(glyph_mask(":")) > 0
    assert slash[2, 10]
    assert slash[27, 2]
    assert not slash[12, 1]
    assert colon[10, 6]
    assert colon[21, 6]
    assert not colon[15, 6]
    assert not colon[15, 13]


def test_render_clips_and_unions_overlapping_glyphs() -> None:
    glyphs = [
        DetectedGlyph(GlyphPosition("datetime", "0", -2), -2),
        DetectedGlyph(GlyphPosition("datetime", "0", -2), -2),
    ]
    mask = render_mask(glyphs, width=20, height=DATA_Y + 28)
    result = np.asarray(mask)
    assert result.shape == (DATA_Y + 28, 20)
    assert not np.any(result[: DATA_Y - 7])
    expected = np.asarray(glyph_mask("0"))
    padded = np.pad(expected, MASK_BUFFER)
    dilated = np.asarray(
        Image.fromarray(padded).filter(ImageFilter.MaxFilter(2 * MASK_BUFFER + 1))
    )
    assert np.array_equal(result[DATA_Y - 7 :, :], dilated[:35, 7:27])


def test_render_adds_five_pixel_buffer_around_glyph_edges() -> None:
    glyph = DetectedGlyph(GlyphPosition("datetime", ":", 100), 5)
    rendered = np.asarray(render_mask([glyph]))
    template = np.asarray(glyph_mask(":"))
    assert MASK_BUFFER == 5
    padded = np.pad(template, MASK_BUFFER)
    dilated = np.asarray(
        Image.fromarray(padded).filter(ImageFilter.MaxFilter(2 * MASK_BUFFER + 1))
    )
    assert np.array_equal(
        rendered[
            DATA_Y + 5 - MASK_BUFFER : DATA_Y + 5 + 30 + MASK_BUFFER,
            100 - MASK_BUFFER : 100 + template.shape[1] + MASK_BUFFER,
        ],
        dilated,
    )
    assert np.any(dilated & (padded == 0))
    assert not np.any(rendered[: DATA_Y + 5 - MASK_BUFFER])
    assert not np.any(rendered[DATA_Y + 5 + 30 + MASK_BUFFER :])
    assert not np.any(rendered[:, : 100 - MASK_BUFFER])
    assert not np.any(rendered[:, 100 + template.shape[1] + MASK_BUFFER :])


def test_masks_are_separate_and_use_frame_indices(tmp_path: Path) -> None:
    glyph = DetectedGlyph(GlyphPosition("datetime", "0", 214), 5)
    full_frame = tmp_path / "colmap" / "images" / "footage" / "frame_000007.jpg"
    full_frame.parent.mkdir(parents=True)
    full_frame.write_bytes(b"original JPEG")
    geometry = {1234567: [glyph], 7: [glyph]}

    rct2gpx.extract_masks(str(tmp_path / "footage.mp4"), geometry, str(tmp_path))

    mask_dir = tmp_path / "colmap" / "masks" / "footage"
    assert sorted(path.name for path in mask_dir.iterdir()) == [
        "frame_000007.jpg.png",
        "frame_1234567.jpg.png",
    ]
    for path in mask_dir.iterdir():
        with Image.open(path) as img:
            assert img.mode == "L"
            assert img.size == (SOURCE_WIDTH, SOURCE_HEIGHT)
            assert set(np.unique(np.asarray(img))) == {0, 255}
            assert np.asarray(img)[DATA_Y + 10, 220] == 0
            assert np.asarray(img)[0, 0] == 255
    assert full_frame.read_bytes() == b"original JPEG"


def test_masks_are_inverted_and_named_after_images(tmp_path: Path) -> None:
    glyph = DetectedGlyph(GlyphPosition("datetime", "0", 214), 5)
    geometry = {7: [glyph]}
    path = str(tmp_path / "footage.mp4")

    rct2gpx.extract_masks(path, geometry, str(tmp_path))

    mask = tmp_path / "colmap" / "masks" / "footage" / "frame_000007.jpg.png"
    assert mask.exists()
    assert not (tmp_path / "footage" / "masks").exists()
    with Image.open(mask) as image:
        assert image.mode == "L"
        assert image.size == (SOURCE_WIDTH, SOURCE_HEIGHT)
        array = np.asarray(image)
        assert set(np.unique(array)) == {0, 255}
        assert np.array_equal(array, 255 - np.asarray(render_mask([glyph])))
        assert array[DATA_Y + 5, 214] == 0
        assert array[DATA_Y + 5, 208] == 255
        assert array[DATA_Y + 10, 220] == 0


def test_empty_geometry_does_not_export_masks(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING):
        rct2gpx.extract_masks(str(tmp_path / "footage.mp4"), {}, str(tmp_path))
    assert "No parsed data updates" in caplog.text
    assert not (tmp_path / "footage").exists()


@pytest.mark.parametrize("frames", [0, 2])
def test_empty_video_or_blank_frames_do_not_crash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, frames: int
) -> None:
    path = tmp_path / "footage.mp4"
    path.touch()
    video = np.full((frames, DATA_HEIGHT, DATA_WIDTH, 3), 255, dtype=np.uint8)
    monkeypatch.setattr(rct2gpx, "transcode", lambda _: video)
    geometry: dict[int, list[DetectedGlyph]] = {}
    result, stats = rct2gpx.fast_parse(str(path), mask_geometry=geometry)
    assert not result
    assert stats.empty
    assert not geometry


def test_failed_frame_does_not_leak_geometry() -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    blank = np.full_like(source, 255)
    geometry: dict[int, list[DetectedGlyph]] = {}
    results, _ = rct2gpx.parsed_stacked_frames(
        StateMachine(), 0, {4: blank, 8: source}, geometry
    )
    assert list(results) == [8]
    assert list(geometry) == [8]


def test_state_machine_resets_geometry_and_omits_spaces() -> None:
    state = StateMachine()
    state.get_alphabet()
    state.append("2")
    state.append("0")
    assert [g.char for g in state.glyphs] == ["2", "0"]
    state.reset()
    assert state.glyphs == []
    for _ in range(14):
        state.get_alphabet()
        state.append("2")
    assert sum(g.char == "/" for g in state.glyphs) == 2
    assert sum(g.char == ":" for g in state.glyphs) == 2
    assert all(g.char != " " for g in state.glyphs)


@pytest.mark.parametrize("include_masks", [False, True])
def test_cli_masks_are_opt_in_and_separate_from_full_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, include_masks: bool
) -> None:
    path = tmp_path / "footage.mp4"
    path.touch()
    glyph = DetectedGlyph(GlyphPosition("datetime", "0", 214), 5)
    calls: list[bool] = []

    def parse(
        path: str,
        write_stacked_frames: bool = False,
        output_directory: str = "",
        mask_geometry: dict[int, list[DetectedGlyph]] | None = None,
    ) -> tuple[dict[int, EmbeddedData], "pd.Series[float]"]:
        calls.append(mask_geometry is not None)
        if mask_geometry is not None:
            mask_geometry[7] = [glyph]
        return {
            7: EmbeddedData(
                datetime=datetime(2025, 6, 1, 14, 27, 52),
                latitude=Decimal("40.81531"),
                longitude=Decimal("-73.96433"),
                bike_speed=None,
                bike_speed_unit=None,
                vehicle_speed=None,
                vehicle_speed_unit=None,
                speeds=[],
            )
        }, pd.Series(dtype=float)

    def full_frames(
        path: str,
        result: dict[int, rct2gpx.EmbeddedAndDerivedData],
        directory: str,
        colmap: bool = False,
    ) -> None:
        assert list(result) == [7]
        output = Path(directory)
        if colmap:
            output = output / "colmap" / "images" / "footage"
            output.mkdir(parents=True)
            (output / "frame_000007.jpg").write_bytes(b"paired JPEG")
        else:
            output = output / "footage"
            output.mkdir(exist_ok=True)
            (output / "timestamp.jpg").write_bytes(b"original JPEG")

    monkeypatch.setattr(rct2gpx, "get_ffmpeg_version", lambda: [7])
    monkeypatch.setattr(rct2gpx, "fast_parse", parse)
    monkeypatch.setattr(rct2gpx, "extract_full_frames", full_frames)
    args = [
        "rct2gpx",
        str(path),
        "--output-directory",
        str(tmp_path),
        "--types",
        "full_frames",
    ]
    if include_masks:
        args.extend(["--types", "masks"])
    monkeypatch.setattr(sys, "argv", args)

    rct2gpx.main()

    assert calls == [include_masks]
    assert (tmp_path / "footage" / "timestamp.jpg").read_bytes() == b"original JPEG"
    mask = tmp_path / "colmap" / "masks" / "footage" / "frame_000007.jpg.png"
    assert mask.exists() == include_masks
    assert (
        tmp_path / "colmap" / "images" / "footage" / "frame_000007.jpg"
    ).exists() == include_masks
    assert not (tmp_path / "footage.gpx").exists()


def test_masks_cli_exports_only_paired_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "footage.mp4"
    path.touch()
    glyph = DetectedGlyph(GlyphPosition("datetime", "0", 214), 5)
    data = EmbeddedData(
        datetime=datetime(2025, 6, 1, 14, 27, 52),
        latitude=Decimal("40.81531"),
        longitude=Decimal("-73.96433"),
        bike_speed=None,
        bike_speed_unit=None,
        vehicle_speed=None,
        vehicle_speed_unit=None,
        speeds=[],
    )

    def parse(
        path: str,
        write_stacked_frames: bool = False,
        output_directory: str = "",
        mask_geometry: dict[int, list[DetectedGlyph]] | None = None,
    ) -> tuple[dict[int, EmbeddedData], "pd.Series[float]"]:
        assert mask_geometry is not None
        mask_geometry[7] = [glyph]
        return {7: data}, pd.Series(dtype=float)

    def full_frames(
        path: str,
        result: dict[int, rct2gpx.EmbeddedAndDerivedData],
        directory: str,
        colmap: bool = False,
    ) -> None:
        assert colmap
        assert list(result) == [7]
        output = Path(directory) / "colmap" / "images" / "footage"
        output.mkdir(parents=True)
        (output / "frame_000007.jpg").write_bytes(b"original JPEG")

    monkeypatch.setattr(rct2gpx, "get_ffmpeg_version", lambda: [7])
    monkeypatch.setattr(rct2gpx, "fast_parse", parse)
    monkeypatch.setattr(rct2gpx, "extract_full_frames", full_frames)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rct2gpx",
            str(path),
            "--types",
            "masks",
            "--output-directory",
            str(tmp_path),
        ],
    )
    rct2gpx.main()

    assert (
        tmp_path / "colmap" / "images" / "footage" / "frame_000007.jpg"
    ).read_bytes() == b"original JPEG"
    mask = tmp_path / "colmap" / "masks" / "footage" / "frame_000007.jpg.png"
    assert mask.exists()
    assert not (tmp_path / "footage").exists()
    assert not (tmp_path / "footage.gpx").exists()


def test_empty_full_frames_does_not_invoke_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(path: str) -> None:
        pytest.fail("FFmpeg should not be called without parsed frames")

    monkeypatch.setattr(ffmpeg, "input", unexpected)
    rct2gpx.extract_full_frames(str(tmp_path / "footage.mp4"), {}, str(tmp_path))


@pytest.mark.parametrize("colmap", [False, True])
@pytest.mark.parametrize(
    "latitude,longitude,has_position",
    [
        (Decimal("47.64850"), Decimal("-122.16449"), True),
        (Decimal("0"), Decimal("-122.16449"), True),
        (Decimal("47.64850"), Decimal("0"), True),
        (None, None, False),
        (None, Decimal("-122.16449"), False),
        (Decimal("47.64850"), None, False),
        (Decimal("0"), Decimal("0"), False),
    ],
)
def test_full_frame_altitude_is_only_a_colmap_placeholder_with_coordinates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    colmap: bool,
    latitude: Decimal | None,
    longitude: Decimal | None,
    has_position: bool,
) -> None:
    source = tmp_path / "source.jpg"
    Image.new("RGB", (20, 20)).save(source)

    class FFmpegInput:
        def __init__(self) -> None:
            self.output_path = ""

        def filter(self, name: str, expression: str) -> "FFmpegInput":
            assert name == "select"
            assert expression == "eq(n,7)"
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
            target.write_bytes(source.read_bytes())
            return b"", b""

    def input_stream(path: str) -> FFmpegInput:
        return FFmpegInput()

    monkeypatch.setattr(ffmpeg, "input", input_stream)
    data = rct2gpx.EmbeddedAndDerivedData(
        datetime=datetime(2025, 6, 1, 14, 27, 52),
        latitude=latitude,
        longitude=longitude,
        heading=None,
        bike_speed=None,
        bike_speed_unit=None,
        vehicle_speed=None,
        vehicle_speed_unit=None,
        speeds=[],
    )

    rct2gpx.extract_full_frames(
        str(tmp_path / "footage.mp4"), {7: data}, str(tmp_path), colmap
    )

    if colmap:
        jpeg = tmp_path / "colmap" / "images" / "footage" / "frame_000007.jpg"
    else:
        jpeg = tmp_path / "footage" / "20250601_142752.jpg"
    image = exif.Image(jpeg.read_bytes())
    assert image.datetime_original == "2025:06:01 14:27:52"
    if colmap and has_position:
        assert image.gps_altitude == 0.0
        assert image.gps_altitude_ref == 0
    else:
        assert "gps_altitude" not in image.list_all()
        assert "gps_altitude_ref" not in image.list_all()
    if latitude is not None and (latitude or longitude):
        assert "gps_latitude" in image.list_all()
        assert image.gps_latitude_ref == "N"
    else:
        assert "gps_latitude" not in image.list_all()
    if longitude is not None and (latitude or longitude):
        assert "gps_longitude" in image.list_all()
        assert image.gps_longitude_ref == ("W" if longitude < 0 else "E")
    else:
        assert "gps_longitude" not in image.list_all()


def test_default_still_writes_only_gpx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "footage.mp4"
    path.touch()

    def parse(
        path: str,
        write_stacked_frames: bool = False,
        output_directory: str = "",
        mask_geometry: dict[int, list[DetectedGlyph]] | None = None,
    ) -> tuple[dict[int, EmbeddedData], "pd.Series[float]"]:
        assert mask_geometry is None
        return {
            7: EmbeddedData(
                datetime=datetime(2025, 6, 1, 14, 27, 52),
                latitude=Decimal("40.81531"),
                longitude=Decimal("-73.96433"),
                bike_speed=None,
                bike_speed_unit=None,
                vehicle_speed=None,
                vehicle_speed_unit=None,
                speeds=[],
            )
        }, pd.Series(dtype=float)

    monkeypatch.setattr(rct2gpx, "get_ffmpeg_version", lambda: [7])
    monkeypatch.setattr(rct2gpx, "fast_parse", parse)
    monkeypatch.setattr(sys, "argv", ["rct2gpx", str(path)])
    rct2gpx.main()
    assert (tmp_path / "footage.gpx").exists()
    assert not (tmp_path / "footage").exists()


@pytest.mark.parametrize("masks", [False, True])
def test_masks_from_real_video_match_full_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, masks: bool
) -> None:
    binary = shutil.which("ffmpeg")
    if binary is None or rct2gpx.get_ffmpeg_version()[0] < 7:
        pytest.skip("FFmpeg 7+ required for video integration")
    source = Image.new("RGB", (SOURCE_WIDTH, SOURCE_HEIGHT), (32, 32, 32))
    cropped = Image.open(FIXTURES / "v0_20230311_205904/data_0.png")
    source.paste(ImageOps.invert(cropped), (0, DATA_Y))
    frame = tmp_path / "source.png"
    source.save(frame)
    video = tmp_path / "footage.mp4"
    subprocess.run(
        [
            binary,
            "-v",
            "error",
            "-y",
            "-loop",
            "1",
            "-i",
            str(frame),
            "-frames:v",
            "3",
            "-r",
            "29.97",
            "-c:v",
            "libx264rgb",
            "-crf",
            "0",
            str(video),
        ],
        check=True,
    )
    output = tmp_path / "output"
    args = ["rct2gpx", str(video), "--output-directory", str(output)]
    if masks:
        args.extend(["--types", "masks"])
    else:
        args.extend(["--types", "full_frames"])
    monkeypatch.setattr(sys, "argv", args)
    rct2gpx.main()

    if masks:
        mask = output / "colmap" / "masks" / "footage" / "frame_000000.jpg.png"
        jpeg = output / "colmap" / "images" / "footage" / "frame_000000.jpg"
    else:
        jpeg = output / "footage" / "20230311_125902.jpg"
    assert jpeg.exists()
    with Image.open(jpeg) as full_frame:
        assert full_frame.size == (SOURCE_WIDTH, SOURCE_HEIGHT)
        assert full_frame.convert("RGB").getpixel((100, 100)) == (32, 32, 32)
    image = exif.Image(jpeg.read_bytes())
    assert image.gps_latitude_ref == "N"
    assert image.gps_longitude_ref == "W"
    if masks:
        assert image.gps_altitude == 0.0
        assert image.gps_altitude_ref == 0
    else:
        assert "gps_altitude" not in image.list_all()
        assert "gps_altitude_ref" not in image.list_all()
    if masks:
        assert mask.exists()
        assert list(mask.parent.iterdir()) == [mask]
        with Image.open(mask) as image:
            assert image.size == (SOURCE_WIDTH, SOURCE_HEIGHT)
            assert image.mode == "L"
            mask_pixels = np.asarray(image)
            assert set(np.unique(mask_pixels)) == {0, 255}
            assert np.any(mask_pixels[DATA_Y:, 214:580] == 0)
            assert np.any(mask_pixels[DATA_Y:, 12:192] == 0)
            assert np.all(mask_pixels[:DATA_Y] == 255)
            assert np.all(mask_pixels[:, 590] == 255)
    else:
        assert not (output / "colmap").exists()

    colmap_binary = shutil.which("colmap")
    if masks and colmap_binary is not None:
        database = output / "colmap" / "database.db"
        subprocess.run(
            [
                colmap_binary,
                "feature_extractor",
                "--database_path",
                str(database),
                "--image_path",
                str(output / "colmap" / "images"),
                "--ImageReader.mask_path",
                str(output / "colmap" / "masks"),
                "--FeatureExtraction.use_gpu",
                "0",
            ],
            check=True,
            capture_output=True,
        )
        with sqlite3.connect(database) as db:
            assert db.execute("SELECT name FROM images").fetchall() == [
                ("footage/frame_000000.jpg",)
            ]
            if db.execute(
                "SELECT name FROM sqlite_master WHERE name = 'pose_priors'"
            ).fetchone():
                row = db.execute(
                    "SELECT position, coordinate_system FROM pose_priors"
                ).fetchone()
                assert row is not None
                assert struct.unpack("ddd", row[0]) == pytest.approx(
                    (47.6485, -122.16449, 0.0)
                )
                assert row[1] == 0
