import logging
import shutil
import subprocess
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import ffmpeg  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageOps

from .. import rct2gpx
from ..common import DATA_HEIGHT, DATA_WIDTH, DATA_Y, SOURCE_HEIGHT, SOURCE_WIDTH
from ..masking import DetectedGlyph, glyph_mask, render_mask
from ..text_format import EmbeddedData, GlyphPosition, StateMachine

FIXTURES = Path(__file__).parent / "parse_stacked_frames"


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
    source = np.asarray(Image.open(FIXTURES / fixture)).astype(float)
    geometry: dict[int, list[DetectedGlyph]] = {}
    results, _ = rct2gpx.parsed_stacked_frames(
        StateMachine(parity), y - 5, {7: source}, geometry
    )
    assert list(results) == [7]
    glyphs = geometry[7]
    assert glyphs[0] == DetectedGlyph(GlyphPosition("datetime", "2", first_x), y)
    assert {g.position.x for g in glyphs if g.position.field == "latitude"} >= {
        latitude_x
    }
    assert {g.position.x for g in glyphs if g.position.field == "longitude"} >= {
        longitude_x
    }
    assert sum(g.position.char == "/" for g in glyphs) == 2
    assert sum(g.position.char == ":" for g in glyphs) == 2
    assert sum(g.position.char == "." for g in glyphs) == 2
    assert all(g.y == y and g.position.char not in ("", " ") for g in glyphs)

    mask = np.asarray(render_mask(glyphs))
    assert mask.shape == (SOURCE_HEIGHT, SOURCE_WIDTH)
    assert set(np.unique(mask)) == {0, 255}
    assert not np.any(mask[: DATA_Y + y - 2])
    assert not np.any(mask[DATA_Y + y + 32 :])
    assert not np.any(mask[:, : first_x - 2])
    assert not np.any(mask[:, 590])  # Gap between timestamp and latitude.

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
    assert not np.any(result[: DATA_Y - 2])
    expected = np.asarray(glyph_mask("0"))[:, 2:19]
    assert np.array_equal(result[DATA_Y - 2 :, :17], expected)
    assert not np.any(result[:, 17:])


def test_masks_are_separate_and_use_frame_indices(tmp_path: Path) -> None:
    glyph = DetectedGlyph(GlyphPosition("datetime", "0", 214), 5)
    full_frame = tmp_path / "footage" / "20250601_142752.jpg"
    full_frame.parent.mkdir()
    full_frame.write_bytes(b"original JPEG")
    geometry = {1234567: [glyph], 7: [glyph]}

    rct2gpx.extract_masks(str(tmp_path / "footage.mp4"), geometry, str(tmp_path))

    mask_dir = full_frame.parent / "masks"
    assert sorted(path.name for path in mask_dir.iterdir()) == [
        "mask_000007.png",
        "mask_1234567.png",
    ]
    for path in mask_dir.iterdir():
        with Image.open(path) as img:
            assert img.mode == "L"
            assert img.size == (SOURCE_WIDTH, SOURCE_HEIGHT)
            assert set(np.unique(np.asarray(img))) == {0, 255}
    assert full_frame.read_bytes() == b"original JPEG"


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
    source = np.asarray(Image.open(FIXTURES / "v0_20230311_205904/data_0.png")).astype(
        float
    )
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
            )
        }, pd.Series(dtype=float)

    def full_frames(
        path: str, result: dict[int, rct2gpx.EmbeddedAndDerivedData], directory: str
    ) -> None:
        assert list(result) == [7]
        output = Path(directory) / "footage"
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
    assert (
        tmp_path / "footage" / "masks" / "mask_000007.png"
    ).exists() == include_masks
    assert not (tmp_path / "footage.gpx").exists()


def test_empty_full_frames_does_not_invoke_ffmpeg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("FFmpeg should not be called without parsed frames")

    monkeypatch.setattr(ffmpeg, "input", unexpected)
    rct2gpx.extract_full_frames(str(tmp_path / "footage.mp4"), {}, str(tmp_path))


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
            )
        }, pd.Series(dtype=float)

    monkeypatch.setattr(rct2gpx, "get_ffmpeg_version", lambda: [7])
    monkeypatch.setattr(rct2gpx, "fast_parse", parse)
    monkeypatch.setattr(sys, "argv", ["rct2gpx", str(path)])
    rct2gpx.main()
    assert (tmp_path / "footage.gpx").exists()
    assert not (tmp_path / "footage").exists()


def test_masks_from_real_video_match_full_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "rct2gpx",
            str(video),
            "--types",
            "masks",
            "--types",
            "full_frames",
            "--output-directory",
            str(output),
        ],
    )
    rct2gpx.main()

    mask = output / "footage" / "masks" / "mask_000000.png"
    jpeg = output / "footage" / "20230311_125902.jpg"
    assert mask.exists()
    assert jpeg.exists()
    with Image.open(mask) as image, Image.open(jpeg) as full_frame:
        assert image.size == full_frame.size == (SOURCE_WIDTH, SOURCE_HEIGHT)
        assert image.mode == "L"
        assert set(np.unique(np.asarray(image))) == {0, 255}
        assert np.any(np.asarray(image)[DATA_Y:, 214:580])
        assert not np.any(np.asarray(image)[:DATA_Y])
        assert not np.any(np.asarray(image)[:, 590])
        assert full_frame.convert("RGB").getpixel((100, 100)) == (32, 32, 32)
