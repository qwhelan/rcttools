import logging
import shutil
import sqlite3
import subprocess
import sys
from datetime import datetime
from decimal import Decimal
from importlib.resources import files
from pathlib import Path

import ffmpeg  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageFilter, ImageOps

from .. import rct2gpx
from ..alphabet import GARMIN, NUMBERS, FixedScore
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
    stack_garmin_masks,
)
from ..text_format import EmbeddedData, GarminStateMachine, GlyphPosition, StateMachine

FIXTURES = Path(__file__).parent / "parse_stacked_frames"


def fixture_frame(path: str) -> FLOAT_FRAME_TYPE:
    with Image.open(FIXTURES / path) as image:
        return image_frame(image).astype(np.float64)


def garmin_video_frame(path: str, y: int) -> FLOAT_FRAME_TYPE:
    crop = fixture_frame(path)
    frame = np.full((DATA_HEIGHT, DATA_WIDTH, 3), 255, dtype=np.float64)
    frame[y : y + 30, 12:190] = crop
    return frame


def test_image_frames_have_exact_rgb_shape_and_dtype() -> None:
    with Image.new("RGBA", (4, 2), (12, 34, 56, 78)) as image:
        frame = image_frame(image)
        assert frame.shape == (2, 4, 3)
        assert frame.dtype == np.uint8
        assert np.array_equal(frame, np.full((2, 4, 3), (12, 34, 56), np.uint8))
    with Image.new("L", (4, 2), 42) as image:
        frame = image_frame(image)
        assert frame.shape == (2, 4, 3)
        assert frame.dtype == np.uint8
        assert np.all(frame == 42)


def test_character_masks_and_scores_have_exact_shapes_and_dtypes() -> None:
    character = NUMBERS["0"]
    assert character.array.shape == (30, 19, 3)
    assert character.array.dtype == np.uint8
    assert character.mask.shape == (30, 19, 3)
    assert character.mask.dtype == np.bool_
    assert character.mask_2d.shape == (30, 19)
    assert character.mask_2d.dtype == np.bool_
    assert np.array_equal(character.mask_2d, np.any(character.mask, axis=2))
    assert character.mask_2d.any()
    assert character.mask_4d.shape == (1, 30, 19, 3)
    assert character.mask_4d.dtype == np.bool_

    frame = character.mask.astype(np.float64)
    video = np.stack([frame, np.zeros_like(frame)]).reshape(2, 30, 19, 3)
    assert character.score_frame(frame) == 1.0
    scores = character.score_video(video)
    assert scores.shape == (2,)
    assert scores.dtype == np.float64
    assert np.array_equal(scores, [1.0, 0.0])
    empty_video = video[:0].reshape(0, 30, 19, 3)
    empty_scores = character.score_video(empty_video)
    assert empty_scores.shape == (0,)
    assert empty_scores.dtype == np.float64

    fixed = FixedScore(0.1234567890123456)
    assert fixed.score_frame(frame) == 0.1234567890123456
    fixed_scores = fixed.score_video(video)
    assert fixed_scores.shape == (2,)
    assert fixed_scores.dtype == np.float64
    assert np.array_equal(fixed_scores, [0.1234567890123456] * 2)
    assert fixed.score_video(empty_video).shape == (0,)


@pytest.mark.parametrize("char", "GARMIN")
def test_garmin_masks_are_loaded_from_png_glyphs(char: str) -> None:
    asset = (
        files("rcttools").joinpath("data").joinpath("garmin").joinpath(f"{char}.png")
    )
    with asset.open("rb") as stream, Image.open(stream) as image:
        assert image.mode == "RGB"
        assert image.size == (GARMIN_GLYPHS[char][1], 30)
        pixels = np.asarray(image)
        assert np.array_equal(pixels[:, :, 0], pixels[:, :, 1])
        assert np.array_equal(pixels[:, :, 0], pixels[:, :, 2])
        assert set(np.unique(pixels)) == {0, 255}
        assert np.array_equal(GARMIN[char].mask_2d, pixels[:, :, 0] == 0)
        assert GARMIN[char].mask_2d.any()
        assert not GARMIN[char].mask_2d[:2].any()
        assert not GARMIN[char].mask_2d[27:].any()

    expected = Image.fromarray(GARMIN[char].mask_2d.astype(np.uint8) * 255).filter(
        ImageFilter.MaxFilter(5)
    )
    assert np.array_equal(np.asarray(glyph_mask(char)), np.asarray(expected))


def test_stacked_garmin_masks_match_pngs_and_preserve_counters() -> None:
    samples = [
        fixture_frame("v0_20230311_205904/data_0.png"),
        fixture_frame("v0_20230311_205904/data_6.png"),
        fixture_frame("v1_20250601_182753/data_0.png"),
        garmin_video_frame("garmin_v0.png", 5),
        garmin_video_frame("garmin_v1.png", 4),
    ]
    assert [detect_garmin(frame)[0].y for frame in samples] == [5, 5, 4, 5, 4]
    masks = stack_garmin_masks(samples)
    assert list(masks) == list("GARMIN")
    for char, mask in masks.items():
        assert mask.dtype == np.bool_
        assert mask.shape == (30, GARMIN_GLYPHS[char][1])
        assert np.array_equal(mask, GARMIN[char].mask_2d)

    assert masks["G"][22, 6] and masks["G"][22, 27]
    assert masks["A"][16, 7] and masks["A"][22, 5]
    assert masks["R"][5, 5] and masks["R"][23, 21]
    assert masks["M"][4, 26] and masks["M"][22, 17]
    assert masks["I"][25, 4]
    assert masks["N"][3, 26] and masks["N"][17, 19] and masks["N"][23, 23]
    assert masks["G"][3, 9] and masks["A"][10, 12] and masks["R"][5, 19]
    assert masks["M"][9, 21] and masks["I"][4, 5] and masks["N"][21, 20]
    assert not masks["A"][11, 14]
    assert not masks["R"][8, 12]


@pytest.mark.parametrize("fixture,y", [("garmin_v0.png", 5), ("garmin_v1.png", 4)])
def test_garmin_masks_fit_real_video_samples(fixture: str, y: int) -> None:
    source = garmin_video_frame(fixture, y)
    glyphs = detect_garmin(source)
    assert [glyph.position.char for glyph in glyphs] == list("GARMIN")
    for glyph in glyphs:
        char = glyph.position.char
        x = glyph.position.x
        width = GARMIN_GLYPHS[char][1]
        foreground = np.all(source[y : y + 30, x : x + width] < 127.5, axis=2)
        mask = GARMIN[char].mask_2d
        assert (
            np.count_nonzero(mask & foreground) / np.count_nonzero(mask | foreground)
            >= 0.94
        )


def test_garmin_mask_stacking_rejects_missing_or_unaligned_samples() -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    blank = np.full_like(source, 255)
    with pytest.raises(ValueError, match="At least two"):
        stack_garmin_masks([source])
    with pytest.raises(ValueError, match="sample 1"):
        stack_garmin_masks([source, blank])


def test_garmin_mask_stacking_aligns_samples_with_different_offsets() -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    shifted = source.copy()
    shifted[:, :200] = np.roll(shifted[:, :200], (-1, 1), axis=(0, 1))
    assert detect_garmin(source)[0].position.x == 12
    assert detect_garmin(shifted)[0].position.x == 13
    assert detect_garmin(shifted)[0].y == 4
    aligned = stack_garmin_masks([source, source])
    mixed = stack_garmin_masks([source, shifted])
    for char, mask in aligned.items():
        assert np.array_equal(mask, mixed[char])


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
        if glyph.position.field != "datetime" or glyph.position.char not in ("/", ":"):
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


def test_garmin_state_machine_scores_expected_glyphs_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    calls: list[str] = []
    score_glyph = GarminStateMachine.score_glyph

    def score(frame: FLOAT_FRAME_TYPE, char: str, x: int, y: int) -> tuple[int, int]:
        calls.append(char)
        return score_glyph(frame, char, x, y)

    monkeypatch.setattr(GarminStateMachine, "score_glyph", staticmethod(score))
    state = StateMachine()
    assert state.get_next_offset() == 214
    glyphs = state.detect_garmin(source)
    assert calls == list("GARMIN")
    assert [g.position.x for g in glyphs] == [12, 44, 76, 108, 147, 160]
    assert state.get_next_offset() == 214
    assert state.glyphs == []


def test_garmin_state_machine_uses_anchor_only_for_alignment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    source[:, :200] = np.roll(source[:, :200], (1, -1), axis=(0, 1))
    calls: list[str] = []
    score_glyph = GarminStateMachine.score_glyph

    def score(frame: FLOAT_FRAME_TYPE, char: str, x: int, y: int) -> tuple[int, int]:
        calls.append(char)
        return score_glyph(frame, char, x, y)

    monkeypatch.setattr(GarminStateMachine, "score_glyph", staticmethod(score))
    glyphs = StateMachine().detect_garmin(source)
    assert [g.position.x for g in glyphs] == [11, 43, 75, 107, 146, 159]
    assert all(g.y == 6 for g in glyphs)
    assert calls[:-5] == ["G"] * 20
    assert calls[-5:] == list("ARMIN")


def test_garmin_detection_rejects_blank_partial_and_solid_regions() -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    blank = np.full_like(source, 255)
    assert not detect_garmin(blank)
    assert not detect_garmin(source[:, ::-1].reshape(source.shape))
    blank[:, :190] = 0
    assert not detect_garmin(blank)
    source[:, 155:200] = 255
    assert not detect_garmin(source)


def test_garmin_state_machine_rejects_blank_without_scoring_other_glyphs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    source[:, :200] = 255
    calls: list[str] = []
    score_glyph = GarminStateMachine.score_glyph

    def score(frame: FLOAT_FRAME_TYPE, char: str, x: int, y: int) -> tuple[int, int]:
        calls.append(char)
        return score_glyph(frame, char, x, y)

    monkeypatch.setattr(GarminStateMachine, "score_glyph", staticmethod(score))
    assert not StateMachine().detect_garmin(source)
    assert calls == ["G"] * 20


def test_garmin_state_machine_resets_glyphs_between_frames() -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    state = StateMachine()
    assert len(state.detect_garmin(source)) == 6
    blank = np.full_like(source, 255)
    assert not state.detect_garmin(blank)
    assert state.garmin.glyphs == []
    partial = source.copy()
    partial[:, 155:200] = 255
    assert not state.detect_garmin(partial)
    assert state.garmin.glyphs == []
    assert len(state.detect_garmin(source)) == 6


def test_parsed_data_without_garmin_does_not_mask_branding() -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")
    source[:, :200] = 255
    geometry: dict[int, list[DetectedGlyph]] = {}
    results, _ = rct2gpx.parsed_stacked_frames(StateMachine(), 0, {7: source}, geometry)
    assert list(results) == [7]
    assert not any(g.position.field == "garmin" for g in geometry[7])
    assert not np.any(np.asarray(render_mask(geometry[7]))[:, :200])


def test_parsed_data_without_masks_does_not_detect_garmin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = fixture_frame("v0_20230311_205904/data_0.png")

    def unexpected(
        state: StateMachine, frame: FLOAT_FRAME_TYPE, y: int
    ) -> list[DetectedGlyph]:
        pytest.fail("GARMIN should not be detected without mask output")

    monkeypatch.setattr(StateMachine, "detect_garmin", unexpected)
    results, _ = rct2gpx.parsed_stacked_frames(StateMachine(), 0, {7: source})
    assert list(results) == [7]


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
