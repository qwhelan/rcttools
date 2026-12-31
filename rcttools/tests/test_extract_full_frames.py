from datetime import datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock

import exif  # type: ignore[import-untyped]
import ffmpeg  # type: ignore[import-untyped]
import pytest
from PIL import Image

from .. import rct2gpx


def extract_frame(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: rct2gpx.EmbeddedAndDerivedData,
    metadata: Image.Exif | None = None,
) -> Path:
    output_dir = tmp_path / "video"
    output_dir.mkdir()

    def write_frame(**kwargs: object) -> tuple[bytes, bytes]:
        image = Image.new("RGB", (8, 8))
        if metadata is None:
            image.save(output_dir / "frames01.jpg")
        else:
            image.save(output_dir / "frames01.jpg", exif=metadata)
        return b"", b""

    ffmpeg_input = Mock()
    ffmpeg_input.return_value.filter.return_value.output.return_value.run.side_effect = write_frame
    monkeypatch.setattr(ffmpeg, "input", ffmpeg_input)

    rct2gpx.extract_full_frames("video.mp4", {0: data}, str(tmp_path))

    assert not (output_dir / "frames01.jpg").exists()
    return output_dir / "20250601_182753.jpg"


@pytest.mark.parametrize(
    "latitude, longitude, heading, expected_refs, expected_direction",
    [
        (
            Decimal("40.5"),
            Decimal("-73.25"),
            Decimal("180"),
            ("N", "W"),
            180,
        ),
        (
            Decimal("-40.5"),
            Decimal("73.25"),
            Decimal("0"),
            ("S", "E"),
            0,
        ),
        (Decimal("40.5"), Decimal("-73.25"), None, ("N", "W"), None),
    ],
)
def test_full_frame_writes_colmap_gps_tags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    latitude: Decimal,
    longitude: Decimal,
    heading: Decimal | None,
    expected_refs: tuple[str, str],
    expected_direction: int | None,
) -> None:
    output = extract_frame(
        tmp_path,
        monkeypatch,
        rct2gpx.EmbeddedAndDerivedData(
            datetime=datetime(2025, 6, 1, 18, 27, 53),
            latitude=latitude,
            longitude=longitude,
            heading=heading,
        ),
    )

    with Image.open(output) as image:
        gps = image.getexif().get_ifd(34853)
    assert gps[0] == b"\x02\x04\x00\x00"
    assert gps[5] == b"\x00"
    assert gps[6] == 0
    assert (gps[1], gps[3]) == expected_refs
    assert gps[2] == (40, 30, 0)
    assert gps[4] == (73, 15, 0)
    assert gps.get(17) == expected_direction
    assert gps.get(16) == ("T" if heading is not None else None)

    image_exif = exif.Image(str(output))
    assert image_exif.datetime_original == "2025:06:01 18:27:53"
    assert image_exif.gps_altitude_ref == exif.GpsAltitudeRef.ABOVE_SEA_LEVEL
    assert image_exif.gps_altitude == 0


@pytest.mark.parametrize("heading", [None, Decimal("0")])
def test_full_frame_writes_altitude_only_when_gps_tags_are_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, heading: Decimal | None
) -> None:
    output = extract_frame(
        tmp_path,
        monkeypatch,
        rct2gpx.EmbeddedAndDerivedData(
            datetime=datetime(2025, 6, 1, 18, 27, 53),
            latitude=None,
            longitude=None,
            heading=heading,
        ),
    )

    with Image.open(output) as image:
        gps = image.getexif().get_ifd(34853)
    if heading is None:
        assert not gps
    else:
        assert gps == {0: b"\x02\x04\x00\x00", 5: b"\x00", 6: 0, 16: "T", 17: 0}


def test_full_frame_updates_existing_little_endian_gps_tags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    metadata = Image.Exif()
    metadata.endian = "<"
    metadata[34853] = {0: b"\x02\x03\x00\x00", 5: b"\x01", 6: 12.5}
    metadata[34665] = {36867: "2025:06:01 18:27:53"}

    output = extract_frame(
        tmp_path,
        monkeypatch,
        rct2gpx.EmbeddedAndDerivedData(
            datetime=datetime(2025, 6, 1, 18, 27, 53),
            latitude=Decimal("40.5"),
            longitude=Decimal("-73.25"),
            heading=None,
        ),
        metadata,
    )

    with Image.open(output) as image:
        gps = image.getexif().get_ifd(34853)
    assert gps[0] == b"\x02\x04\x00\x00"
    assert gps[5] == b"\x00"
    assert gps[6] == 0
