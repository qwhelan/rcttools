import logging
import os.path
import subprocess
import sys
from datetime import datetime, timezone
from decimal import Decimal
from typing import Dict, List, Tuple
from xml.etree.ElementTree import Element

import exif  # type: ignore[import-untyped]
import ffmpeg  # type: ignore[import-untyped]
import numpy as np
import pandas as pd
from gpxpy.gpx import GPX, GPXTrack, GPXTrackPoint, GPXTrackSegment
from PIL import Image

from .alphabet import NUMBERS, NUMBERS_SHAPE
from .common import (
    CHAR_WIDTHS,
    DATA_HEIGHT,
    DATA_WIDTH,
    DATA_X,
    DATA_Y,
    FLOAT_VIDEO_TYPE,
    GLYPH_HEIGHT,
    GLYPH_Y,
    SCORE_TYPE,
    SOURCE_HEIGHT,
    SOURCE_WIDTH,
    VIDEO_TYPE,
    calc_bearing,
    dec_to_dms,
)
from .common import (
    FLOAT_FRAME_TYPE as FLOAT_FRAME_TYPE,
)
from .errors import UnsupportedVideoResolutionError
from .masking import DetectedGlyph, render_mask
from .speeds import detect_speeds
from .text_format import EmbeddedData as EmbeddedData
from .text_format import Speed
from .text_format import StateMachine as StateMachine


class EmbeddedAndDerivedData(EmbeddedData):
    heading: Decimal | None


class OutputType:
    GPX = "gpx"
    CSV = "csv"
    DATA_STACKED_FRAMES = "data_stacked_frames"
    FULL_FRAMES = "full_frames"
    MASKS = "masks"


SPEED_NAMESPACE = "https://github.com/qwhelan/rcttools"
GARMIN_SPEED_NAMESPACE = "http://www.garmin.com/xmlschemas/TrackPointExtension/v2"


def speed_extensions(data: EmbeddedData) -> list[Element]:
    extensions = []
    for name, value, unit in (
        ("bike_speed", data.get("bike_speed"), data.get("bike_speed_unit")),
        ("vehicle_speed", data.get("vehicle_speed"), data.get("vehicle_speed_unit")),
    ):
        if value is not None and unit is not None:
            element = Element(f"{{{SPEED_NAMESPACE}}}{name}", unit=unit)
            element.text = str(value)
            extensions.append(element)
    for speed in data.get("speeds", []):
        element = Element(f"{{{SPEED_NAMESPACE}}}speed", unit=speed["unit"])
        element.text = str(speed["value"])
        extensions.append(element)
    bike_speed = bike_speed_mps(data)
    if bike_speed is not None:
        extension = Element(f"{{{GARMIN_SPEED_NAMESPACE}}}TrackPointExtension")
        speed_element = Element(f"{{{GARMIN_SPEED_NAMESPACE}}}speed")
        speed_element.text = str(bike_speed)
        extension.append(speed_element)
        extensions.append(extension)
    return extensions


def bike_speed_mps(data: EmbeddedData) -> float | None:
    value = data.get("bike_speed")
    unit = data.get("bike_speed_unit")
    if value is None or unit is None:
        return None
    return value * (0.44704 if unit == "MPH" else 1 / 3.6)


def add_speed_exif(image: exif.Image, data: EmbeddedData) -> None:
    value = data.get("bike_speed")
    unit = data.get("bike_speed_unit")
    if value is not None and unit is not None:
        image.gps_speed = float(value)
        image.gps_speed_ref = "M" if unit == "MPH" else "K"


def colmap_frame_name(frame_index: int) -> str:
    return f"frame_{frame_index:06d}.jpg"


def get_ffmpeg_version() -> List[int]:
    try:
        out = subprocess.check_output(["ffmpeg", "-version"], stderr=subprocess.STDOUT)
        version_line = (
            out.decode().splitlines()[0].replace("ffmpeg version ", "").split()[0]
        )
        version_parts = version_line.split(".")
        return [int(part) for part in version_parts]
    except Exception as e:
        logging.error(f"Error getting FFmpeg version: {e}")
        return [0, 0, 0]  # Default to a very old version if we can't determine it


def transcode(mp4_path: str) -> VIDEO_TYPE:
    """
    Transcode an MP4 video file to extract the region with data.

    Currently assumes 1080p video.
    """
    rate = "29.97"
    mp4 = ffmpeg.input(mp4_path, r=rate)
    trimmed = mp4.filter("crop", w=DATA_WIDTH, h=DATA_HEIGHT, x=DATA_X, y=DATA_Y)
    white = ffmpeg.input(
        f"color=white:s={DATA_WIDTH}x{DATA_HEIGHT}:r={rate}", f="lavfi"
    )
    black = ffmpeg.input(
        f"color=black:s={DATA_WIDTH}x{DATA_HEIGHT}:r={rate}", f="lavfi"
    )
    try:
        out, _ = (
            ffmpeg.filter([trimmed, white, white, black], "threshold")
            .output("pipe:", format="rawvideo", pix_fmt="rgb24")
            .run(capture_stdout=True, quiet=True)
        )
    except ffmpeg.Error:
        r = ffmpeg.probe(
            mp4_path,
            v="error",
            select_streams="v:0",
            show_entries="stream=width,height",
            of="json",
        )
        stream_data = r["streams"][0]
        if (
            stream_data["width"] != SOURCE_WIDTH
            or stream_data["height"] != SOURCE_HEIGHT
        ):
            raise UnsupportedVideoResolutionError(
                f"Unexpected video resolution {stream_data['width']}x{stream_data['height']}. "
                "This tool currently only supports 1080p video."
            )
        raise
    return np.frombuffer(out, np.uint8).reshape(-1, DATA_HEIGHT, DATA_WIDTH, 3)


def extract_masks(
    mp4_path: str,
    masks: Dict[int, List[DetectedGlyph]],
    output_dir: str,
) -> None:
    if not masks:
        logging.warning("No parsed data updates; no masks to export.")
        return
    basename = os.path.basename(mp4_path).rsplit(".", 1)[0]
    output_dir = os.path.join(output_dir, "colmap", "masks", basename)
    os.makedirs(output_dir, exist_ok=True)
    for frame_index, glyphs in sorted(masks.items()):
        frame_name = colmap_frame_name(frame_index)
        path = os.path.join(output_dir, f"{frame_name}.png")
        render_mask(glyphs, invert=True).save(path)


def set_gps_version(img: exif.Image) -> None:
    version = (2, 4, 0, 0)
    if img.get("gps_version_id") is None:
        img.gps_version_id = version[0]

    # exif 1.6.1 only writes a single BYTE; GPSVersionID is four inline bytes.
    app1 = img._segments["APP1"]
    tag = app1.ifd_tags[0]
    tag.tag_view.value_count = len(version)
    offset = tag.tag_view.value_offset.__offset__
    app1.body_bytes[offset : offset + len(version)] = bytes(version)


def extract_full_frames(
    mp4_path: str,
    results: Dict[int, EmbeddedAndDerivedData],
    output_dir: str,
    colmap: bool = False,
) -> None:
    basename = os.path.basename(mp4_path).rsplit(".", 1)[0]
    if colmap:
        output_dir = os.path.join(output_dir, "colmap", "images", basename)
    else:
        output_dir = os.path.join(output_dir, basename)
    frame_nums = sorted(results.keys())
    if not frame_nums:
        return
    os.makedirs(output_dir, exist_ok=True)
    out, err = (
        ffmpeg.input(mp4_path)
        .filter("select", "+".join(f"eq(n,{x})" for x in frame_nums))
        .output(
            os.path.join(output_dir, "frames%02d.jpg"),
            vframes=len(frame_nums),
            format="image2",
            vcodec="mjpeg",
            fps_mode="passthrough",
        )
        .run(capture_stdout=True, quiet=True)
    )
    for i, frame in enumerate(frame_nums):
        data = results[frame]

        input_path = os.path.join(output_dir, f"frames{str(i + 1).zfill(2)}.jpg")
        name = (
            colmap_frame_name(frame)
            if colmap
            else data["datetime"].strftime("%Y%m%d_%H%M%S.jpg")
        )
        output_path = os.path.join(output_dir, name)
        with open(input_path, "rb") as f:
            img = exif.Image(f.read())

        img.datetime_original = data["datetime"].strftime(exif.DATETIME_STR_FORMAT)
        add_speed_exif(img, data)

        lat = data["latitude"]
        lon = data["longitude"]
        heading = data["heading"]
        if lat or lon or heading is not None:
            set_gps_version(img)
            # The RCT715 does not provide altitude; COLMAP requires a value.
            img.gps_altitude_ref = exif.GpsAltitudeRef.ABOVE_SEA_LEVEL
            img.gps_altitude = 0.0

        if lat:
            lat_dms = dec_to_dms(lat)
            img.gps_latitude = lat_dms
            img.gps_latitude_ref = "N" if lat >= 0 else "S"

        if lon:
            lon_dms = dec_to_dms(lon)
            img.gps_longitude = lon_dms
            img.gps_longitude_ref = "E" if lon >= 0 else "W"

        if heading is not None:
            img.gps_img_direction = float(heading)
            img.gps_img_direction_ref = "T"

        with open(output_path, "wb") as f:
            f.write(img.get_file())
        os.remove(input_path)


def fast_parse(
    mp4_path: str,
    write_stacked_frames: bool = False,
    output_directory: str = "",
    mask_geometry: Dict[int, List[DetectedGlyph]] | None = None,
) -> Tuple[dict[int, EmbeddedData], "pd.Series[float]"]:
    alphabet = NUMBERS

    if not os.path.exists(mp4_path):
        raise FileNotFoundError(f"Input file not found: {mp4_path}")

    video = transcode(mp4_path)
    if not len(video):
        logging.warning("No video frames to parse.")
        return {}, pd.Series(dtype=float)

    start_time = datetime.now(timezone.utc)

    y_offsets = {0: StateMachine(), -1: StateMachine(True)}
    seconds_digit_video: Dict[int, FLOAT_VIDEO_TYPE] = {
        y_offset: 1
        - (
            video[
                :,
                (GLYPH_Y + y_offset) : (GLYPH_Y + GLYPH_HEIGHT + y_offset),
                561 : 561 + NUMBERS_SHAPE[1],
            ]
            / 255.0
        ).reshape(video.shape[0], GLYPH_HEIGHT, NUMBERS_SHAPE[1], 3)
        for y_offset in y_offsets
    }

    change_scores: Dict[int, Dict[str, SCORE_TYPE]] = {}
    best_average = 0.0
    change_df = pd.DataFrame()
    selected_y = 0
    for y in y_offsets:
        change_scores[y] = {}
        for letter in alphabet:
            change_scores[y][letter] = alphabet[letter].score_video(
                seconds_digit_video[y]
            )

        current_df = pd.DataFrame(change_scores[y])
        current_average = current_df.max(axis=1).mean()
        if y == 0 or current_average > best_average:
            change_df = current_df
            best_average = current_average
            selected_y = y

    best_fit = change_df.idxmax(axis=1)

    changes = best_fit[best_fit != best_fit.shift(1)].index
    change_max = change_df.max(axis=1)

    ranges: List[Tuple[int, int]] = []
    for i in range(len(changes) - 1):
        if change_max[i] > 0.4:
            ranges.append((changes[i], changes[i + 1]))
    ranges.append((changes[-1], len(video)))

    stacked_frames: Dict[int, FLOAT_FRAME_TYPE] = {}
    for r in ranges:
        stacked_frames[r[0]] = video[r[0] : r[1]].mean(axis=0)
        if write_stacked_frames:
            path = os.path.join(output_directory, f"data_{r[0]}.png")
            Image.fromarray(stacked_frames[r[0]].astype(np.uint8)).save(path)

    result, summary_stats = parsed_stacked_frames(
        y_offsets[selected_y], selected_y, stacked_frames, mask_geometry
    )

    end_time = datetime.now(timezone.utc)
    duration = (end_time - start_time).total_seconds()
    logging.info(f"Parsed {len(video)} frames in {duration:.2f} seconds")

    return result, summary_stats


def parsed_stacked_frames(
    state_machine: StateMachine,
    selected_y: int,
    stacked_frames: Dict[int, FLOAT_FRAME_TYPE],
    mask_geometry: Dict[int, List[DetectedGlyph]] | None = None,
) -> Tuple[Dict[int, EmbeddedData], "pd.Series[float]"]:
    result: Dict[int, EmbeddedData] = {}
    summary_stats: Dict[int, float] = {}
    for frame_index, stacked_frame in stacked_frames.items():
        chars: List[str] = []
        best_scores: List[float] = []

        frame_failed = False

        while not state_machine.is_complete():
            alphabet = state_machine.get_alphabet()
            if alphabet == {}:
                continue
            offset = state_machine.get_next_offset()
            offset_frame = {
                width: (
                    1
                    - (
                        stacked_frame[
                            (GLYPH_Y + selected_y) : (
                                GLYPH_Y + GLYPH_HEIGHT + selected_y
                            ),
                            offset : offset + width,
                        ]
                        / 255.0
                    )
                ).reshape(GLYPH_HEIGHT, width, 3)
                for width in set(CHAR_WIDTHS[x] for x in alphabet.keys())
            }
            scores = {
                letter: alphabet[letter].score_frame(offset_frame[CHAR_WIDTHS[letter]])
                for letter in alphabet
            }
            max_score = 0.0
            max_letter = ""
            for letter, score in scores.items():
                if score > max_score:
                    max_score = score
                    max_letter = letter

            if max_score >= 0.5:
                state_machine.append(max_letter)
                chars.append(max_letter)
                best_scores.append(max_score)
            else:
                frame_failed = True
                break

        if not frame_failed:
            frame_result = state_machine.result()
            if frame_result["latitude"] == Decimal("0") and frame_result[
                "longitude"
            ] == Decimal("0"):
                # Can occur when successfully connecting to head unit that
                # has not obtained a GPS fix yet
                state_machine.reset()
                continue
            speeds = detect_speeds(stacked_frame, GLYPH_Y + selected_y)
            for speed in speeds.readings:
                if speed.kind == "bike":
                    frame_result["bike_speed"] = speed.value
                    frame_result["bike_speed_unit"] = speed.unit
                elif speed.kind == "vehicle":
                    frame_result["vehicle_speed"] = speed.value
                    frame_result["vehicle_speed_unit"] = speed.unit
                else:
                    frame_result["speeds"].append(
                        Speed(value=speed.value, unit=speed.unit)
                    )
            result[int(frame_index)] = frame_result
            summary_stats[int(frame_index)] = pd.Series(best_scores).mean()
            if mask_geometry is not None:
                mask_geometry[int(frame_index)] = [
                    DetectedGlyph(glyph, GLYPH_Y + selected_y)
                    for glyph in state_machine.glyphs
                ]
                mask_geometry[int(frame_index)].extend(
                    state_machine.detect_garmin(stacked_frame, GLYPH_Y + selected_y)
                )
                mask_geometry[int(frame_index)].extend(
                    DetectedGlyph(glyph, y) for glyph, y in speeds.glyphs
                )
        state_machine.reset()

    return result, pd.Series(summary_stats)


def add_heading(
    embedded_data: Dict[int, EmbeddedData],
) -> Dict[int, EmbeddedAndDerivedData]:
    result: Dict[int, EmbeddedAndDerivedData] = {}
    keys = sorted(embedded_data.keys())
    if len(keys) == 0:
        return result
    heading: Decimal | None = None
    for i in range(len(keys) - 1):
        data1 = embedded_data[keys[i]]
        data2 = embedded_data[keys[i + 1]]
        lat1 = data1["latitude"]
        lon1 = data1["longitude"]
        lat2 = data2["latitude"]
        lon2 = data2["longitude"]

        value = EmbeddedAndDerivedData(heading=None, **data1)
        if (
            lat1 is not None
            and lon1 is not None
            and lat2 is not None
            and lon2 is not None
        ):
            # Heading will be None if points are identical
            heading = calc_bearing(lat1, lon1, lat2, lon2)
            value["heading"] = heading

        result[keys[i]] = value

    result[keys[-1]] = EmbeddedAndDerivedData(
        heading=heading, **embedded_data[keys[-1]]
    )

    heading = None
    for i in range(len(keys)):
        # Propagate last known, non-null heading forward
        heading_temp = result[keys[i]]["heading"]
        if heading_temp is not None:
            # Assume RCT715 is mounted backwards
            heading = (heading_temp + Decimal(180)) % 360
        result[keys[i]]["heading"] = heading

    return result


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Extract GPX data embedded in MP4 video files from Garmin Varia RCT715 devices",
    )
    parser.add_argument("mp4_path", type=str)
    parser.add_argument(
        "--types",
        action="append",
        help=(
            "Types of output to generate - gpx: GPX file, csv: CSV file, "
            "data_stacked_frames: Stacked frames of data region, full_frames: "
            "Full frames corresponding to data updates with EXIF data tags, "
            "masks: Paired images and COLMAP-compatible masks in separate folders. "
            "If not specified, defaults to gpx"
        ),
        type=str,
        choices=[
            OutputType.GPX,
            OutputType.CSV,
            OutputType.DATA_STACKED_FRAMES,
            OutputType.FULL_FRAMES,
            OutputType.MASKS,
        ],
    )
    parser.add_argument(
        "--output-directory",
        type=str,
        default="",
        help="Directory to save output files",
    )
    parser.add_argument(
        "--show-stats",
        action="store_true",
        help="Show summary statistics for alphabet fit debugging",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    ffmpeg_version = get_ffmpeg_version()
    if ffmpeg_version[0] < 7:
        print(
            f"FFmpeg version 7 or higher is required, but version {'.'.join(map(str, ffmpeg_version))} was found",
            file=sys.stderr,
        )
        sys.exit(1)
        return

    args = parser.parse_args()
    types = args.types or [OutputType.GPX]

    mp4_path = args.mp4_path
    prefix = os.path.dirname(mp4_path)
    if args.output_directory:
        prefix = args.output_directory
    basename = os.path.basename(mp4_path).rsplit(".", 1)[0]
    csv = OutputType.CSV in types
    gpx = OutputType.GPX in types
    full_frames = OutputType.FULL_FRAMES in types
    masks = OutputType.MASKS in types
    mask_geometry: Dict[int, List[DetectedGlyph]] = {}
    show_stats = args.show_stats
    if args.verbose:
        logging.basicConfig(level=logging.INFO)
    else:
        logging.basicConfig(level=logging.WARNING)
    try:
        embedded_data, summary_stats = fast_parse(
            mp4_path,
            write_stacked_frames=OutputType.DATA_STACKED_FRAMES in types,
            output_directory=prefix,
            mask_geometry=mask_geometry if masks else None,
        )
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        sys.exit(2)
        return
    except UnsupportedVideoResolutionError as e:
        print(e, file=sys.stderr)
        sys.exit(3)
        return
    result = add_heading(embedded_data)

    if show_stats or args.verbose:
        output_func = print if not args.verbose else logging.info
        output_func(f"Summary statistics for {mp4_path}:")
        stats = summary_stats.to_frame(name="goodness_of_fit")
        stats.index.name = "frame_index"
        output_func(stats)

    if csv:
        df = pd.DataFrame.from_dict(result, orient="index")
        df.index.name = "frame_index"
        for field in (
            "bike_speed",
            "bike_speed_unit",
            "vehicle_speed",
            "vehicle_speed_unit",
            "speeds",
        ):
            if field not in df:
                df[field] = None
        for field in ("bike_speed", "vehicle_speed"):
            df[field] = df[field].astype("Int64")
        df["speeds"] = df["speeds"].map(
            lambda speeds: (
                "; ".join(f"{speed['value']} {speed['unit']}" for speed in speeds)
                if isinstance(speeds, list)
                else ""
            )
        )
        csv_path = os.path.join(prefix, f"{basename}.csv")
        df.to_csv(csv_path)

    if gpx:
        gpx_obj = GPX()
        track = GPXTrack()
        gpx_obj.tracks.append(track)
        segment = GPXTrackSegment()
        track.segments.append(segment)

        for frame_index in sorted(result.keys()):
            data = result[frame_index]
            if data["latitude"] is not None and data["longitude"] is not None:
                point = GPXTrackPoint(
                    latitude=float(data["latitude"]),
                    longitude=float(data["longitude"]),
                    time=data["datetime"],
                    speed=bike_speed_mps(data),
                )
                point.extensions = speed_extensions(data)
                if point.extensions:
                    gpx_obj.nsmap["rcttools"] = SPEED_NAMESPACE
                if point.speed is not None:
                    gpx_obj.nsmap["gpxtpx"] = GARMIN_SPEED_NAMESPACE
                segment.points.append(point)
        if len(result) > 0:
            gpx_path = os.path.join(prefix, f"{basename}.gpx")
            with open(gpx_path, "w") as f:
                f.write(gpx_obj.to_xml(version="1.1"))

    if full_frames:
        extract_full_frames(mp4_path, result, prefix)

    if masks:
        extract_full_frames(mp4_path, result, prefix, colmap=True)
        extract_masks(mp4_path, mask_geometry, prefix)


if __name__ == "__main__":
    main()
