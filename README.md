# rct2gpx

rct2gpx is a command line tool for extracting data from Garmin Varia RCT715 rear radar/camera devices. The video files created by this device have data embedded in the footage and are not in a machine readable format.

This tool extracts time and GPS coordinates into a GPX file to allow better processing of the footage. It also detects optional bicycle and approaching-vehicle speeds and preserves their original units.

# Extraction Process

## ffmpeg-based Cropping and Thresholding

The data is embedded as white text with a black border. Unfortunately, a common background is asphalt from roads and white road markings, both of which interfere with a straight OCR of the raw footage.

Instead, we use ffmpeg's threshold filter to extract only the pure white pixels, setting all others to black. We then invert all pixels to get black text on a white background, to assist OCR.

## Data update detection model

The Garmin Varia RCT715 records footage at ~30fps and receives data updates from the head unit at ~1Hz, which leads to variability in the number of frames between updates. In practice, this varies between [29, 32] frames, inclusive.

A data update consists of the following changes:
 - time (increment by 1 or more seconds, some seconds can get skipped)
 - GPS lat/long (potentially no change)
 - Bike speed (potentially no change)
 - Approaching vehicle speed (potentially no change)

 Additionally, all values can disappear entirely in the event the Varia loses connection with the head unit or was turned on independent of the head unit. Finally, the last value can appear/disappear based on road conditions.

 As a result, we are only guaranteed that the first field will change with a given data update. The least significant digit of the time field appears to have a consistent horizontal location, which allows for a restricted model to identify which frame indicates a data update.

 ## Fixed-width format

 The data uses an approximately fixed-width format, with digits separated by 22 pixels in the original format and alternating 20/22 pixels in the current format. Additionally, the current format is shifted one pixel up compared to the original one.

 | Character type | v0 width | v1 width | v1 parity | 
 | -------------- | -------- | -------- | --------- |
 | Digit | 22 | 21 | yes |
 | Symbol (/:.-) | 16 | 16 | no |
 | Space | 10 | 10 | no |

Due to the consistent but variable widths of characters, a small state machine class is used to track the horizontal offset of the next character to detect. In the v1 format, parity is tracked across the entire data update and adjusts the width of digits by +1/-1.

As the least significant time digit is not impacted in its horizontal position, we use the prior step to identify whether the one pixel vertical offset of v1 format is in effect. Once v0/v1 is determined, the state machine can either ignore (v0) or adopt (v1) the parity logic.

 ## Frame Stacking

 With a good sense of when data changes happened, we can now stack all of the frames with the same data to help remove any background noise.

 ## Character detection

 Working on the stacked frames, we can now process ~30 frames at once and utilize the v0/v1 state machine to identify the appropriate horizontal/vertical offset for the next character.

 Each character has been extracted as a PNG in `rcttools/data/` and the candidate character is converted into a bitmap and `np.logical_and()`'d with each relevant character in the alphabet, which is a function of the state machine. This score is normalized by the `np.logical_or()` of the character with the candidate and the top character from the alphabet is used. The GARMIN wordmark uses separate PNG glyphs in `rcttools/data/garmin/` because its font differs from the data. The glyphs are stacked from aligned samples, including 51 30-frame logo windows from 17 example videos across 16 dates; the v0 and v1 samples are averaged separately to avoid favoring one format. Tiny enclosed holes are cleaned without filling the counters in `A` and `R`. The state machine checks the logo's expected position first and uses its `G` glyph to locate small offsets before scoring the remaining letters once.

 In general, a score of ~0.95 is expected from a good quality match; a score of less than 0.8 indicates no good match (likely no data whatsoever).

 ## Speed data

 The optional speed overlay is detected separately from the timestamp and coordinates. A leading bicycle icon and a leading side-profile car identify the corresponding readings. Digits share the existing PNGs and masks with timestamp and GPS data; units and icons have separate PNGs. The vehicle speed remains identified as the second reading after a recognized bicycle speed, or as a standalone reading in the right-hand vehicle position, even when the car icon disappears after a vehicle passes. Both `MPH` and `KM/H` are preserved as displayed, and zero is a valid speed. Missing readings are returned as `None` in `bike_speed` and `vehicle_speed` (with corresponding `bike_speed_unit` and `vehicle_speed_unit`). If an overlay has no recognizable icon and its readings cannot be identified by position, they are returned in `speeds` as `{"value": 19, "unit": "MPH"}` entries rather than guessing which vehicle they describe.

 CSV includes `bike_speed`, `bike_speed_unit`, `vehicle_speed`, `vehicle_speed_unit`, and `speeds`; unidentified readings are rendered as `19 MPH` or `19 MPH; 16 KM/H`. GPX 1.1 includes namespaced `rcttools:bike_speed`, `rcttools:vehicle_speed`, and `rcttools:speed` elements (for unidentified readings), each with a `unit` attribute. The standard Garmin track-point extension `gpxtpx:speed` is in meters per second and is set only when a bicycle speed is identified.

 ## Masks and COLMAP reconstruction

 Use `--types masks` to export paired JPEGs and binary PNG masks for the detected GARMIN branding, timestamp, GPS coordinates, and speed overlay, without modifying the source video or any extracted images. The command exports both, so `full_frames` is not needed unless you also want the separate timestamp-named JPEGs.

 ```
 rct2gpx footage.mp4 --types masks --output-directory output
 ```

 The output layout is:

 ```
 output/colmap/images/footage/frame_000123.jpg
 output/colmap/masks/footage/frame_000123.jpg.png
 ```

 The mask filename is the **full image filename plus `.png`**, as required by COLMAP; no duplicate mask is written. `000123` is the zero-based source frame index, padded to at least six digits; the `frame_index` column in CSV output can map a frame to its data update. The JPEGs retain GPS/date EXIF tags and include the GPS speed tag when a bicycle speed is identified. Multiple videos can share the same `output` directory: their basenames are kept as matching subdirectories under `images` and `masks`, so use distinct video basenames.

 Each mask is a full-resolution 1920 x 1080 grayscale PNG aligned with the source frame: white (`255`) where features are allowed and black (`0`) on detected text. The mask covers recognized glyphs and visible delimiters, with a two-pixel margin to include outlines and antialiasing plus a five-pixel output buffer, rather than filling whole field boxes. The lower-left GARMIN wordmark and any detected speed digits, units, and icons are masked when present; absent overlay regions remain white. The data fields currently recognized by the parser are the timestamp, coordinates, and speeds; other unparsed text is not included. Images and masks are emitted only for successfully parsed data-update frames; no masks are written when no updates are parsed. `--types masks` does not implicitly produce GPX or CSV; omit `--types` to retain the default GPX output. It does not inpaint or obscure the video or JPEGs.

 Run feature extraction against the separate directories, then match and reconstruct:

 ```sh
 mkdir -p output/colmap/sparse
 colmap feature_extractor \
   --database_path output/colmap/database.db \
   --image_path output/colmap/images \
   --ImageReader.mask_path output/colmap/masks \
   --FeatureExtraction.use_gpu 0
 colmap sequential_matcher \
   --database_path output/colmap/database.db \
   --FeatureMatching.use_gpu 0
 colmap mapper \
   --database_path output/colmap/database.db \
   --image_path output/colmap/images \
   --output_path output/colmap/sparse
 ```

 The example uses CPU feature extraction and matching; omit the `use_gpu 0` options if your COLMAP build supports GPU acceleration. COLMAP's sequential matcher is a starting point for ordered video frames; `exhaustive_matcher` can be useful for short clips or revisited locations. The current export samples only detected data updates (about 1 Hz), not every video frame. Fast motion or sparse overlap can make that insufficient for reconstruction; higher-rate still extraction is not currently provided. The masks only exclude text recognized by rcttools (GARMIN branding, timestamp, GPS, and speed), not unparsed on-screen fields. See the [COLMAP tutorial](https://colmap.github.io/tutorial.html) for dense reconstruction and camera settings.

 ## Validation

This is not yet implemented, but given the head unit records a GPX file of its own, the results from this process can be cross-checked against the head unit file. One complication is that the embedded data is truncated to have one less digit in the latitude/longitude so any comparison would need to incorporate rounding.

## Full-frame EXIF

The `full_frames` output writes GPS tags when position or heading data is available. The RCT715 does not provide altitude, so these frames use a synthetic altitude of zero solely for COLMAP compatibility; it is not a measured elevation. GPX output is unchanged and does not include altitude.

 # Features in future releases

 - GPX validation against head unit
 - Concatenation of data for sequential video files

# Developing

## Tests
```
$ uv run -m pytest
```
