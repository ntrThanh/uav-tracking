# Vehicle Tracking desktop app

This Python app opens a desktop window with Tkinter. Select a local video, enter an RTSP URL, or select a USB camera index. Choose the models, tracker, and thresholds, then click **Start**. A video session ends when the file ends; RTSP and USB sessions continue until you click **Stop**. Only one session runs at a time. The app stores license plates and image coordinates by track ID. You can search tracks, view trajectories, and export a session to Excel.

The window is in Vietnamese or English; switch at the bottom left. It has three pages.

- **Analyze**: press the three numbered buttons. **1. Choose video** (or type an RTSP address or USB camera number), **2. Draw line** (optional: drag across the road to count vehicles in both directions), **3. Start**. The page shows the vehicle count, the count per direction, progress and processing speed. **Details** lists the time spent in each step.
- **Results**: **Traffic flow** shows totals, a chart over time and a table per vehicle type. **Edit line** recounts a finished session with another line, without running the video again. **Vehicle list** shows plates, paths and snapshots. **Heatmap** and **Export files** are on the right.
- **Settings**: scene (street camera or drone), processing (**Fast** reads every 3rd frame, **Thorough** every frame), speed limit, and the four models: find vehicles, find plates, read plates, tracking. **Add model...** registers your own file, see [Models](#add-your-own-models). **Show advanced** opens the thresholds. Each card has its own **Save** and **Defaults**.

Selecting a track in **Results** shows its trajectory drawn on the last frame where that vehicle was seen, plus a vehicle snapshot and a plate snapshot when the plate detector found one. The trajectory image marks the starting point, ending point, and final vehicle box in original-frame coordinates. Evidence is saved as JPEG files under `outputs/tracking_app/evidence/<session_id>/`. Plate images are retained even when OCR cannot read the text. Excel export copies the trajectory and crop images into a folder beside the workbook and lists their relative paths in the Vehicles sheet. Sessions recorded before evidence capture was added have no snapshots; run the source again to capture them.

## Counting and exports

A vehicle is counted when the bottom center of its box passes through the drawn line and gets clear of it, at most once per direction. Direction 1 leads to the side marked `1` on the video. Counting assumes a camera that does not move. If a track is lost near the line and gets a new ID, that crossing can be missed.

**Export files** creates a new folder with any of these files:

| File | Content |
|---|---|
| `video.mp4` | The original video with boxes, plates, trails, the line and running counts (H.264, no sound) |
| `report.xlsx` | Vehicles, speeding, trajectories, heatmaps and flow, in the current language |
| `flow.csv` | `time_s,class,vehicles,direction_1,direction_2,total_1,total_2`, one row per second and class |
| `tracks.json` | Video information, crossings, and per track: class, plate, frames, boxes `[x,y,w,h]`, box centers |
| `tracks_mot.txt` | MOTChallenge: `frame,id,x,y,w,h,conf,class,-1,-1`; frames start at 1, class is the model's class number |

Video files are read again to draw `video.mp4`, so keep the original; if it moved, the app asks for it. Camera sessions cannot be read again: they are recorded while running when **Record video** is on, until less than 1 GB of disk space is left.

Counting, flow statistics, CSV, MOT, JSON and MP4 encoding are written in Rust (`tracking_app/native`). Rows are streamed, so memory does not grow with the session length. Model inference stays in ONNX Runtime, which is native code already.

## Install and run

Use a Python installation with Tkinter. From the project root:

```bash
python -m pip install -r tracking_app/requirements.txt
python -m tracking_app.build_native
./run_app.sh
```

`build_native` compiles the Rust module and needs [Rust](https://rustup.rs) and a C++ compiler; install NASM too for faster MP4 encoding. `run_app.sh` runs it when the module is missing and Rust is installed. Without the module the app still tracks vehicles, but cannot count or export. The packaged app already contains it.

`run_app.sh` checks dependencies and model files, then opens the window. On this machine it uses `.venv-tracking`; choose another Python with `TRACKING_PYTHON=/path/to/python ./run_app.sh`. You can run the preflight check alone with `python -m tracking_app.check`.

Tkinter is usually included with Python. Some Linux distributions require the `python3-tk` system package. The app uses Pillow for the preview. It does not require a browser or web server.

Videos are read directly from the selected file path. RTSP sources use `rtsp://...` URLs. USB cameras are devices on the computer running the app. Settings are stored in `outputs/tracking_app/settings.json`; sessions and trajectories are stored in `outputs/tracking_app/sessions.sqlite3`.

The model list comes from `tracking_app/models.json`; tracking algorithms and YAML configurations live in `tracking_app/engine/trackers`. The app catalog accepts ONNX Runtime models that follow the output contract in `tracking_app/engine/detectors.py`. Vehicle models use the `object_detection` task; plate models use `license_plate_detection`. The default vehicle model is YOLO11n COCO for street cameras. YOLO11m VisDrone is available for drone videos. Vehicle classes, separate vehicle and plate confidence/IoU thresholds, tracker, OCR, frame stride, plate detection interval, and preview width are configurable in the window. Input dimensions come from the exported ONNX model and its catalog metadata.

Three YOLO models have been exported to ONNX: `yolo11n.onnx`, `best_yolo11m.onnx`, and `plate_yolo11s.onnx`. These large artifacts are excluded by `.gitignore` and published in the [`models-v1` release](https://github.com/ntrThanh/uav-tracking/releases/tag/models-v1). Download them from the repository root (in Windows PowerShell, use `curl.exe`):

```bash
curl -fL --create-dirs -o tracking_app/models/vehicle/yolo11n.onnx https://github.com/ntrThanh/uav-tracking/releases/download/models-v1/yolo11n.onnx
curl -fL --create-dirs -o tracking_app/models/vehicle/best_yolo11m.onnx https://github.com/ntrThanh/uav-tracking/releases/download/models-v1/best_yolo11m.onnx
curl -fL --create-dirs -o tracking_app/models/plate/plate_yolo11s.onnx https://github.com/ntrThanh/uav-tracking/releases/download/models-v1/plate_yolo11s.onnx
```

To export them again instead, if you have the `.pt` checkpoints:

```bash
python -m pip install -r tracking_app/requirements-export.txt
python -m tracking_app.export_onnx
```

Exporting requires a compatible PyTorch installation. The research project's RF-DETR and Faster R-CNN checkpoints have not been converted to ONNX and are not in the app catalog.

DeepSORT and BoT-SORT use the OSNet appearance model `tracking_app/models/reid/osnet_x0_25_msmt17.onnx`, which is included in the repository. They run on ONNX Runtime and do not need PyTorch.

## Double-click package

`installer/` builds a folder that contains Python, all libraries and all models, so users do not install anything or type commands. In a clean environment, with the models downloaded:

```bash
python -m pip install -r installer/requirements.txt
python -m tracking_app.build_native
python installer/build.py
```

The result is `dist/GiamSatGiaoThong-Linux.tar.gz` or `dist/GiamSatGiaoThong-Windows.zip`. A package only runs on the system it was built on; a Linux package needs a distribution at least as new as the build machine. The `Package desktop app` workflow in GitHub Actions builds and tests both. Pushing a tag such as `app-v1.0.0` also publishes both packages as a GitHub release, with the text of `installer/RELEASE_NOTES.md`. The packaged app stores results, settings and `app.log` in `%LOCALAPPDATA%\GiamSatGiaoThong` on Windows and `~/.local/share/GiamSatGiaoThong` on Linux. To check a built package, run `GiamSatGiaoThong --self-test VIDEO REPORT.txt`.

### Publish a new version

1. Change `version` in `config/defaults/version.json` and describe the changes in `installer/RELEASE_NOTES.md`.
2. Commit, then push the tag with the same number, for example `git tag app-v1.2.0 && git push origin app-v1.2.0`.

GitHub Actions builds and tests both packages, including an update of the package by itself, and publishes them only if everything passes. Installed copies from version 1.1.0 on look for a newer `app-v*` release when they start and show an update button in the sidebar. The download is checked against the SHA-256 published by GitHub. `tracking_app/updates/installation.py` describes how the files are replaced. A copy that runs from source only opens the release page; update it with `git pull`.

## Architecture

The app is a modular monolith: one program made of modules with clear borders. A module may import only modules listed above it, and only through that module's `__init__.py` (`engine`, `common`, `config.paths` and `config.tuning` are the exceptions). `tests/test_architecture.py` checks these rules on every import.

| Module | Responsibility |
|---|---|
| `common/`, `engine/` | Small helpers; the ONNX runtime, frame source and tracking algorithms |
| `config/`, `i18n/` | Paths, settings and tuning values; translations |
| `catalog/` | List of built-in and user models |
| `updates/` | Find, download and install a newer package |
| `vehicle/`, `plate/`, `tracking/`, `ocr/`, `speed/`, `counting/`, `rendering/` | One feature each; they do not know each other |
| `pipeline/`, `storage/` | Run the features on one frame; SQLite and evidence images |
| `sessions/`, `reporting/` | Run a whole video or stream; flow, heatmaps and exported files |
| `plugins/` | Your own backends |
| `bootstrap.py` | Connects all modules and creates the services |
| `remote/`, `ui/` | Model server prototype; the Tkinter window |

### Where values are kept

| File | Content |
|---|---|
| `models.json` | Models, OCR models, trackers, vehicle class names |
| `config/defaults/settings.json` | Default of every setting in the window |
| `config/defaults/limits.json` | Allowed range of each setting |
| `config/defaults/tuning.json` | Internal values: buffers, image quality, time limits, heatmap and window parameters |
| `config/defaults/version.json` | Version of the app; equal to the release tag |
| `config/defaults/migrations.json` | How settings saved by older versions are updated |
| `ocr/plate_rules/vn.json` | Vietnamese plate rules and province codes |
| `i18n/vi.json` | Vietnamese text |

### Extending the app

- **Language**: add `i18n/<code>.json` with the same structure as `vi.json`.
- **Export format**: add its file name and its writer in `reporting/export.py`.
- **Backend**: create a Python file in `plugins/`, implement the contract and call `register_backend(name, factory)` of the module. It is loaded when the app starts and appears in the interface.

| Module | Contract |
|---|---|
| `vehicle` | `VehicleDetector.detect(frame)` |
| `tracking` | `VehicleTracker.update(frame, detections)` |
| `plate` | `PlateDetector.detect(frame, tracks)` |
| `ocr` | `PlateReader.read(crop)` |

```python
# tracking_app/plugins/my_ocr.py
from tracking_app.ocr import register_backend


class MyReader:
    def __init__(self, settings):
        self.minimum = settings.ocr_confidence

    def read(self, crop):
        # Return (plate_text, confidence) or None.
        return None


register_backend("my_ocr", MyReader)
```

`SessionRunner` also accepts a `pipeline_factory` and a `source_factory`, so the whole pipeline or the video source can be replaced. The app does not import `src/engine` or `src/trackers`; those research packages remain available to other project scripts.

Coding conventions are in `tracking_app/ruff.toml`. Check the code with `ruff check tracking_app` and `python -m pytest tests`.

Models and algorithms for the `engine` backend are validated against the catalog. A custom backend should validate its own settings.
Custom pipelines can provide a plate bounding box in `PlateRead.bbox` to enable plate snapshots; vehicle snapshots use each track's bounding box. The built-in pipeline supplies the plate box even when OCR returns no text.

### Add your own models

- **Find vehicles**, **Find plates**: any YOLO detection model exported to ONNX by Ultralytics (`yolo export format=onnx`). Class names and image size are read from the file. RF-DETR and Faster R-CNN files are not supported.
- **Read plates**: pick `inference.onnx` in a folder that also has `inference.yml` (PaddleOCR text recognition) or `plate_config.yaml` (fast-plate-ocr).

The file is checked by running it once and stays where it is; the list is saved in `models.json` in the app's data folder. If the file is later moved or deleted, the app returns to the default model.

Two [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) models (MIT license) are included as alternatives to PaddleOCR.

The default OCR backend runs two locally exported PaddleOCR models directly with ONNX Runtime: `tracking_app/models/ocr/PP-OCRv5_mobile_det/inference.onnx` and `tracking_app/models/ocr/latin_PP-OCRv5_mobile_rec/inference.onnx`. Each directory also contains `inference.yml`. This backend does not download models or require the PaddleOCR package. To use the official PaddleOCR package instead, install `tracking_app/requirements-paddle-sdk.txt` and select `paddleocr_onnx` in the app. Both models were tested with PaddleOCR and ONNX Runtime on `server22`. The YOLO plate model finds plate regions; the OCR models locate and read text in those regions. Selecting the `none` OCR backend leaves the plate text empty. Excel export uses Python's standard library. See the [PaddleOCR ONNX Runtime documentation](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html).

OCR preprocessing is configurable in **Settings**. The default resizes plate crops by 3x before OCR; `auto` tries that image first and retries with CLAHE contrast enhancement only if the first pass fails. Resize factor, contrast mode, CLAHE limit, sharpen strength, and the direct ONNX text detection thresholds are editable. A larger resize factor can improve tiny plates but costs more inference time. After changing settings, select a track with a saved plate image in **Results** and click **Read plate again** to apply the current settings without rerunning the video. This action replaces that track's previous OCR text if a new result is found.

## Performance and accuracy settings

ONNX Runtime sessions use one thread per physical CPU core, which is faster than the default of one per logical CPU on processors with SMT. Set `TRACKING_ORT_THREADS=N` to override it. Video frames are decoded on a background thread while the previous frame is processed; USB and RTSP sources keep only the newest frame so the preview does not fall behind. Frames skipped by **Process every Nth frame** are not decoded. Trajectory points are written to SQLite in batches, and evidence images are written on a background thread.

`tracking_app/quantize_onnx.py` builds and checks quantized YOLO models: `python -m tracking_app.quantize_onnx calib --videos a.mp4 b.mp4 --output data/quant` extracts calibration and evaluation images, `python -m tracking_app.quantize_onnx quantize --model-id coco_yolo11n_onnx --images data/quant/vehicle_calib --output models/coco_yolo11n_w8a16.onnx` quantizes a catalog model (int8 weights, `--activations int16` or `uint8`), and `python -m tracking_app.quantize_onnx compare --model-id coco_yolo11n_onnx --quantized models/coco_yolo11n_w8a16.onnx --images data/quant/vehicle_eval` reports detection agreement with the float model and latency. Register the output in `models.json` to use it in the app.

Plate detection runs a model on each tracked vehicle, so it is the most expensive stage. Each plate pass, every **Detect plates every N frames** processed frames, skips vehicles smaller than **Min vehicle size for plates** pixels and vehicles whose last **Stop after N matching plate reads** reads agreed (0 disables this), then visits at most **Max vehicles per plate pass** vehicles, least recently visited first.

The vehicle confidence threshold defaults to 0.1 so ByteTrack, BoT-SORT and OC-SORT can use low-score boxes to keep occluded vehicles; a new track still needs the **Tracker threshold**. Vehicle models use class-agnostic NMS (`agnostic_nms` in `models.json`), so one vehicle scored as both car and truck yields one box, and unselected classes are removed before NMS. **Tracker frame rate** 0 uses the source FPS divided by the frame stride.

Plate crops are enlarged by **Plate crop margin** on each side before OCR, so characters at the border are not cut off. With **Plate format correction** set to `vn`, OCR text is repaired by position for Vietnamese plates (for example `O` becomes `0` in the province code and `8` becomes `B` in the series). The rule knows the layouts of cars, motorbikes (`29-K6`, `29-AB`), special series (`LD`, `KT`, ...), electric motorbikes and tractors (`MĐ1`-`MĐ9`, `MK1`-`MK9`), foreign plates (`80-441-NG-02`) and army plates (`TM 12-34`), and the province codes in use. Đ is written as D. A read that still does not match the plate syntax makes the app try the next preprocessing variant, and is kept at half confidence only when no variant gives a valid plate. Each text line gets a tilted box that follows it and is turned level before reading, as in PaddleOCR, so tilted plates can be read. Two-line plates are read top line first, also when tilted.

## Speed estimation and speeding capture

Speed estimation is off until you calibrate it. Select a source on **Analyze** and click **Speed: off**. The dialog shows a frame from the source; click the 4 corners of a rectangle on the road in order around it, so that point 1 → 2 crosses the road and point 2 → 3 runs along the direction of travel, then enter the real width and length in meters. Use markings whose size you know: lane width, stop lines, dashed lane lines, or crosswalks. **Top view** shows the zone rectified to a bird's-eye view; lane lines should look parallel and keep their real spacing. **Save** stores the calibration in the **Speed estimation** settings card, which also holds the speed limit. Clear the calibration field there to turn speed estimation off. The calibration also stores the size of the frame it was drawn on; a session whose source has a different resolution runs without speed estimation and shows a warning. Calibrations saved before this check still apply, with a warning that they cannot be verified.

The calibration is a homography from the image to the road plane. A vehicle is measured while the bottom center of its box, where it touches the road, is inside the calibrated rectangle. Its speed is the slope of a least-squares fit through all its positions in meters inside the zone, which is the mean speed through the zone. A longer zone gives a longer baseline and a more reliable speed. Before it flags a vehicle the app needs at least 0.4 s and 6 positions inside the zone; 0.4 s is about 6 m at 50 km/h, but 6 positions take 6 × stride / FPS seconds (0.24 s at 25 FPS with stride 1, 0.72 s with stride 3), so the zone length needed depends on the frame stride and source FPS. Use a zone of 10 m or more along the road when possible. A jump faster than 250 km/h is treated as a tracking error and restarts the measurement.

When a vehicle's speed exceeds the limit, the app saves a full-frame snapshot once per track: the zone in yellow, the vehicle in red with its track ID, plate (if already read) and speed, and the limit and video time. The live preview shows each measured speed and marks speeding vehicles in red. In **Results**, the table has a **Max speed** column, **Speeding only** filters the list, and the **Speeding snapshot** panel opens the full image when clicked. Excel export adds speed columns to the Vehicles sheet and a Speeding sheet that lists each violation with its snapshot and plate image.

Speed accuracy depends on the calibration. An error of 10% in the entered distances gives a 10% error in speed. Boxes of tall vehicles seen at an angle place the contact point slightly off the road, and the homography is valid only for a flat road. Check the calibration against a vehicle driven at a known speed before using the values for enforcement.

Trajectories use the bottom center of each detection box, measured in pixels in the original video. They are not GPS coordinates. If a vehicle loses its track and gets a new ID, the app does not automatically join the two segments. OCR can be wrong for blurred or occluded plates.

## Traffic heatmaps

Click **Heatmap** on **Results** to analyze where vehicles were in the selected session. The maps are computed from the trajectory points stored in SQLite, so sessions recorded before this feature can be analyzed too, and nothing extra runs during inference. Each point is a vehicle's road contact point (bottom center of its box).

| Analysis | What each place shows | Typical use |
|---|---|---|
| Occupancy | Vehicle-seconds spent there, per 40×40 px | Busy areas, congestion, waiting zones |
| Traffic flow | Number of distinct vehicles that passed through | Main lanes and turning paths; a vehicle waiting in one spot still counts once |
| Slow / stopped | Vehicle-seconds while the contact point moved less than **Slow below** box heights per second (default 0.3) | Queues, illegal parking, stops near crossings |

Filter by vehicle class and by video time (**From** / **To** in seconds), adjust the opacity, and click **Save image** to keep a PNG. The status line shows the number of tracks and points, the total vehicle-seconds and the hotspot position. Speed in the slow analysis is measured in box heights per second, so it does not depend on the distance to the camera and needs no speed calibration.

Sessions save their first frame as `evidence/<session_id>/background.jpg` to draw the maps on. Older sessions use their latest trajectory image instead. Points of boxes ending within 1% of the frame height from the bottom edge are ignored: those vehicles are cut off by the frame, so the box bottom is the border, not the road contact point. A gap longer than 1 s in a track counts as a lost track, not as presence.

Excel export adds a **Heatmap** sheet and the three heatmap images (`heatmap_occupancy.jpg`, `heatmap_flow.jpg`, `heatmap_slow.jpg`) to the evidence folder. The sheet lists each analysis with its totals and hotspot, then each map summed over an 8 × 6 grid of the frame (vehicle-seconds per zone, or the largest vehicle count in the zone for flow) so zones can be compared or charted in the spreadsheet. The heatmap code is in `tracking_app/reporting/heatmap.py`.
