# Vehicle Tracking desktop app

This Python app opens a desktop window with Tkinter. Select a local video, enter an RTSP URL, or select a USB camera index. Choose the models, tracker, and thresholds, then click **Start AI**. A video session ends when the file ends; RTSP and USB sessions continue until you click **Stop**. Only one session runs at a time. The app stores license plates and image coordinates by track ID. You can search tracks, view trajectories, and export a session to Excel.

The sidebar has three pages: **Live monitor** for source selection and video preview, **Session history** for searching vehicles and plates, viewing trajectories, and exporting Excel, and **Model settings** for selecting backends, models, trackers, and thresholds. Every settings card has **Save** and **Reset defaults** controls. **Save** persists only that card's fields; edits in other cards remain unsaved. **Reset defaults** changes only that card's visible fields, and you can click **Save** to persist the defaults. **Start AI** uses and saves all currently visible settings.

**Live monitor** shows processing FPS, average inference time per processed frame, and cumulative inference time for the current session. Click **Show details** to open the inference breakdown over the video, and **Hide details** to close it. The breakdown lists vehicle detection, tracking, plate detection, OCR, speed estimation (when calibrated), and remaining pipeline work, with time spent on the last frame, average time per call, and call count. OCR can run more than once per frame, while plate detection and OCR run only when needed. FPS includes frame processing and preview work; inference time measures the pipeline only. The values remain visible when a video finishes and reset when a new session starts.

Selecting a track in **Session history** shows its trajectory drawn on the last frame where that vehicle was seen, plus a vehicle snapshot and a plate snapshot when the plate detector found one. The trajectory image marks the starting point, ending point, and final vehicle box in original-frame coordinates. Evidence is saved as JPEG files under `outputs/tracking_app/evidence/<session_id>/`. Plate images are retained even when OCR cannot read the text. Excel export copies the trajectory and crop images into a folder beside the workbook and lists their relative paths in the Vehicles sheet. Sessions recorded before evidence capture was added have no snapshots; run the source again to capture them.

## Install and run

Use a Python installation with Tkinter. From the project root:

```bash
python -m pip install -r tracking_app/requirements.txt
./run_app.sh
```

`run_app.sh` checks dependencies and model files, then opens the window. On this machine it uses `.venv-tracking`; choose another Python with `TRACKING_PYTHON=/path/to/python ./run_app.sh`. You can run the preflight check alone with `python -m tracking_app.check`.

Tkinter is usually included with Python. Some Linux distributions require the `python3-tk` system package. The app uses Pillow for the preview. It does not require a browser or web server.

Videos are read directly from the selected file path. RTSP sources use `rtsp://...` URLs. USB cameras are devices on the computer running the app. Settings are stored in `outputs/tracking_app/settings.json`; sessions and trajectories are stored in `outputs/tracking_app/sessions.sqlite3`.

The model list comes from `tracking_app/models.json`; tracking algorithms and YAML configurations live in `tracking_app/engine/trackers`. The app catalog accepts ONNX Runtime models that follow the output contract in `tracking_app/engine/detectors.py`. Vehicle models use the `object_detection` task; plate models use `license_plate_detection`. The default vehicle model is YOLO11n COCO for street cameras. YOLO11m VisDrone is available for drone videos. Vehicle classes, separate vehicle and plate confidence/IoU thresholds, tracker, OCR, frame stride, plate detection interval, and preview width are configurable in the window. Input dimensions come from the exported ONNX model and its catalog metadata.

Three YOLO models have been exported to ONNX: `yolo11n.onnx`, `best_yolo11m.onnx`, and `plate_yolo11s.onnx`. These large artifacts are excluded by `.gitignore`. To export them again from `.pt` checkpoints on another machine:

```bash
python -m pip install -r tracking_app/requirements-export.txt
python -m tracking_app.export_onnx
```

Exporting requires a compatible PyTorch installation. The research project's RF-DETR and Faster R-CNN checkpoints have not been converted to ONNX and are not in the app catalog.

## Modules and replacement points

| Directory | Responsibility | Contract |
|---|---|---|
| `vehicle/` | Detect vehicles | `VehicleDetector.detect(frame)` |
| `tracking/` | Assign IDs and maintain tracks | `VehicleTracker.update(frame, detections)` |
| `plate/` | Find plates within tracked vehicles | `PlateDetector.detect(frame, tracks)` |
| `ocr/` | Read text from plate crops | `PlateReader.read(crop)` |
| `pipeline/` | Connect the components | `InferencePipeline.process(frame)` |
| `engine/` | App-owned ONNX runtime, frame source, ROI adapter, and tracker implementations | `FrameSource`, `OnnxDetector`, `TrackerAdapter` |
| `ui/` | Tkinter desktop window | Calls `SessionRunner` and `SessionStore` |

`runner.py` manages the video or stream lifecycle, persistence, and preview. It accepts a `pipeline_factory` constructor argument so the whole pipeline can be replaced. The desktop app uses its own engine in `tracking_app/engine`, including ONNX adapters, frame sources, track ROI logic, tracker algorithms, and tracker configurations. It does not import `src/engine` or `src/trackers` at runtime. The research packages remain available to other project scripts. To add a backend, create a Python file in `tracking_app/plugins/`, implement its contract, and call the corresponding module's `register_backend(name, factory)`. Plugin files load when the app starts, so `runner.py` and `pipeline/session.py` do not need changes. New backend names appear in the interface. For example:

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

Models and algorithms for the `engine` backend are validated against the catalog. A custom backend should validate its own settings.
Custom pipelines can provide a plate bounding box in `PlateRead.bbox` to enable plate snapshots; vehicle snapshots use each track's bounding box. The built-in pipeline supplies the plate box even when OCR returns no text.

The default OCR backend runs two locally exported PaddleOCR models directly with ONNX Runtime: `tracking_app/models/ocr/PP-OCRv5_mobile_det/inference.onnx` and `tracking_app/models/ocr/latin_PP-OCRv5_mobile_rec/inference.onnx`. Each directory also contains `inference.yml`. This backend does not download models or require the PaddleOCR package. To use the official PaddleOCR package instead, install `tracking_app/requirements-paddle-sdk.txt` and select `paddleocr_onnx` in the app. Both models were tested with PaddleOCR and ONNX Runtime on `server22`. The YOLO plate model finds plate regions; the OCR models locate and read text in those regions. Selecting the `none` OCR backend leaves the plate text empty. Excel export uses Python's standard library. See the [PaddleOCR ONNX Runtime documentation](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html).

OCR preprocessing is configurable in **Model settings**. The default resizes plate crops by 2x before OCR; `auto` tries that image first and retries with CLAHE contrast enhancement only if the first pass fails. Resize factor, contrast mode, CLAHE limit, sharpen strength, and the direct ONNX text detection thresholds are editable. A larger resize factor can improve tiny plates but costs more inference time. After changing settings, select a track with a saved plate image in **Session history** and click **Retry selected OCR** to apply the current settings without rerunning the video. This action replaces that track's previous OCR text if a new result is found.

## Performance and accuracy settings

ONNX Runtime sessions use one thread per physical CPU core, which is faster than the default of one per logical CPU on processors with SMT. Set `TRACKING_ORT_THREADS=N` to override it. Video frames are decoded on a background thread while the previous frame is processed; USB and RTSP sources keep only the newest frame so the preview does not fall behind. Frames skipped by **Process every Nth frame** are not decoded. Trajectory points are written to SQLite in batches, and evidence images are written on a background thread.

`tracking_app/quantize_onnx.py` builds and checks quantized YOLO models: `python -m tracking_app.quantize_onnx calib --videos a.mp4 b.mp4 --output data/quant` extracts calibration and evaluation images, `python -m tracking_app.quantize_onnx quantize --model-id coco_yolo11n_onnx --images data/quant/vehicle_calib --output models/coco_yolo11n_w8a16.onnx` quantizes a catalog model (int8 weights, `--activations int16` or `uint8`), and `python -m tracking_app.quantize_onnx compare --model-id coco_yolo11n_onnx --quantized models/coco_yolo11n_w8a16.onnx --images data/quant/vehicle_eval` reports detection agreement with the float model and latency. Register the output in `models.json` to use it in the app.

Plate detection runs a model on each tracked vehicle, so it is the most expensive stage. Each plate pass, every **Detect plates every N frames** processed frames, skips vehicles smaller than **Min vehicle size for plates** pixels and vehicles whose last **Stop after N matching plate reads** reads agreed (0 disables this), then visits at most **Max vehicles per plate pass** vehicles, least recently visited first.

The vehicle confidence threshold defaults to 0.1 so ByteTrack, BoT-SORT and OC-SORT can use low-score boxes to keep occluded vehicles; a new track still needs the **Tracker threshold**. Vehicle models use class-agnostic NMS (`agnostic_nms` in `models.json`), so one vehicle scored as both car and truck yields one box, and unselected classes are removed before NMS. **Tracker frame rate** 0 uses the source FPS divided by the frame stride.

Plate crops are enlarged by **Plate crop margin** on each side before OCR, so characters at the border are not cut off. With **Plate format correction** set to `vn`, OCR text is repaired by position for Vietnamese plates (for example `O` becomes `0` in the province code and `8` becomes `B` in the series). A read that still does not match the plate syntax makes the app try the next preprocessing variant, and is kept at half confidence only when no variant gives a valid plate. Text boxes on two-line plates are read line by line, then left to right.

## Speed estimation and speeding capture

Speed estimation is off until you calibrate it. Select a source on **Live monitor** and click **Calibrate speed**. The dialog shows a frame from the source; click the 4 corners of a rectangle on the road in order around it, so that point 1 → 2 crosses the road and point 2 → 3 runs along the direction of travel, then enter the real width and length in meters. Use markings whose size you know: lane width, stop lines, dashed lane lines, or crosswalks. **Top view** shows the zone rectified to a bird's-eye view; lane lines should look parallel and keep their real spacing. **Save** stores the calibration in the **Speed estimation** settings card, which also holds the speed limit. Clear the calibration field there to turn speed estimation off. The calibration also stores the size of the frame it was drawn on; a session whose source has a different resolution runs without speed estimation and shows a warning. Calibrations saved before this check still apply, with a warning that they cannot be verified.

The calibration is a homography from the image to the road plane. A vehicle is measured while the bottom center of its box, where it touches the road, is inside the calibrated rectangle. Its speed is the slope of a least-squares fit through all its positions in meters inside the zone, which is the mean speed through the zone. A longer zone gives a longer baseline and a more reliable speed. Before it flags a vehicle the app needs at least 0.4 s and 6 positions inside the zone; 0.4 s is about 6 m at 50 km/h, but 6 positions take 6 × stride / FPS seconds (0.24 s at 25 FPS with stride 1, 0.72 s with stride 3), so the zone length needed depends on the frame stride and source FPS. Use a zone of 10 m or more along the road when possible. A jump faster than 250 km/h is treated as a tracking error and restarts the measurement.

When a vehicle's speed exceeds the limit, the app saves a full-frame snapshot once per track: the zone in yellow, the vehicle in red with its track ID, plate (if already read) and speed, and the limit and video time. The live preview shows each measured speed and marks speeding vehicles in red. In **Session history**, the table has a **Max speed** column, **Speeding only** filters the list, and the **Speeding snapshot** panel opens the full image when clicked. Excel export adds speed columns to the Vehicles sheet and a Speeding sheet that lists each violation with its snapshot and plate image.

Speed accuracy depends on the calibration. An error of 10% in the entered distances gives a 10% error in speed. Boxes of tall vehicles seen at an angle place the contact point slightly off the road, and the homography is valid only for a flat road. Check the calibration against a vehicle driven at a known speed before using the values for enforcement.

Trajectories use the bottom center of each detection box, measured in pixels in the original video. They are not GPS coordinates. If a vehicle loses its track and gets a new ID, the app does not automatically join the two segments. OCR can be wrong for blurred or occluded plates.

## Traffic heatmaps

Click **Heatmap** on **Session history** to analyze where vehicles were in the selected session. The maps are computed from the trajectory points stored in SQLite, so sessions recorded before this feature can be analyzed too, and nothing extra runs during inference. Each point is a vehicle's road contact point (bottom center of its box).

| Analysis | What each place shows | Typical use |
|---|---|---|
| Occupancy | Vehicle-seconds spent there, per 40×40 px | Busy areas, congestion, waiting zones |
| Traffic flow | Number of distinct vehicles that passed through | Main lanes and turning paths; a vehicle waiting in one spot still counts once |
| Slow / stopped | Vehicle-seconds while the contact point moved less than **Slow below** box heights per second (default 0.3) | Queues, illegal parking, stops near crossings |

Filter by vehicle class and by video time (**From** / **To** in seconds), adjust the opacity, and click **Save image** to keep a PNG. The status line shows the number of tracks and points, the total vehicle-seconds and the hotspot position. Speed in the slow analysis is measured in box heights per second, so it does not depend on the distance to the camera and needs no speed calibration.

Sessions save their first frame as `evidence/<session_id>/background.jpg` to draw the maps on. Older sessions use their latest trajectory image instead. Points of boxes ending within 1% of the frame height from the bottom edge are ignored: those vehicles are cut off by the frame, so the box bottom is the border, not the road contact point. A gap longer than 1 s in a track counts as a lost track, not as presence.

Excel export adds a **Heatmap** sheet and the three heatmap images (`heatmap_occupancy.jpg`, `heatmap_flow.jpg`, `heatmap_slow.jpg`) to the evidence folder. The sheet lists each analysis with its totals and hotspot, then each map summed over an 8 × 6 grid of the frame (vehicle-seconds per zone, or the largest vehicle count in the zone for flow) so zones can be compared or charted in the spreadsheet. The heatmap code is in `tracking_app/heatmap.py`.
