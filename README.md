<div align="center">

<img src="docs/vision-lab.svg" width="100%" alt="Animated illustrative computer vision interface"/>

# Multi-Person Computer Vision & Behavior Analytics

**Transform video frames into tracked-person trajectories, behavior labels and structured spatial events.**

![Python](https://img.shields.io/badge/Python-000000?style=for-the-badge&logo=python&logoColor=39FF88)
![YOLO11](https://img.shields.io/badge/YOLO11-087F35?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-000000?style=for-the-badge&logo=opencv&logoColor=39FF88)
![ByteTrack](https://img.shields.io/badge/ByteTrack-087F35?style=for-the-badge)
[![Demo](https://img.shields.io/badge/WATCH-DEMO-39FF88?style=for-the-badge&logo=youtube&logoColor=black)](demo/Generic%20PnP%20Monitor%20%28Display%29%202026-12-12%2009.27%20PM.mp4)

[Architecture](#system-architecture) • [Results](#recorded-results) • [Quick start](#quick-start) • [Technical reference](#technical-reference)

</div>

## Research overview

An educational computer vision pipeline combining pretrained object detection, multi-object tracking, optional pose estimation and configurable polygon analytics. It processes one authorized video or camera source at a time and exports annotated video and timestamped events. It does not identify people or infer intent.

| Detection & tracking | Spatial intelligence |
| :--- | :--- |
| YOLO11n person detection, bounding boxes, confidence and short-term ByteTrack IDs. | Polygon membership, entry/exit, cumulative dwell and stationary-duration rules. |
| **Behavior estimation** | **Visual analytics** |
| Walking, standing and optional wrist-above-shoulder heuristic. | Trajectory trails, zone outlines, FPS, annotated MP4 and structured JSON. |

## Recorded results

| Committed event log | Earlier documented CPU run |
| :---: | :---: |
| **78 event records** | **4.26 processing FPS** |
| **32 zone transitions** | **30.03 seconds of video** |
| **2 distinct track IDs** | **14 tests passed (recorded)** |

<img src="docs/event-distribution.svg" width="100%" alt="Bar chart of actual committed event counts"/>

The committed JSON spans 00:00:00.00–00:00:58.43 and contains 16 entries, 16 exits, 23 walking, 21 standing and 2 hand-raised/reaching records. Track IDs are not unique identities. The older audit describes a separate 31-event webcam run without zone transitions; its FPS and test results were not rerun for this redesign. No ground-truth accuracy benchmark is available.

## Demo & evidence

| Artifact | Explore |
|---|---|
| Screen-recorded demo | [Open video](demo/Generic%20PnP%20Monitor%20%28Display%29%202026-12-12%2009.27%20PM.mp4) |
| Annotated output | [MP4](Casino_CV_Analytics/output/annotated_video.mp4) |
| Structured analytics | [events.json](Casino_CV_Analytics/output/events.json) |
| Historical verification | [Audit report](Casino_CV_Analytics/AUDIT_REPORT.md) |

![Animated illustration of Tracking pipeline](docs/project-motion.svg)

## System architecture

```mermaid
flowchart TD
 A[Camera or video] --> B[OpenCV capture and timing]
 B --> C[Optional gamma adjustment]
 C --> D[YOLO11n person detection]
 D --> E[ByteTrack association]
 E --> F[Motion and optional pose heuristics]
 E --> G[Polygon membership and dwell]
 F --> H[Event logger]
 G --> H
 F --> I[Visual overlay]
 G --> I
 H --> J[JSON events]
 I --> K[Annotated MP4]
```

## Quick start

For a machine without a display, set `runtime.display` to `false` in [config.yaml](Casino_CV_Analytics/config.yaml). Video and event output can still be written.

Run from the actual project subdirectory:

```powershell
git clone https://github.com/rishav-84ya/multi-person-computer-vision-analytics-Starting-GitHub-profile-setup-session.git
cd multi-person-computer-vision-analytics-Starting-GitHub-profile-setup-session/Casino_CV_Analytics
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --camera 0 --max-seconds 60
```

For tests, install pytest separately if necessary: `python -m pip install pytest`, then `python -m pytest -q`. Use authorized footage only; calibrate polygon coordinates to the actual camera. Model weights are present in the repository tree; their integrity and compatibility have not been checked here.

## Source explorer

| Module | Responsibility |
|---|---|
| [main.py](Casino_CV_Analytics/main.py) | Pipeline orchestration |
| [config.yaml](Casino_CV_Analytics/config.yaml) | Model and zone configuration |
| [detection/detector.py](Casino_CV_Analytics/detection/detector.py) | YOLO and ByteTrack |
| [behavior/action_classifier.py](Casino_CV_Analytics/behavior/action_classifier.py) | Motion and pose heuristics |
| [analytics/zone_manager.py](Casino_CV_Analytics/analytics/zone_manager.py) | Zone transitions and dwell |
| [logging_utils/event_logger.py](Casino_CV_Analytics/logging_utils/event_logger.py) | JSON event logging |
| [visualization/overlay.py](Casino_CV_Analytics/visualization/overlay.py) | Annotated video overlay |
| [tests/test_analytics.py](Casino_CV_Analytics/tests/test_analytics.py) | Automated tests |
| [LICENSE](Casino_CV_Analytics/LICENSE) | Project license |

## Technical reference

The original engineering documentation follows, with historical observations retained for reproducibility. Paths in that reference are relative to [Casino_CV_Analytics/](Casino_CV_Analytics/). The original documentation's statements about absent weights and outputs predate the currently committed artifacts.

### Original project documentation

A Python project that detects people in video, assigns short-term tracking IDs, checks
whether each person is inside configured polygon zones, estimates simple movement and
pose labels, draws an annotated video, and writes timestamped JSON events.

This is an educational/practical-assignment baseline. It is not production surveillance
software, does not identify people, and has not been evaluated against annotated
ground-truth footage.

#### What the system does

```text
Camera or video
    -> read frames and source timing
    -> optional low-light gamma adjustment for inference
    -> YOLO person detection + persistent ByteTrack IDs
    -> movement and optional pose-based behavior labels
    -> polygon-zone membership, entry/exit, dwell, and loitering
    -> event JSON + visual overlay and trajectory trails
    -> annotated MP4 and event log
```

Each detection is represented by a bounding box, track ID, confidence, and center point.
The center point is used for zone membership and movement estimates. For a live camera,
event timestamps, dwell, and movement use elapsed capture time; for a video file, they
use the source video's frame timing.

#### Project layout

| Path | Purpose |
|---|---|
| `main.py` | Command-line interface and orchestration of capture, models, analytics, output, and cleanup. |
| `config.yaml` | Model names, thresholds, behavior settings, zones, preview, and output directory. |
| `bytetrack.yaml` | ByteTrack association thresholds and lost-track buffer. |
| `detection/detector.py` | YOLO person detection and persistent ByteTrack tracking. |
| `tracking/tracker.py` | Compatibility import that re-exports `PersonTracker`; implementation is in `detection/detector.py`. |
| `behavior/action_classifier.py` | Track-center motion labels and optional pose-based raised-hand heuristic. |
| `analytics/zone_manager.py` | Polygon membership, zone transitions, cumulative dwell, lost-track closure, and loitering. |
| `logging_utils/event_logger.py` | Builds and writes the JSON event list. |
| `visualization/overlay.py` | Draws zones, person boxes/labels, trails, dwell, and FPS. |
| `tests/test_analytics.py` | Unit and synthetic video/camera tests. |
| `output/` | Generated `annotated_video.mp4` and `events.json`. |

The `__init__.py` files mark the feature directories as Python packages. There is no
sample input video in the project; provide authorized footage or use a connected camera.

#### End-to-end pipeline

1. **Load options.** `main.py` reads `config.yaml`, validates that it is a YAML mapping,
   checks the input source, and creates the output directory.
2. **Open capture.** OpenCV opens either the selected camera index or input file, reads
   the first frame to determine dimensions, and obtains the source FPS (using a configured
   fallback if the capture does not report a valid FPS).
3. **Prepare models and outputs.** The app opens an MP4 writer, initializes the detector
   and tracker, creates the zone and behavior analyzers, and prepares the event logger.
   Ultralytics may download model weights the first time they are needed.
4. **Detect and track.** YOLO detects COCO class `0` (person). Ultralytics' persistent
   ByteTrack integration associates detections between processed frames and provides
   track IDs. IDs can change or disappear during difficult occlusions.
5. **Estimate behavior.** Center displacement over elapsed time estimates speed in
   pixels/second. Depending on the configured threshold, the motion label is Walking or
   Standing. Optionally, a pose model checks whether a wrist is above a shoulder and
   labels the person Hand Raised / Reaching.
6. **Analyze zones.** OpenCV tests the person's bounding-box center against each
   configured polygon. The first inside observation generates `ZONE_ENTER`; leaving
   generates `ZONE_EXIT`. Dwell accumulates across visits for the same track and zone.
   A stationary center can be labeled Loitering after the configured duration.
7. **Write events.** Behavior-state changes and zone transitions are recorded with a
   timestamp, track ID, zone name, action, and dwell seconds. An ongoing zone visit is
   closed at video end.
8. **Annotate and save.** The app draws polygons, person boxes and IDs, action labels,
   dwell, trails, frame count, and smoothed FPS. It writes the annotated MP4 and shows a
   preview unless preview is disabled. Camera output repeats annotated frames when
   processing is slower than the camera so the saved clip approximates capture duration.
9. **Clean up and report.** Capture, writer, and preview resources are released. The app
   reports output paths, processed frame count, average processing FPS, smoothed FPS, and
   machine information.

#### Function and class reference

#### `main.py`

| Function or entry point | Responsibility |
|---|---|
| `load_config(path)` | Reads YAML and rejects a top-level value that is not a mapping. Missing files and YAML parse errors surface to the caller. |
| `enhance_low_light(frame, gamma)` | Validates gamma and optionally brightens a copy for model inference. `gamma=1.0` returns the input unchanged; output video still uses the original frame. |
| `process_video(input_path, config_path, max_seconds=None, camera_index=None)` | Runs the full pipeline. Supports file and camera sources, bounded runs, timing, event logging, overlays, video writing, cleanup, and a final run report. |
| `if __name__ == "__main__"` | Defines mutually exclusive `--input`/`--camera` arguments, configuration and duration options, then calls `process_video`. |

#### Detection and tracking

**`PersonTracker`** in `detection/detector.py`

| Method | Responsibility |
|---|---|
| `__init__(model_path, tracking_cfg)` | Loads the configured Ultralytics YOLO model and stores tracking options. |
| `update(frame)` | Runs persistent tracking with the configured ByteTrack file and person class. Returns a list of people containing `track_id`, `bbox`, `confidence`, and `center`; returns an empty list when there are no tracked person boxes. |

`tracking/tracker.py` is a compatibility shim importing this class; it does not define a
second tracker. The helper is an off-the-shelf detector/tracker configuration, not a
custom re-identification model.

#### Behavior

**`BehaviorAnalyzer`** in `behavior/action_classifier.py`

| Function or method | Responsibility |
|---|---|
| `iou_xyxy(a, b)` | Computes intersection-over-union for two `[x1, y1, x2, y2]` boxes; used to associate pose boxes with tracked people. |
| `__init__(pose_model_path, cfg)` | Initializes per-track history and pose cache. Loads the optional pose model when enabled; if model loading fails, reports a warning and continues with motion-only labels. |
| `update(frame, persons, frame_index, fps=None, timestamp_seconds=None)` | Calculates pixel/second center speed, assigns Walking or Standing, periodically evaluates pose keypoints for the raised-hand heuristic, expires cached pose labels, prunes stale tracks, and returns a `track_id -> action` mapping. |

Pose evaluation runs every `pose_interval` processed frames. It matches pose boxes to
tracked boxes using IoU and checks COCO shoulder/wrist keypoints. The result is a simple
heuristic, not semantic action recognition. Sitting is not currently classified.

#### Zone analytics

**`ZoneManager`** in `analytics/zone_manager.py`

| Method | Responsibility |
|---|---|
| `__init__(zone_configs, loitering_seconds, stationary_threshold_px, max_missing_frames)` | Converts configured polygon points to OpenCV/NumPy data and initializes active visits, cumulative dwell, and track history. Polygons must contain at least three 2D points. |
| `_inside(point, polygon)` | Uses OpenCV polygon testing to decide whether a center point lies inside or on the polygon boundary. |
| `update(persons, frame_index, fps, logger, timestamp_seconds=None)` | Updates zone membership and dwell, logs entry/exit events, checks stationary duration for loitering, preserves brief detection gaps, and closes visits for long-lost tracks at their last observation. |
| `close_all(frame_index, fps, logger, timestamp_seconds=None)` | Closes any active zone visits when processing ends, logging `ZONE_EXIT_VIDEO_END` and cumulative dwell. |

Dwell totals are maintained per `(track_id, zone_name)` and accumulate over multiple
visits. When `timestamp_seconds` is not supplied, the manager derives time from frame
index and FPS.

#### Logging and visualization

**`EventLogger`** in `logging_utils/event_logger.py`

| Method | Responsibility |
|---|---|
| `__init__(path)` | Stores the destination path, creates its parent directory, and starts an in-memory event list. |
| `log(frame_index, fps, track_id, zone, action, dwell_time_sec, timestamp_seconds=None)` | Adds one record. Uses an explicit elapsed timestamp when supplied; otherwise derives it from frame index and FPS. |
| `close()` | Writes all collected records as formatted JSON. |

**Functions in `visualization/overlay.py`**

| Function | Responsibility |
|---|---|
| `color_for_id(track_id)` | Produces a consistent display color from a track ID. |
| `reset_overlay_state()` | Clears saved trail and last-seen data between pipeline runs. |
| `draw_overlay(frame, persons, actions, zone_states, zone_configs, fps, frame_index)` | Draws configured zone boundaries and labels, tracked person boxes, IDs, action labels, zone/dwell text, center trails, FPS, frame number, and person count. It also removes old trails. |

#### Configuration guide

Edit `config.yaml` for the target video or camera. Zone coordinates are **pixels in the
input frame**, not percentages.

| Setting | Meaning | Current example |
|---|---|---|
| `models.detection` | Ultralytics detector weights. | `yolo11n.pt` |
| `models.pose` | Pose-model weights. | `yolo11n-pose.pt` |
| `tracking.tracker_yaml` | ByteTrack configuration file. | `bytetrack.yaml` |
| `tracking.track_buffer` | Track-loss grace buffer in processed frames; also used by analytics cleanup. | `30` |
| `tracking.confidence` | Detector confidence cutoff. | `0.25` |
| `tracking.iou` | Detector NMS IoU threshold. | `0.50` |
| `tracking.image_size` | Detector inference image size. Larger sizes can improve small-person detection but cost more time. | `640` |
| `tracking.device` | Inference device accepted by Ultralytics, such as `cpu` or a supported GPU selector. | `cpu` |
| `behavior.enable_pose` | Enables the pose-based label. | `true` |
| `behavior.pose_interval` | Run pose estimation every N processed frames. Larger values reduce computation but make pose updates less frequent. | `5` |
| `behavior.pose_image_size` / `pose_confidence` | Pose inference size and confidence cutoff. | `320` / `0.35` |
| `behavior.walking_px_per_sec` | Center-speed threshold for Walking versus Standing. It depends on resolution and perspective and must be tuned. | `18` |
| `behavior.max_track_gap_frames` | How long behavior history is retained when a track is absent. | `30` |
| `analytics.loitering_seconds` | Stationary time before the Loitering label is applied. | `15` |
| `analytics.stationary_threshold_px` | Center displacement that resets stationary timing. | `12` |
| `preprocessing.low_light_gamma` | Optional gamma adjustment for inference. `1.0` disables it; below `1.0` brightens. | `1.0` |
| `runtime.display` | Show or disable the OpenCV preview window. | `true` |
| `paths.output_dir` | Destination for the MP4 and JSON files. | `output` |
| `zones[].name` / `zones[].points` | Zone label and polygon vertices `[[x1,y1], ...]`. Configure at least three points per polygon. | Two sample zones |

`bytetrack.yaml` separately defines high/low detection association thresholds, new-track
threshold, match threshold, score fusion, and its own lost-track buffer. The configured
zones are examples, not camera-calibrated casino locations. Draw zones to match the
actual view and make sure frame dimensions are large enough for every vertex.

#### Setup on Windows

Python 3.11 is recommended. Use a Python version supported by the installed PyTorch and
Ultralytics packages. Run these commands from the project directory in PowerShell:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Dependencies in `requirements.txt` are Ultralytics, OpenCV, NumPy, and PyYAML; PyTorch
is installed as an Ultralytics dependency. The first model load can download YOLO
weights and therefore may require internet access. No video or model-weight files are
bundled with the project.

If PowerShell prevents environment activation, either use Command Prompt's
`venv\Scripts\activate.bat` or call the environment interpreter directly:

```powershell
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe main.py --camera 0 --max-seconds 60
```

#### Running the project

#### Webcam

With no source option, the program uses camera `0`:

```powershell
python main.py
```

It runs until you press `Q` in the preview window. To limit the capture, use:

```powershell
python main.py --camera 0 --max-seconds 60
```

Use another camera index if needed. The preview opens by default; press `Q` to stop.
`--max-seconds` bounds the capture even when inference is slower than the camera.

#### Video file

```powershell
python main.py --input "C:\path\to\authorized_video.mp4"
```

No sample input video is included, so provide a path when using `--input`. Process no
more than 60 seconds from a longer video with:

```powershell
python main.py --input "C:\path\to\authorized_video.mp4" --max-seconds 60
```

To run without an on-screen preview, set `runtime.display: false` in `config.yaml`.
`--camera` and `--input` are mutually exclusive. The optional `--config` argument can
select another YAML file.

#### Outputs and event format

Each successful run writes or replaces:

- `output/annotated_video.mp4` — annotated video at the capture's output frame rate.
- `output/events.json` — JSON array of state-change and zone-transition records.

Example event:

```json
{
  "timestamp": "00:00:12.50",
  "track_id": 3,
  "zone": "Zone A - Gaming Table",
  "action": "ZONE_EXIT",
  "dwell_time_sec": 4.25
}
```

`timestamp` is formatted as `HH:MM:SS.ss`; `track_id` is an integer; `zone` and `action`
are strings; `dwell_time_sec` is numeric. Actions may include `ZONE_ENTER`, `ZONE_EXIT`,
`ZONE_EXIT_VIDEO_END`, `Walking`, `Standing`, `Hand Raised / Reaching`, and `Loitering`.
Behavior events are logged when the label changes, rather than on every frame.

#### Tests and verification

Run the automated suite from the project directory:

```powershell
python -m pytest -q
```

The tests cover cumulative dwell across visits, track-loss handling, loitering reset,
elapsed-time behavior, motion and pose labels, timestamps, low-light gamma, and synthetic
video/camera pipeline output. The most recent recorded run for this project passed
**14 tests**. A separate live webcam test produced a 30.03-second 640×480 clip at 30 FPS;
it measured 4.26 average processing FPS on that machine. These results are specific to
that run, machine, camera, model settings, and preview state—not a benchmark guarantee.

The live run briefly detected up to three people, but it generated no zone transitions
because the sample polygons did not cover the observed people. The synthetic pipeline
test verifies zone transitions; calibrate the actual polygons and record a new demo to
show them in real footage.

#### How to calibrate zones and prepare a demo

1. Run a short capture to check the frame resolution and camera placement.
2. In `config.yaml`, replace each example polygon's pixel vertices with the intended
   zone boundary in that camera view. Use three or more points in boundary order.
3. Run a brief test and check that displayed centers/boxes enter the intended polygons.
   The algorithm tests the bounding-box center, not the whole person silhouette.
4. Tune `walking_px_per_sec`, `stationary_threshold_px`, and `loitering_seconds` for the
   camera's resolution and perspective.
5. Run an authorized 30–60-second capture. Confirm the MP4 plays, the overlay is legible,
   IDs persist as expected, both zones show entry/exit, and the JSON has expected events.
6. Record the machine, device, model, input size/FPS, pose setting, preview setting, and
   measured FPS when presenting results.

#### Suggested presentation walkthrough

1. Explain the problem: turn a video stream into tracked-person movement, zone, and
   simple behavior events.
2. Show the architecture flow above and point out that `main.py` orchestrates separate
   detection, behavior, analytics, logging, and visualization modules.
3. Run the webcam or a prepared video and identify boxes, track IDs, action labels,
   trails, zone boundaries, and dwell text in the preview.
4. Open `output/events.json` and explain how a timestamp, track ID, zone, action, and
   dwell value relate to the annotated clip.
5. Discuss trade-offs and limitations honestly: CPU speed, camera-specific zone tuning,
   heuristic behavior labels, and possible missed detections or ID switches.

#### Limitations and responsible use

- Walking/Standing depend on pixel motion and camera perspective. They are not semantic
  action recognition.
- Hand Raised / Reaching is a wrist-versus-shoulder pose heuristic and can be incorrect.
- Loitering means a track center remained within a configured pixel threshold for the
  configured duration; it does not infer intent.
- ByteTrack can lose or switch IDs during occlusions or crowded scenes. There is no
  custom person re-identification model.
- No sitting classifier, annotated benchmark dataset, precision/recall report, or
  quantitative ID-switch evaluation is included.
- Low-light gamma can amplify image noise; it does not guarantee better detection.
- Results depend on camera angle, lighting, video resolution, frame rate, model weights,
  compute device, and configured thresholds.
- Use only public or authorized footage, follow applicable privacy rules, avoid
  identifying people, and secure generated video and event files.

#### Performance roadmap

1. Record a repeatable baseline on the target hardware and representative footage.
2. Compare detector image sizes and pose intervals while checking detection/behavior
   quality, not just FPS.
3. Evaluate an appropriate accelerated runtime only when supported by the hardware and
   installed model stack.
4. For multiple camera streams, design bounded queues and per-stream timing/monitoring;
   this project currently processes one source at a time.

---

<p align="center">
  <a href="https://github.com/rishav-84ya"><img src="https://raw.githubusercontent.com/rishav-84ya/rishav-84ya/main/art/rishav.png" width="54" height="54" alt="Rishav Chaurasiya pixel portrait"></a><br>
  <strong>Rishav Chaurasiya</strong><br>
  <a href="https://github.com/rishav-84ya">GitHub profile · @rishav-84ya</a> &nbsp; · &nbsp; <a href="https://github.com/rishav-84ya/multi-person-computer-vision-analytics-Starting-GitHub-profile-setup-session">Repository</a> &nbsp; · &nbsp; <a href="https://github.com/rishav-84ya?tab=repositories">All projects</a>
</p>
