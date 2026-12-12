# Assignment Audit and Run Guide

## Audit summary

The project implements the main detection, tracking, zone analytics, behavior-labeling,
visualization, and event-logging pipeline. The implementation and demo were tested, but
the current camera output is not yet a complete submission demo: the configured sample
zones did not cover the observed people, so the real-camera clip contains no zone
transitions.

| Requirement | Status and evidence |
|---|---|
| Person detection and persistent tracking | Implemented with YOLO11n and ByteTrack. The webcam run briefly detected up to three people. ID-switch accuracy has not been measured. |
| Two polygon zones, entry/exit, cumulative dwell | Implemented and exercised by synthetic pipeline tests. The sample polygons in `config.yaml` need calibration; the 30-second webcam run had no zone transitions. |
| At least two behavior labels | Walking, Standing, Hand Raised/Reaching, and Loitering heuristics are implemented. Sitting is not classified. |
| Annotated video and trajectory trails | Implemented, including person boxes/IDs, labels, zone outlines, dwell display, trails, and FPS. |
| Structured event log | `output\events.json` was checked for the expected fields and timestamp format. Webcam timestamps and dwell use elapsed capture time. |
| Modular code, configuration, and documentation | Implemented across the detection, analytics, behavior, logging, and visualization modules. |
| 30–60-second demo and FPS measurement | A 30.03-second, 640×480 webcam video was generated. Average processing was 4.26 FPS on this CPU run; this is not a portable benchmark. |
| Accuracy/occlusion evaluation and repository delivery | No annotated ground-truth footage or quantitative ID-switch evaluation is included. No GitHub repository has been created. |

## Verification performed

- `python -m pytest -q`: **14 passed**
- Python compilation and `python main.py --help`: passed
- Live webcam run: 128 processed frames; output encoded at 30 FPS
- Output video: `output\annotated_video.mp4`, 30.03 seconds; first and last frames decoded
- Event log: 31 records; timestamps span 00:00:00.00–00:00:29.86; schema checked

The webcam capture showed action labels, but no zone transitions. For a submission,
replace the example polygon coordinates in `config.yaml` with coordinates matching the
camera view, then make a new 30–60-second capture that visibly includes entries and exits
in both zones. Use authorized footage and protect the generated video and event log.

## Run on Windows PowerShell

From the project directory:

```powershell
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py --camera 0 --max-seconds 60
```

Press `Q` in the preview window to stop early. To process an authorized video instead:

```powershell
python main.py --input "C:\path\to\video.mp4" --max-seconds 60
```

Run the automated tests with:

```powershell
python -m pytest -q
```

The first run may download YOLO model weights. Results are written to
`output\annotated_video.mp4` and `output\events.json`. Adjust zone polygons and behavior
thresholds in `config.yaml` for the selected camera or video.
