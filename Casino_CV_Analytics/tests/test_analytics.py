import json
from types import SimpleNamespace

import numpy as np
import pytest
import cv2
import yaml

from analytics.zone_manager import ZoneManager
from behavior.action_classifier import BehaviorAnalyzer
from logging_utils.event_logger import EventLogger
from main import enhance_low_light, process_video


class RecordingLogger:
    def __init__(self):
        self.events = []

    def log(
        self, frame_index, fps, track_id, zone, action, dwell_time_sec,
        timestamp_seconds=None,
    ):
        self.events.append((frame_index, track_id, zone, action, dwell_time_sec))


ZONE = [{"name": "Zone A", "points": [[0, 0], [100, 0], [100, 100], [0, 100]]}]


def person(track_id=1, center=(50, 50)):
    return {"track_id": track_id, "center": center}


def test_zone_dwell_is_cumulative_across_visits():
    manager = ZoneManager(ZONE, loitering_seconds=100)
    logger = RecordingLogger()

    manager.update([person()], 1, 10, logger)
    manager.update([person()], 11, 10, logger)
    manager.update([person(center=(150, 150))], 16, 10, logger)
    manager.update([person()], 20, 10, logger)
    manager.update([person(center=(150, 150))], 30, 10, logger)

    exits = [event for event in logger.events if event[3] == "ZONE_EXIT"]
    assert [event[4] for event in exits] == [1.5, 2.5]


def test_long_missing_track_closes_zone_at_last_observation():
    manager = ZoneManager(ZONE, loitering_seconds=100, max_missing_frames=1)
    logger = RecordingLogger()

    manager.update([person()], 1, 10, logger)
    manager.update([person()], 10, 10, logger)
    manager.update([], 11, 10, logger)
    manager.update([], 12, 10, logger)

    exit_event = [event for event in logger.events if event[3] == "ZONE_EXIT"][-1]
    assert exit_event == (10, 1, "Zone A", "ZONE_EXIT", 0.9)
    assert not manager.active


def test_returning_track_after_long_gap_starts_new_zone_visit():
    manager = ZoneManager(ZONE, loitering_seconds=100, max_missing_frames=2)
    logger = RecordingLogger()

    manager.update([person()], 1, 10, logger)
    manager.update([person()], 10, 10, logger)
    manager.update([], 11, 10, logger)
    manager.update([], 12, 10, logger)
    manager.update([], 13, 10, logger)
    manager.update([person()], 20, 10, logger)
    manager.update([person(center=(150, 150))], 22, 10, logger)

    exits = [event for event in logger.events if event[3] == "ZONE_EXIT"]
    assert exits == [
        (10, 1, "Zone A", "ZONE_EXIT", 0.9),
        (22, 1, "Zone A", "ZONE_EXIT", 1.1),
    ]


def test_loitering_resets_after_track_gap():
    manager = ZoneManager(ZONE, loitering_seconds=1, max_missing_frames=2)
    logger = RecordingLogger()

    assert not manager.update([person()], 1, 10, logger)[1]["loitering"]
    for frame_index in range(2, 12):
        state = manager.update([person()], frame_index, 10, logger)[1]
    assert state["loitering"]
    manager.update([], 12, 10, logger)
    assert not manager.update([person()], 30, 10, logger)[1]["loitering"]


def test_zone_dwell_and_loitering_use_elapsed_capture_time():
    manager = ZoneManager(ZONE, loitering_seconds=2)
    logger = RecordingLogger()

    state = manager.update([person()], 1, 30, logger, timestamp_seconds=10.0)
    assert not state[1]["loitering"]
    state = manager.update([person()], 2, 30, logger, timestamp_seconds=12.5)
    assert state[1]["loitering"]
    assert state[1]["dwell"]["Zone A"] == 2.5
    manager.update([person(center=(150, 150))], 3, 30, logger, timestamp_seconds=14.0)

    exit_event = [event for event in logger.events if event[3] == "ZONE_EXIT"][-1]
    assert exit_event[4] == 4.0


def test_zone_requires_valid_polygon():
    with pytest.raises(ValueError, match="at least 3"):
        ZoneManager([{"name": "bad", "points": [[0, 0], [1, 1]]}])


def test_motion_behavior_updates_between_walking_and_standing():
    analyzer = BehaviorAnalyzer(
        "unused.pt",
        {"enable_pose": False, "assumed_video_fps": 25, "walking_px_per_sec": 18},
    )
    tracked_person = person(center=(0, 0))
    assert analyzer.update(None, [tracked_person], 1)[1] == "Standing"

    tracked_person = person(center=(10, 0))
    assert analyzer.update(None, [tracked_person], 2)[1] == "Walking"
    tracked_person = person(center=(10, 0))
    assert analyzer.update(None, [tracked_person], 3)[1] == "Standing"


def test_motion_speed_uses_input_video_frame_rate():
    analyzer = BehaviorAnalyzer(
        "unused.pt",
        {"enable_pose": False, "assumed_video_fps": 25, "walking_px_per_sec": 150},
    )
    analyzer.update(None, [person(center=(0, 0))], 1, fps=10)
    tracked_person = person(center=(10, 0))

    assert analyzer.update(None, [tracked_person], 2, fps=10)[1] == "Standing"
    assert tracked_person["speed_px_sec"] == 100


def test_pose_action_does_not_stick_after_pose_changes(monkeypatch):
    class Tensor:
        def __init__(self, value):
            self.value = np.asarray(value)

        def cpu(self):
            return self

        def numpy(self):
            return self.value

    pose_frames = []
    for wrist_y in (2, 20):
        keypoints = np.zeros((1, 17, 2), dtype=np.float32)
        keypoints[0, 5] = (5, 15)
        keypoints[0, 9] = (5, wrist_y)
        pose_frames.append(SimpleNamespace(
            boxes=SimpleNamespace(xyxy=Tensor([[0, 0, 20, 20]])),
            keypoints=SimpleNamespace(xy=Tensor(keypoints)),
        ))

    class FakePose:
        def __init__(self, _model_path):
            self.calls = 0

        def predict(self, _frame, **_kwargs):
            result = pose_frames[self.calls]
            self.calls += 1
            return [result]

    monkeypatch.setattr("behavior.action_classifier.YOLO", FakePose)
    analyzer = BehaviorAnalyzer(
        "unused.pt",
        {
            "enable_pose": True,
            "pose_interval": 1,
            "assumed_video_fps": 25,
            "walking_px_per_sec": 18,
        },
    )
    tracked_person = {
        "track_id": 1,
        "center": (10, 10),
        "bbox": (0, 0, 20, 20),
    }

    assert analyzer.update(None, [tracked_person.copy()], 1)[1] == "Hand Raised / Reaching"
    assert analyzer.update(None, [tracked_person.copy()], 2)[1] == "Standing"


def test_event_timestamp_uses_hours_minutes_seconds(tmp_path):
    path = tmp_path / "events.json"
    logger = EventLogger(str(path))
    logger.log(1863, 25, 12, "Zone A", "Walking", 18.4)
    logger.close()

    records = json.loads(path.read_text(encoding="utf-8"))
    assert records[0]["timestamp"] == "00:01:14.52"
    assert records[0]["dwell_time_sec"] == 18.4


def test_event_logger_accepts_capture_elapsed_timestamp(tmp_path):
    path = tmp_path / "events.json"
    logger = EventLogger(str(path))
    logger.log(2, 30, 12, "Zone A", "Walking", 0, timestamp_seconds=12.5)
    logger.close()

    records = json.loads(path.read_text(encoding="utf-8"))
    assert records[0]["timestamp"] == "00:00:12.50"


def test_low_light_gamma_brightens_for_inference_only():
    frame = np.full((2, 2, 3), 64, dtype=np.uint8)
    assert enhance_low_light(frame, 1.0) is frame
    assert np.all(enhance_low_light(frame, 0.5) > frame)
    with pytest.raises(ValueError, match="greater than zero"):
        enhance_low_light(frame, 0)


def test_video_pipeline_writes_video_and_zone_events(tmp_path, monkeypatch):
    input_path = tmp_path / "input.mp4"
    source_writer = cv2.VideoWriter(
        str(input_path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120)
    )
    if not source_writer.isOpened():
        pytest.skip("OpenCV mp4v encoder is unavailable")
    for _ in range(6):
        source_writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    source_writer.release()

    class FakeTracker:
        def __init__(self, _model_path, _tracking_cfg):
            self.frame_index = 0

        def update(self, _frame):
            self.frame_index += 1
            x1 = 20 if self.frame_index <= 3 else 110
            return [{
                "track_id": 1,
                "bbox": (x1, 20, x1 + 20, 80),
                "confidence": 0.9,
                "center": (x1 + 10, 50),
            }]

    monkeypatch.setattr("main.PersonTracker", FakeTracker)
    config = {
        "models": {"detection": "unused.pt", "pose": "unused-pose.pt"},
        "tracking": {
            "tracker_yaml": "bytetrack.yaml",
            "track_buffer": 2,
            "confidence": 0.25,
            "iou": 0.5,
            "image_size": 640,
            "device": "cpu",
        },
        "behavior": {
            "enable_pose": False,
            "assumed_video_fps": 10,
            "walking_px_per_sec": 18,
            "max_track_gap_frames": 2,
        },
        "analytics": {"loitering_seconds": 100, "stationary_threshold_px": 12},
        "preprocessing": {"low_light_gamma": 1.0},
        "runtime": {"display": False},
        "paths": {"output_dir": str(tmp_path / "output")},
        "zones": [
            {"name": "Zone A", "points": [[0, 0], [100, 0], [100, 100], [0, 100]]},
            {"name": "Zone B", "points": [[100, 0], [159, 0], [159, 100], [100, 100]]},
        ],
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    process_video(str(input_path), str(config_path))

    output_path = tmp_path / "output" / "annotated_video.mp4"
    events_path = tmp_path / "output" / "events.json"
    assert output_path.is_file() and output_path.stat().st_size > 0
    assert events_path.is_file()
    events = json.loads(events_path.read_text(encoding="utf-8"))
    assert any(event["action"] == "ZONE_ENTER" and event["zone"] == "Zone A" for event in events)
    assert any(event["action"] == "ZONE_EXIT" and event["zone"] == "Zone A" for event in events)
    assert any(event["action"] == "ZONE_ENTER" and event["zone"] == "Zone B" for event in events)

    output_capture = cv2.VideoCapture(str(output_path))
    try:
        assert output_capture.isOpened()
        assert output_capture.read()[0]
    finally:
        output_capture.release()


def test_camera_mode_opens_selected_index_and_processes_frames(tmp_path, monkeypatch):
    source_frames = [np.zeros((120, 160, 3), dtype=np.uint8) for _ in range(3)]
    opened_sources = []

    class FakeCapture:
        def __init__(self, source):
            opened_sources.append(source)
            self.index = 0

        def isOpened(self):
            return True

        def get(self, prop):
            return 10.0 if prop == cv2.CAP_PROP_FPS else 0.0

        def read(self):
            if self.index >= len(source_frames):
                return False, None
            frame = source_frames[self.index]
            self.index += 1
            return True, frame.copy()

        def release(self):
            pass

    class FakeTracker:
        def __init__(self, _model_path, _tracking_cfg):
            pass

        def update(self, _frame):
            return [{
                "track_id": 1,
                "bbox": (20, 20, 40, 80),
                "confidence": 0.9,
                "center": (30, 50),
            }]

    original_capture = cv2.VideoCapture
    clock = [0.0]

    def fake_clock():
        clock[0] += 0.2
        return clock[0]

    monkeypatch.setattr("main.cv2.VideoCapture", FakeCapture)
    monkeypatch.setattr("main.PersonTracker", FakeTracker)
    monkeypatch.setattr("main.time.perf_counter", fake_clock)
    config = {
        "models": {"detection": "unused.pt", "pose": "unused-pose.pt"},
        "tracking": {"track_buffer": 2, "device": "cpu"},
        "behavior": {"enable_pose": False, "assumed_video_fps": 10},
        "analytics": {"loitering_seconds": 100},
        "runtime": {"display": False},
        "paths": {"output_dir": str(tmp_path / "output")},
        "zones": ZONE,
    }
    config_path = tmp_path / "camera-config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    process_video("unused.mp4", str(config_path), camera_index=0)

    monkeypatch.setattr("main.cv2.VideoCapture", original_capture)
    output_path = tmp_path / "output" / "annotated_video.mp4"
    assert opened_sources == [0]
    assert output_path.is_file() and output_path.stat().st_size > 0
    output_capture = cv2.VideoCapture(str(output_path))
    try:
        assert output_capture.isOpened()
        assert output_capture.read()[0]
        assert output_capture.get(cv2.CAP_PROP_FRAME_COUNT) >= 3
        assert output_capture.get(cv2.CAP_PROP_FPS) == 10
    finally:
        output_capture.release()
