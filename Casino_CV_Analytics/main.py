import argparse
import math
import os
import platform
import time
import cv2
import numpy as np
import yaml
from detection.detector import PersonTracker
from analytics.zone_manager import ZoneManager
from behavior.action_classifier import BehaviorAnalyzer
from logging_utils.event_logger import EventLogger
from visualization.overlay import draw_overlay, reset_overlay_state


def load_config(path):
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must contain a YAML mapping: {path}")
    return config


def enhance_low_light(frame, gamma):
    """Apply optional gamma brightening for inference while leaving exported video unchanged."""
    gamma = float(gamma)
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("preprocessing.low_light_gamma must be greater than zero")
    if gamma == 1.0:
        return frame
    lut = np.asarray(
        [min(255, max(0, round((i / 255.0) ** gamma * 255))) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(frame, lut)


def process_video(input_path, config_path, max_seconds=None, camera_index=None):
    cfg = load_config(config_path)
    reset_overlay_state()
    os.makedirs(cfg["paths"]["output_dir"], exist_ok=True)

    if camera_index is None and not os.path.isfile(input_path):
        raise FileNotFoundError(
            f"Input video not found: {input_path}\n"
            "Put a video at dataset/crowd.mp4 or pass --input YOUR_VIDEO.mp4"
        )
    if max_seconds is not None and (
        not math.isfinite(max_seconds) or max_seconds <= 0
    ):
        raise ValueError("max_seconds must be a finite number greater than zero")

    capture_source = camera_index if camera_index is not None else input_path
    cap = cv2.VideoCapture(capture_source)
    writer = None
    logger = None
    zones = None
    frame_index = 0
    fps_smooth = 0.0
    try:
        if not cap.isOpened():
            if camera_index is not None:
                raise RuntimeError(
                    f"Could not open camera {camera_index}. Check that it is connected "
                    "and not in use by another application."
                )
            raise RuntimeError(f"Could not open video: {input_path}")

        ok, pending_frame = cap.read()
        if not ok or pending_frame is None:
            raise RuntimeError("Could not read the first frame from the input source.")
        height, width = pending_frame.shape[:2]
        source_fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(source_fps) or source_fps <= 0:
            source_fps = float(cfg.get("runtime", {}).get("camera_fps", 25.0))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Input source has invalid dimensions: {width}x{height}")

        output_path = os.path.join(cfg["paths"]["output_dir"], "annotated_video.mp4")
        events_path = os.path.join(cfg["paths"]["output_dir"], "events.json")
        writer = cv2.VideoWriter(
            output_path, cv2.VideoWriter_fourcc(*"mp4v"),
            source_fps, (width, height)
        )
        if not writer.isOpened():
            raise RuntimeError("Could not create output video. Check output folder/codec.")

        tracker = PersonTracker(cfg["models"]["detection"], cfg["tracking"])
        max_missing_frames = int(cfg["tracking"].get("track_buffer", 30))
        zones = ZoneManager(
            cfg["zones"],
            cfg["analytics"]["loitering_seconds"],
            cfg["analytics"].get("stationary_threshold_px", 12),
            max_missing_frames,
        )
        behavior_cfg = dict(cfg["behavior"])
        behavior_cfg.setdefault("max_track_gap_frames", max_missing_frames)
        behavior = BehaviorAnalyzer(cfg["models"]["pose"], behavior_cfg)
        logger = EventLogger(events_path)
        last_actions = {}
        last_action_frames = {}
        last_timestamp_seconds = 0.0
        gamma = cfg.get("preprocessing", {}).get("low_light_gamma", 1.0)
        max_frames = (
            math.ceil(max_seconds * source_fps)
            if max_seconds is not None and camera_index is None
            else None
        )
        last_wall_time = time.perf_counter()
        capture_started_at = last_wall_time
        source_label = f"camera {camera_index}" if camera_index is not None else input_path
        print(
            f"[INFO] Input: {source_label} | {width}x{height} @ {source_fps:.2f} FPS | "
            f"detector={cfg['models']['detection']} "
            f"({cfg['tracking'].get('device', 'cpu')}) | "
            f"pose={cfg['models']['pose']} "
            f"(enabled={behavior_cfg.get('enable_pose', True)}, "
            f"device={behavior_cfg.get('device', 'cpu')}) | "
            f"preview={cfg['runtime']['display']}"
        )
        print("[INFO] Processing started. Press Q in the video window to stop.")

        while True:
            if max_frames is not None and frame_index >= max_frames:
                break
            if camera_index is not None and max_seconds is not None:
                if time.perf_counter() - capture_started_at >= max_seconds:
                    break
            if pending_frame is not None:
                frame = pending_frame
                pending_frame = None
                frame_timestamp_seconds = (
                    0.0 if camera_index is not None else 1.0 / source_fps
                )
            else:
                ok, frame = cap.read()
                if not ok:
                    break
                frame_timestamp_seconds = (
                    time.perf_counter() - capture_started_at
                    if camera_index is not None
                    else (frame_index + 1) / source_fps
                )
            if frame is None:
                break
            frame_index += 1
            last_timestamp_seconds = frame_timestamp_seconds

            inference_frame = enhance_low_light(frame, gamma)
            persons = tracker.update(inference_frame)
            actions = behavior.update(
                inference_frame, persons, frame_index, source_fps,
                frame_timestamp_seconds,
            )
            zone_states = zones.update(
                persons, frame_index, source_fps, logger, frame_timestamp_seconds
            )

            # Promote the analytics loitering flag into the visible behavior label.
            for person in persons:
                tid = person["track_id"]
                if zone_states.get(tid, {}).get("loitering", False):
                    person["action"] = "Loitering"
                    actions[tid] = "Loitering"

            # Log behavior-state changes once per transition, with per-zone dwell.
            for person in persons:
                tid = person["track_id"]
                action = person.get("action", "Unknown")
                previous_action = last_actions.get(tid)
                if action != previous_action:
                    state = zone_states.get(tid, {})
                    zone_names = state.get("zones", [])
                    if zone_names:
                        for zone_name in zone_names:
                            logger.log(
                                frame_index, source_fps, tid, zone_name, action,
                                state.get("dwell", {}).get(zone_name, 0.0),
                                timestamp_seconds=frame_timestamp_seconds,
                            )
                    else:
                        logger.log(
                            frame_index, source_fps, tid, "Outside zones", action, 0.0,
                            timestamp_seconds=frame_timestamp_seconds,
                        )
                    last_actions[tid] = action
                last_action_frames[tid] = frame_index

            stale_actions = [
                tid for tid, last_frame in last_action_frames.items()
                if frame_index - last_frame > max_missing_frames
            ]
            for tid in stale_actions:
                last_action_frames.pop(tid, None)
                last_actions.pop(tid, None)

            now = time.perf_counter()
            elapsed = now - last_wall_time
            last_wall_time = now
            instant_fps = 1.0 / elapsed if elapsed > 0 else 0.0
            fps_smooth = instant_fps if fps_smooth == 0 else 0.85 * fps_smooth + 0.15 * instant_fps

            annotated = draw_overlay(
                frame, persons, actions, zone_states,
                cfg["zones"], fps_smooth, frame_index
            )
            output_frame_count = (
                max(1, round(elapsed * source_fps))
                if camera_index is not None
                else 1
            )
            for _ in range(output_frame_count):
                writer.write(annotated)

            if cfg["runtime"]["display"]:
                cv2.imshow("Computer Vision Behavior Analytics", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[INFO] Stopped by user.")
                    break

            if frame_index % 50 == 0:
                print(f"[INFO] Frames: {frame_index} | FPS: {fps_smooth:.2f} | People: {len(persons)}")

        processing_elapsed = time.perf_counter() - capture_started_at

    finally:
        try:
            if zones is not None and logger is not None:
                zones.close_all(
                    frame_index, source_fps, logger, last_timestamp_seconds
                )
            if logger is not None:
                logger.close()
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if cfg["runtime"]["display"]:
                cv2.destroyAllWindows()

    print("\n[COMPLETE]")
    print(f"Annotated video: {output_path}")
    print(f"Event log:       {events_path}")
    print(f"Frames processed: {frame_index}")
    average_fps = frame_index / processing_elapsed if processing_elapsed > 0 else 0.0
    print(f"Average processing FPS: {average_fps:.2f}")
    print(f"Last smoothed FPS:      {fps_smooth:.2f}")
    print(
        f"Python: {platform.python_version()} | Platform: {platform.platform()} | "
        f"Processor: {platform.processor() or 'unknown'}"
    )
    print("Note: FPS is measured on this run; do not report it as a benchmark for other hardware.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-person CCTV behavior analytics")
    source_group = parser.add_mutually_exclusive_group()
    source_group.add_argument(
        "--input", help="Input video path (default source is camera 0)"
    )
    source_group.add_argument(
        "--camera", type=int, metavar="INDEX",
        help="Use a live camera (usually 0 for the default webcam)",
    )
    parser.add_argument("--config", default="config.yaml", help="Configuration YAML")
    parser.add_argument(
        "--max-seconds", type=float, default=None,
        help="Stop after this many seconds (use 60 to create a demo clip from longer footage)",
    )
    args = parser.parse_args()
    if args.max_seconds is not None and (
        not math.isfinite(args.max_seconds) or args.max_seconds <= 0
    ):
        parser.error("--max-seconds must be a finite number greater than zero")
    if args.input is None and args.camera is None:
        args.camera = 0
    process_video(
        args.input or "dataset/crowd.mp4",
        args.config,
        args.max_seconds,
        args.camera,
    )
