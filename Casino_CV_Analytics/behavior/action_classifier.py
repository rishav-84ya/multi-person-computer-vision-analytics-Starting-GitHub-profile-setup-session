import math


def YOLO(path):
    """Load the optional pose runtime only when a model is requested."""
    from ultralytics import YOLO as load_model
    return load_model(path)


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    x1, y1 = max(ax1, bx1), max(ay1, by1)
    x2, y2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union else 0.0


class BehaviorAnalyzer:
    """
    Lightweight temporal behavior baseline.
    Walking/standing are inferred from track-center motion.
    Optional pose model flags raised wrists. These are heuristic labels, not
    validated semantic action recognition.
    """

    def __init__(self, pose_model_path, cfg):
        self.cfg = cfg
        self.history = {}
        self.pose_model = None
        self.pose_cache = {}
        self.pose_interval = max(1, int(cfg.get("pose_interval", 5)))
        self.max_track_gap_frames = max(1, int(cfg.get("max_track_gap_frames", 30)))
        if cfg.get("enable_pose", True):
            try:
                self.pose_model = YOLO(pose_model_path)
                print("[INFO] Pose model loaded.")
            except Exception as exc:
                print(f"[WARNING] Pose model unavailable; using motion-only actions: {exc}")

    def update(self, frame, persons, frame_index, fps=None, timestamp_seconds=None):
        fps = max(
            1.0,
            float(fps if fps is not None else self.cfg.get("assumed_video_fps", 25)),
        )
        now_seconds = (
            frame_index / fps
            if timestamp_seconds is None
            else max(0.0, float(timestamp_seconds))
        )
        current_ids = {p["track_id"] for p in persons}
        for p in persons:
            tid = p["track_id"]
            cx, cy = p["center"]
            previous = self.history.get(tid)
            speed = 0.0
            if previous:
                px, py, prev_frame, prev_seconds = previous
                frame_gap = frame_index - prev_frame
                if frame_gap <= self.max_track_gap_frames + 1:
                    dt = max(1.0 / fps, now_seconds - prev_seconds)
                    speed = math.hypot(cx - px, cy - py) / dt
            self.history[tid] = (cx, cy, frame_index, now_seconds)

            # Pixel/second threshold; tune for camera resolution and perspective.
            p["speed_px_sec"] = speed

        if self.pose_model is not None and frame_index % self.pose_interval == 0 and persons:
            try:
                pose_result = self.pose_model.predict(
                    frame, imgsz=int(self.cfg.get("pose_image_size", 320)),
                    conf=float(self.cfg.get("pose_confidence", 0.35)),
                    device=self.cfg.get("device", "cpu"), verbose=False
                )[0]
                raised_ids = set()
                if pose_result.boxes is not None and pose_result.keypoints is not None:
                    pose_boxes = pose_result.boxes.xyxy.cpu().numpy()
                    keypoints = pose_result.keypoints.xy.cpu().numpy()
                    for p in persons:
                        best_iou, best_idx = 0.0, None
                        for idx, pb in enumerate(pose_boxes):
                            score = iou_xyxy(p["bbox"], pb)
                            if score > best_iou:
                                best_iou, best_idx = score, idx
                        if best_idx is not None and best_iou >= 0.25:
                            # COCO pose indices: left/right shoulder 5/6, wrist 9/10.
                            kp = keypoints[best_idx]
                            raised = False
                            if len(kp) > 10:
                                for shoulder_i, wrist_i in ((5, 9), (6, 10)):
                                    sx, sy = kp[shoulder_i]
                                    wx, wy = kp[wrist_i]
                                    if sx > 0 and sy > 0 and wx > 0 and wy > 0 and wy < sy - 10:
                                        raised = True
                            if raised:
                                raised_ids.add(p["track_id"])
                for p in persons:
                    self.pose_cache[p["track_id"]] = (
                        frame_index,
                        p["track_id"] in raised_ids,
                    )
            except Exception as exc:
                print(f"[WARNING] Pose inference skipped on frame {frame_index}: {exc}")

        output = {}
        for p in persons:
            tid = p["track_id"]
            pose_state = self.pose_cache.get(tid)
            hand_raised = (
                pose_state is not None
                and pose_state[1]
                and frame_index - pose_state[0] <= self.pose_interval
            )
            if hand_raised:
                action = "Hand Raised / Reaching"
            else:
                action = (
                    "Walking"
                    if p.get("speed_px_sec", 0) >= float(self.cfg.get("walking_px_per_sec", 18))
                    else "Standing"
                )
            p["action"] = action
            output[tid] = action

        stale_ids = {
            tid for tid, (_, _, last_frame, _) in self.history.items()
            if tid not in current_ids and frame_index - last_frame > self.max_track_gap_frames
        }
        for tid in stale_ids:
            self.history.pop(tid, None)
            self.pose_cache.pop(tid, None)
        return output
