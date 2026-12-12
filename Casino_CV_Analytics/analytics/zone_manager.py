import numpy as np
import cv2


class ZoneManager:
    """Polygon membership, entry/exit events, cumulative dwell time and loitering."""

    def __init__(
        self,
        zone_configs,
        loitering_seconds=15,
        stationary_threshold_px=12,
        max_missing_frames=30,
    ):
        self.zones = []
        for z in zone_configs:
            points = np.asarray(z["points"], dtype=np.int32)
            if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
                raise ValueError(f"Zone {z.get('name', '<unnamed>')} needs at least 3 2D points")
            self.zones.append({
                "name": z["name"],
                "points": points,
            })
        self.loitering_seconds = float(loitering_seconds)
        self.stationary_threshold_px = float(stationary_threshold_px)
        self.max_missing_frames = max(0, int(max_missing_frames))
        self.active = {}       # (track_id, zone_name) -> entry time in seconds
        self.totals = {}       # (track_id, zone_name) -> accumulated seconds
        self.last_seen = {}    # track_id -> (center, frame, time in seconds)
        self.stationary_since = {}

    def _inside(self, point, polygon):
        return cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0

    def update(self, persons, frame_index, fps, logger, timestamp_seconds=None):
        fps = max(1.0, float(fps))
        now_seconds = (
            frame_index / fps
            if timestamp_seconds is None
            else max(0.0, float(timestamp_seconds))
        )
        current_ids = set()
        states = {}
        for person in persons:
            tid = person["track_id"]
            current_ids.add(tid)
            center = person["center"]
            states[tid] = {"zones": [], "dwell": {}, "loitering": False}

            for zone in self.zones:
                key = (tid, zone["name"])
                inside = self._inside(center, zone["points"])
                if inside:
                    states[tid]["zones"].append(zone["name"])
                    if key not in self.active:
                        self.active[key] = now_seconds
                        logger.log(
                            frame_index, fps, tid, zone["name"], "ZONE_ENTER", 0.0,
                            timestamp_seconds=now_seconds,
                        )
                    elapsed = max(0.0, now_seconds - self.active[key])
                    total = self.totals.get(key, 0.0) + elapsed
                    states[tid]["dwell"][zone["name"]] = total
                elif key in self.active:
                    duration = max(0.0, now_seconds - self.active.pop(key))
                    self.totals[key] = self.totals.get(key, 0.0) + duration
                    logger.log(
                        frame_index, fps, tid, zone["name"], "ZONE_EXIT",
                        self.totals[key], timestamp_seconds=now_seconds,
                    )

            # Loitering is tracked per person from a stationary center.
            prev = self.last_seen.get(tid)
            if prev is None:
                self.stationary_since[tid] = now_seconds
            else:
                old_center, old_frame, _old_seconds = prev
                if frame_index - old_frame > self.max_missing_frames + 1:
                    self.stationary_since[tid] = now_seconds
                dx = center[0] - old_center[0]
                dy = center[1] - old_center[1]
                if (dx * dx + dy * dy) ** 0.5 > self.stationary_threshold_px:
                    self.stationary_since[tid] = now_seconds
            self.last_seen[tid] = (center, frame_index, now_seconds)
            stationary_seconds = now_seconds - self.stationary_since.get(tid, now_seconds)
            states[tid]["loitering"] = stationary_seconds >= self.loitering_seconds

        # Preserve brief occlusions, but do not count long-lost tracks as present
        # until the end of the video.
        expired_ids = {
            tid for tid, (_, last_frame, _last_seconds) in self.last_seen.items()
            if tid not in current_ids and frame_index - last_frame > self.max_missing_frames
        }
        for key, start_frame in list(self.active.items()):
            tid, zone_name = key
            if tid in expired_ids:
                last_frame = self.last_seen[tid][1]
                last_seconds = self.last_seen[tid][2]
                duration = max(0.0, last_seconds - start_frame)
                total = self.totals.get(key, 0.0) + duration
                self.totals[key] = total
                logger.log(
                    last_frame, fps, tid, zone_name, "ZONE_EXIT", total,
                    timestamp_seconds=last_seconds,
                )
                del self.active[key]

        for tid in expired_ids:
            self.last_seen.pop(tid, None)
            self.stationary_since.pop(tid, None)

        return states

    def close_all(self, frame_index, fps, logger, timestamp_seconds=None):
        fps = max(1.0, float(fps))
        now_seconds = (
            frame_index / fps
            if timestamp_seconds is None
            else max(0.0, float(timestamp_seconds))
        )
        for (tid, zone_name), start_frame in list(self.active.items()):
            last_seen = self.last_seen.get(tid, (None, frame_index, now_seconds))
            last_frame = last_seen[1]
            last_seconds = last_seen[2]
            end_frame = min(frame_index, last_frame)
            end_seconds = min(now_seconds, last_seconds)
            duration = max(0.0, end_seconds - start_frame)
            key = (tid, zone_name)
            self.totals[key] = self.totals.get(key, 0.0) + duration
            logger.log(
                end_frame, fps, tid, zone_name, "ZONE_EXIT_VIDEO_END",
                self.totals[key], timestamp_seconds=end_seconds,
            )
        self.active.clear()
