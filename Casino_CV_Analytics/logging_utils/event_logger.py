import json
import os


class EventLogger:
    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self.events = []

    def log(
        self, frame_index, fps, track_id, zone, action, dwell_time_sec,
        timestamp_seconds=None,
    ):
        if timestamp_seconds is None:
            timestamp_seconds = frame_index / max(float(fps), 1.0)
        timestamp_seconds = max(0.0, float(timestamp_seconds))
        hh = int(timestamp_seconds // 3600)
        mm = int((timestamp_seconds % 3600) // 60)
        ss = timestamp_seconds % 60
        self.events.append({
            "timestamp": f"{hh:02d}:{mm:02d}:{ss:05.2f}",
            "track_id": int(track_id),
            "zone": zone,
            "action": action,
            "dwell_time_sec": round(float(dwell_time_sec), 2)
        })

    def close(self):
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(self.events, f, indent=2)
