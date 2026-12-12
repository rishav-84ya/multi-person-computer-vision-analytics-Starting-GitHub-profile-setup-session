import cv2
from collections import defaultdict, deque

_TRAILS = defaultdict(lambda: deque(maxlen=30))
_LAST_SEEN = {}


def color_for_id(track_id):
    return ((track_id * 37) % 255, (track_id * 17) % 255, (track_id * 29) % 255)


def reset_overlay_state():
    _TRAILS.clear()
    _LAST_SEEN.clear()


def draw_overlay(frame, persons, actions, zone_states, zone_configs, fps, frame_index):
    # Draw configured zones.
    for zone in zone_configs:
        pts = zone["points"]
        for i in range(len(pts)):
            p1 = tuple(map(int, pts[i]))
            p2 = tuple(map(int, pts[(i + 1) % len(pts)]))
            cv2.line(frame, p1, p2, (0, 220, 255), 2)
        anchor = tuple(map(int, pts[0]))
        cv2.putText(frame, zone["name"], (anchor[0], max(20, anchor[1] - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)

    for person in persons:
        tid = person["track_id"]
        x1, y1, x2, y2 = person["bbox"]
        color = color_for_id(tid)
        center = person["center"]
        _TRAILS[tid].append(center)
        _LAST_SEEN[tid] = frame_index

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        state = zone_states.get(tid, {})
        action = person.get("action", "Unknown")
        zone_names = state.get("zones", [])
        dwell = state.get("dwell", {})
        zone_text = zone_names[0] if zone_names else "Outside zones"
        dwell_text = f"{dwell.get(zone_text, 0.0):.1f}s" if zone_names else ""
        label = f"ID {tid} | {action}"
        cv2.rectangle(frame, (x1, max(0, y1 - 25)), (x1 + min(300, max(150, len(label)*9)), y1), color, -1)
        cv2.putText(frame, label, (x1 + 4, max(17, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        cv2.putText(frame, f"{zone_text} {dwell_text}", (x1, min(frame.shape[0]-8, y2 + 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        trail = list(_TRAILS[tid])
        for i in range(1, len(trail)):
            cv2.line(frame, trail[i-1], trail[i], color, 2)

    stale_ids = [
        tid for tid, last_frame in _LAST_SEEN.items()
        if frame_index - last_frame > 30
    ]
    for tid in stale_ids:
        _LAST_SEEN.pop(tid, None)
        _TRAILS.pop(tid, None)

    cv2.putText(frame, f"FPS: {fps:.2f}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    cv2.putText(frame, f"Frame: {frame_index} | People: {len(persons)}", (15, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return frame
