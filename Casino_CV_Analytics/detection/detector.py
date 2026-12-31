

class PersonTracker:
    """YOLO person detector with Ultralytics' persistent ByteTrack integration."""

    def __init__(self, model_path, tracking_cfg):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        self.tracking_cfg = tracking_cfg

    def update(self, frame):
        results = self.model.track(
            source=frame,
            persist=True,
            tracker=self.tracking_cfg["tracker_yaml"],
            classes=[0],  # COCO class 0 is person
            conf=float(self.tracking_cfg["confidence"]),
            iou=float(self.tracking_cfg["iou"]),
            imgsz=int(self.tracking_cfg["image_size"]),
            device=self.tracking_cfg.get("device", "cpu"),
            verbose=False
        )[0]

        people = []
        boxes = results.boxes
        if boxes is None or boxes.id is None:
            return people

        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.int().cpu().tolist()
        confs = boxes.conf.cpu().tolist()

        for box, track_id, confidence in zip(xyxy, ids, confs):
            x1, y1, x2, y2 = [int(v) for v in box]
            people.append({
                "track_id": int(track_id),
                "bbox": (x1, y1, x2, y2),
                "confidence": float(confidence),
                "center": ((x1 + x2) // 2, (y1 + y2) // 2)
            })
        return people
