class PlayerDetector:
    def __init__(self, model, device, confidence, image_size):
        from ultralytics import YOLO

        self.model = YOLO(model)
        self.options = dict(persist=True, classes=[0], tracker='bytetrack.yaml',
                            conf=confidence, imgsz=image_size, device=device,
                            half=device != 'cpu', verbose=False)

    def reset(self):
        predictor = getattr(self.model, 'predictor', None)
        for tracker in getattr(predictor, 'trackers', []):
            tracker.reset()

    def process(self, frame):
        result = self.model.track(frame, **self.options)[0]
        boxes = result.boxes
        if boxes is None:
            return []
        coordinates = boxes.xyxy.cpu().tolist()
        confidences = boxes.conf.cpu().tolist()
        identities = boxes.id.cpu().tolist() if boxes.id is not None else [None] * len(boxes)
        return [dict(track_id=int(i) if i is not None else None,
                     bbox_xyxy=b, confidence=float(c), category='person')
                for b, c, i in zip(coordinates, confidences, identities)]
