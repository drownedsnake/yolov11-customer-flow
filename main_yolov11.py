from dataclasses import dataclass
from time import perf_counter
import cv2
import torch


@dataclass
class CountResult:
    video: str
    forward: int
    reverse: int
    processed_frames: int
    video_seconds: float
    processing_seconds: float


def side_of_line(line, x, y):
    x1, y1, x2, y2 = line
    return (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)


class Passenger:
    def __init__(self, line, model, deepsort, confidence=0.25, skip_frames=3, display=False):
        self.line = line
        self.model = model
        self.deepsort = deepsort
        self.confidence = confidence
        self.skip_frames = max(1, skip_frames)
        self.show_window = display
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.previous_side = {}
        self.counted_crossings = set()
        self.forward = 0
        self.reverse = 0

    def reset_counts(self):
        self.previous_side.clear()
        self.counted_crossings.clear()
        self.forward = 0
        self.reverse = 0

    def update_tracker(self, detections, frame):
        if not detections:
            return []
        boxes = torch.tensor([[((x1+x2)/2), ((y1+y2)/2), x2-x1, y2-y1] for x1,y1,x2,y2,_,_ in detections])
        confs = torch.tensor([score for *_, score in detections])
        classes = [class_id for *_, class_id, _ in detections]
        return self.deepsort.update(boxes, confs, classes, frame)

    def count_crossing(self, track_id, x1, y1, x2, y2):
        current = side_of_line(self.line, (x1+x2)/2, (y1+y2)/2)
        previous = self.previous_side.get(track_id)
        self.previous_side[track_id] = current
        if previous is None or previous == 0 or current == 0 or previous * current > 0:
            return
        direction = "forward" if previous < 0 < current else "reverse"
        event = (track_id, direction)
        if event in self.counted_crossings:
            return
        self.counted_crossings.add(event)
        if direction == "forward":
            self.forward += 1
        else:
            self.reverse += 1

    def process_frame(self, frame):
        results = self.model.predict(frame, verbose=False, device=self.device)
        detections = []
        for result in results:
            for x1, y1, x2, y2, score, class_id in result.boxes.data.tolist():
                if self.model.names.get(int(class_id)) == "person" and score >= self.confidence:
                    detections.append((int(x1), int(y1), int(x2), int(y2), int(class_id), score))
        for x1, y1, x2, y2, _, track_id in self.update_tracker(detections, frame.copy()):
            self.count_crossing(int(track_id), int(x1), int(y1), int(x2), int(y2))
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        cv2.line(frame, tuple(self.line[:2]), tuple(self.line[2:]), (255, 0, 0), 2)
        return frame

    def process_video(self, path):
        self.reset_counts()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        processed = 0
        frame_index = 0
        started = perf_counter()
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_index % self.skip_frames == 0:
                    rendered = self.process_frame(frame)
                    processed += 1
                    if self.show_window:
                        cv2.imshow("customer flow", rendered)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                frame_index += 1
        finally:
            cap.release()
            if self.show_window:
                cv2.destroyAllWindows()
        elapsed = perf_counter() - started
        return CountResult(str(path), self.forward, self.reverse, processed, total_frames / fps if fps else 0, elapsed)
