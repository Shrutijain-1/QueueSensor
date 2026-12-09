"""Module 3: queue analysis. Counts only people whose position lies inside the queue ROI."""
from typing import Dict, List, Tuple

import cv2
import numpy as np

IN_COLOR = (80, 200, 80)      # green  (BGR) - person inside queue
OUT_COLOR = (150, 150, 150)   # grey          - person outside queue
ROI_COLOR = (255, 160, 0)     # blue-ish      - ROI outline


class QueueAnalyzer:
    def __init__(self, roi_fraction: Tuple[float, float, float, float]):
        x1, y1, x2, y2 = roi_fraction
        if not (0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1):
            raise ValueError("ROI must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1.")
        self.roi_fraction = roi_fraction

    def roi_pixels(self, frame: np.ndarray) -> Tuple[int, int, int, int]:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = self.roi_fraction
        return int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)

    @staticmethod
    def reference_point(bbox) -> Tuple[int, int]:
        """Bottom-centre of the box (where the person stands) is more reliable than the centre."""
        x1, y1, x2, y2 = bbox
        return (x1 + x2) // 2, y2

    def analyze(self, frame: np.ndarray, people: List[Dict]) -> List[Dict]:
        rx1, ry1, rx2, ry2 = self.roi_pixels(frame)
        for p in people:
            px, py = self.reference_point(p["bbox"])
            p["in_queue"] = rx1 <= px <= rx2 and ry1 <= py <= ry2
        return people

    def draw(self, frame: np.ndarray, people: List[Dict]) -> np.ndarray:
        out = frame.copy()
        rx1, ry1, rx2, ry2 = self.roi_pixels(out)
        cv2.rectangle(out, (rx1, ry1), (rx2, ry2), ROI_COLOR, 2)
        cv2.putText(out, "QUEUE ZONE", (rx1 + 6, ry1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ROI_COLOR, 2)
        for p in people:
            color = IN_COLOR if p.get("in_queue") else OUT_COLOR
            x1, y1, x2, y2 = p["bbox"]
            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            label = f"{p['conf']:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(out, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
            cv2.putText(out, label, (x1 + 2, max(th, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        return out

    @staticmethod
    def queue_count(people: List[Dict]) -> int:
        return sum(1 for p in people if p.get("in_queue"))
