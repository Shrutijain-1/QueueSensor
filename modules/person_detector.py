"""Module 2: person detection with a pretrained YOLOv8n model."""
import shutil
from typing import Dict, List

import numpy as np

from utils.config import MODEL_PATH, MODEL_DIR, PERSON_CLASS_ID


class ModelLoadError(Exception):
    """Raised when the YOLO model cannot be loaded."""


class PersonDetector:
    def __init__(self, model_path=MODEL_PATH):
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ModelLoadError("ultralytics is not installed. Run: pip install -r requirements.txt") from e
        try:
            MODEL_DIR.mkdir(parents=True, exist_ok=True)
            if model_path.exists():
                self.model = YOLO(str(model_path))
            else:
                # First run: Ultralytics downloads the weights, then we keep a copy in models/
                self.model = YOLO("yolov8n.pt")
                try:
                    from pathlib import Path
                    downloaded = Path("yolov8n.pt")
                    if downloaded.exists() and not model_path.exists():
                        shutil.move(str(downloaded), str(model_path))
                except OSError:
                    pass
        except Exception as e:
            raise ModelLoadError(
                f"Could not load YOLO model: {e}. Check your internet connection for the first-time "
                f"download, or place yolov8n.pt in the models/ folder."
            ) from e

    def detect(self, frame: np.ndarray, conf: float = 0.35) -> List[Dict]:
        """Return a list of {'bbox': (x1,y1,x2,y2), 'conf': float} for every person."""
        results = self.model.predict(frame, conf=conf, classes=[PERSON_CLASS_ID],
                                     verbose=False, device="cpu")
        people = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            people.append({"bbox": (x1, y1, x2, y2), "conf": float(box.conf[0])})
        return people
