"""Module 1: video input. Opens a video with OpenCV and yields frames."""
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Tuple

import cv2
import numpy as np


class VideoError(Exception):
    """Raised when a video cannot be opened or read."""


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    total_frames: int

    @property
    def duration_sec(self) -> float:
        return self.total_frames / self.fps if self.fps > 0 else 0.0


class VideoProcessor:
    def __init__(self, path):
        self.path = Path(path)
        if not self.path.exists():
            raise VideoError(f"Video file not found: {self.path}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise VideoError("OpenCV could not open this video. The file may be corrupted.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        self.info = VideoInfo(
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            fps=fps if fps and fps > 0 else 25.0,
            total_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        )
        ok, _ = cap.read()
        cap.release()
        if not ok or self.info.width == 0 or self.info.height == 0:
            raise VideoError("The video has no readable frames.")

    def first_frame(self) -> np.ndarray:
        cap = cv2.VideoCapture(str(self.path))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            raise VideoError("Could not read the first frame.")
        return frame

    def frames(self, frame_skip: int = 5, resize_width: Optional[int] = 640
               ) -> Iterator[Tuple[int, float, np.ndarray]]:
        """Yield (frame_index, timestamp_sec, frame) for every Nth frame.

        grab() decodes without converting, so skipped frames are cheap;
        retrieve() is only called for frames we actually analyse.
        """
        frame_skip = max(1, int(frame_skip))
        cap = cv2.VideoCapture(str(self.path))
        idx = 0
        try:
            while True:
                if not cap.grab():
                    break
                if idx % frame_skip == 0:
                    ok, frame = cap.retrieve()
                    if not ok:
                        break
                    if resize_width and frame.shape[1] > resize_width:
                        scale = resize_width / frame.shape[1]
                        frame = cv2.resize(frame, (resize_width, int(frame.shape[0] * scale)))
                    yield idx, idx / self.info.fps, frame
                idx += 1
        finally:
            cap.release()


class CameraStream:
    """Live source: webcam index (e.g. "0"), RTSP/HTTP URL, or any path OpenCV can open."""

    def __init__(self, source, max_failures: int = 30):
        text = str(source).strip()
        if not text:
            raise VideoError("Enter a camera index (e.g. 0) or a stream URL.")
        self.source = int(text) if text.isdigit() else text
        self.max_failures = max_failures
        # CAP_DSHOW opens USB webcams much faster on Windows
        if isinstance(self.source, int) and os.name == "nt":
            self.cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            self.release()
            raise VideoError(f"Could not open camera/stream: {text}. Check the index or URL, "
                             "and that no other app is using the camera.")
        ok, _ = self.cap.read()
        if not ok:
            self.release()
            raise VideoError("Camera opened but returned no frames.")

    def release(self) -> None:
        if getattr(self, "cap", None) is not None:
            self.cap.release()

    def frames(self, interval_sec: float = 0.5, resize_width: Optional[int] = 640
               ) -> Iterator[Tuple[int, float, np.ndarray]]:
        """Yield (frame_number, seconds_since_start, frame), one frame every interval_sec.

        grab() keeps draining the camera buffer so we always analyse a fresh frame,
        not an old one (which is what makes naive live loops lag behind).
        """
        start, last, idx, failures = time.time(), float("-inf"), 0, 0
        try:
            while True:
                if not self.cap.grab():
                    failures += 1
                    if failures >= self.max_failures:
                        raise VideoError("Stream ended or the camera connection was lost.")
                    time.sleep(0.1)
                    continue
                failures = 0
                idx += 1
                now = time.time()
                if now - last < interval_sec:
                    continue
                ok, frame = self.cap.retrieve()
                if not ok:
                    continue
                last = now
                if resize_width and frame.shape[1] > resize_width:
                    scale = resize_width / frame.shape[1]
                    frame = cv2.resize(frame, (resize_width, int(frame.shape[0] * scale)))
                yield idx, now - start, frame
        finally:
            self.release()
