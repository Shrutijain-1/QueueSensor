"""Central configuration: paths, defaults and thresholds."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "yolov8n.pt"        # lightweight pretrained model
UPLOAD_DIR = BASE_DIR / "data" / "sample_videos"
REPORT_DIR = BASE_DIR / "outputs" / "reports"

ALLOWED_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv", ".webm")
MAX_FILE_MB = 200

PERSON_CLASS_ID = 0            # COCO class 0 = person
DEFAULT_CONFIDENCE = 0.35
DEFAULT_SERVICE_RATE = 2.0     # people served per minute
DEFAULT_FRAME_SKIP = 5         # analyse every Nth frame (CPU friendly)
INFERENCE_WIDTH = 640          # frames are resized to this width before YOLO

# Queue status thresholds on estimated waiting time (minutes)
LOW_MAX_MINUTES = 5.0
MEDIUM_MAX_MINUTES = 15.0

# Default queue ROI as fractions of frame: x1, y1, x2, y2
DEFAULT_ROI = (0.10, 0.10, 0.90, 0.95)

STATUS_COLORS = {"Low": "#2e9e5b", "Medium": "#e0a100", "High": "#d64545"}

# ---- Live camera ----
LIVE_DEFAULT_INTERVAL_SEC = 0.5   # analyse one frame every N seconds
MAX_LIVE_RECORDS = 5000           # keep only the newest rows in memory

# ---- Alerts ----
ALERT_SUSTAIN_SEC = 20            # wait must stay above threshold this long
ALERT_COOLDOWN_SEC = 120          # minimum gap between two alerts
