"""Small helper functions shared by the app and modules."""
import re
import time
from pathlib import Path

from utils.config import ALLOWED_EXTENSIONS, MAX_FILE_MB, UPLOAD_DIR, REPORT_DIR


def ensure_dirs() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)


def validate_upload(filename: str, size_bytes: int) -> tuple[bool, str]:
    """Cheap checks before touching the file contents."""
    if not filename:
        return False, "No file name found."
    if Path(filename).suffix.lower() not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported format. Please upload one of: {', '.join(ALLOWED_EXTENSIONS)}"
    if size_bytes <= 0:
        return False, "The uploaded file is empty."
    if size_bytes > MAX_FILE_MB * 1024 * 1024:
        return False, f"File is too large (limit {MAX_FILE_MB} MB)."
    return True, "OK"


def save_uploaded_file(uploaded_file) -> Path:
    """Write a Streamlit UploadedFile to disk and return its path."""
    ensure_dirs()
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", uploaded_file.name)
    path = UPLOAD_DIR / f"{int(time.time())}_{safe}"
    path.write_bytes(uploaded_file.getbuffer())
    return path


def format_minutes(minutes: float) -> str:
    if minutes < 1:
        return f"{int(round(minutes * 60))} sec"
    return f"{minutes:.1f} min"
