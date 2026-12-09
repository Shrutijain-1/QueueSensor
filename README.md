# 🚦 QueueSense – Smart Queue and Waiting-Time Estimator

QueueSense analyses uploaded videos of queues (hospitals, banks, canteens, service counters),
detects people with a pretrained **YOLOv8n** model, counts only those standing inside a configurable
queue zone, and estimates the waiting time.

## Features
- MP4/AVI upload with validation and corrupted-file handling
- YOLOv8n person detection with bounding boxes and confidence scores
- Configurable queue region (ROI) – people outside the zone are ignored
- Waiting time = people in queue ÷ service rate, with Low / Medium / High status
- **Live camera / RTSP stream monitoring** (webcam index or stream URL)
- **Alerts** when the wait stays above a threshold (dashboard banner + optional Telegram message)
- Live processed-video view, metric cards, history charts, CSV report download
- CPU-friendly: frame skipping + frame resizing

## Architecture
```
Upload -> VideoProcessor (OpenCV frames, skip + resize)
       -> PersonDetector (YOLOv8n, person class only)
       -> QueueAnalyzer  (ROI test on bottom-centre of each box)
       -> waiting_time   (count / service rate -> status)
       -> analytics      (DataFrame, charts, CSV)
       -> app.py         (Streamlit dashboard)
```

| File | Responsibility |
|---|---|
| `modules/video_processor.py` | Open/validate video, yield every Nth resized frame |
| `modules/person_detector.py` | Load YOLO, return person boxes + confidence |
| `modules/queue_analyzer.py` | ROI logic, in-queue flag, drawing |
| `modules/waiting_time.py` | Wait formula and status thresholds |
| `modules/analytics.py` | Stats, matplotlib charts, CSV export |
| `utils/config.py`, `utils/helpers.py` | Settings, validation, file helpers |

## Installation
```bash
python -m venv venv
venv\Scripts\activate        # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```
The first run downloads `yolov8n.pt` (~6 MB) into `models/` automatically.

## Live camera and alerts
Choose **Live camera / stream** in the sidebar, enter `0` (default webcam) or a stream URL such as
`rtsp://user:pass@192.168.1.20:554/stream`, and click **Start live monitoring**. Click **Stop** to end.
The camera must be reachable from the computer running Streamlit. A video file path also works for testing.

Alerts fire when the estimated wait stays at or above a threshold for a set time (default 20 s), then pause
for a cooldown (default 120 s) so you are not spammed. For phone notifications, create a bot with
Telegram's @BotFather and paste the bot token and your chat ID into the Alerts section.
Alerts are also listed in an alert log under the charts.

## How it works
1. **Detection** – YOLOv8n returns boxes for the COCO "person" class above the confidence threshold.
2. **Queue counting** – the bottom-centre point of each box (the person's feet) is tested against the ROI rectangle.
3. **Waiting time** – `queue_count / service_rate`. Example: 12 people at 3 people/min = 4 min.
4. **Status** – Low ≤ 5 min, Medium ≤ 15 min, High above (configurable in the sidebar).

## Limitations
Counts are per-frame (no tracking), so occlusion can cause under-counting. Best with a fixed camera. The service rate is entered by the user, not measured.

## Screenshots
Add your screenshots to `docs/screenshots/` (dashboard, live analysis, charts).

## Suggested GitHub description
> AI-powered queue analytics: YOLOv8 + OpenCV person detection, ROI-based queue counting and waiting-time estimation with a Streamlit dashboard and CSV reports.