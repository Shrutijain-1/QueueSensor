"""Shared processing loop used by both uploaded-video mode and live-camera mode."""
from modules.waiting_time import estimate_waiting_time, queue_status


def analyze_frames(frames, detector, analyzer, conf, service_rate, low_max, medium_max,
                   alert_manager=None):
    """For each (idx, t, frame) yield (record, annotated_frame, people_in_frame, alert_or_None)."""
    for idx, t, frame in frames:
        people = analyzer.analyze(frame, detector.detect(frame, conf))
        queue = analyzer.queue_count(people)
        wait = estimate_waiting_time(queue, service_rate)
        record = {"frame": idx, "time_sec": round(t, 2), "total_people": len(people),
                  "queue_count": queue, "waiting_min": round(wait, 2),
                  "status": queue_status(wait, low_max, medium_max)}
        alert = alert_manager.update(t, queue, wait) if alert_manager else None
        yield record, analyzer.draw(frame, people), len(people), alert
