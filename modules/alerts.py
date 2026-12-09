"""Alerts: fire when the estimated wait stays above a threshold, with a cooldown."""
import urllib.parse
import urllib.request
from typing import Dict, List, Optional, Tuple


class AlertManager:
    """Fires an alert when waiting time >= threshold continuously for `sustain_sec`,
    then stays quiet for `cooldown_sec`. Time is the stream time passed to update()."""

    def __init__(self, wait_threshold_min: float, sustain_sec: float = 20.0,
                 cooldown_sec: float = 120.0):
        self.wait_threshold_min = wait_threshold_min
        self.sustain_sec = sustain_sec
        self.cooldown_sec = cooldown_sec
        self.history: List[Dict] = []
        self._breach_start: Optional[float] = None
        self._last_alert: Optional[float] = None

    def update(self, t: float, queue_count: int, waiting_min: float) -> Optional[Dict]:
        if waiting_min < self.wait_threshold_min:
            self._breach_start = None          # queue recovered, reset the timer
            return None
        if self._breach_start is None:
            self._breach_start = t
        sustained = t - self._breach_start >= self.sustain_sec
        cooled = self._last_alert is None or t - self._last_alert >= self.cooldown_sec
        if not (sustained and cooled):
            return None
        self._last_alert = t
        alert = {
            "time_sec": round(t, 1),
            "queue_count": queue_count,
            "waiting_min": round(waiting_min, 1),
            "message": (f"High queue: {queue_count} people, estimated wait "
                        f"{waiting_min:.1f} min (threshold {self.wait_threshold_min:g} min)."),
        }
        self.history.append(alert)
        return alert


def send_telegram(token: str, chat_id: str, text: str) -> Tuple[bool, str]:
    """Optional push notification via a Telegram bot (standard library only)."""
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    data = urllib.parse.urlencode({"chat_id": chat_id, "text": f"QueueSense: {text}"}).encode()
    try:
        with urllib.request.urlopen(url, data=data, timeout=5) as resp:
            return resp.status == 200, "sent"
    except Exception:
        # do not echo the exception: it can contain the bot token
        return False, "could not reach Telegram (check token, chat ID and internet)"