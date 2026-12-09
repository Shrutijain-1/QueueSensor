"""Module 5 (part): statistics, charts and CSV reports."""
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from utils.config import REPORT_DIR, STATUS_COLORS

COLUMNS = ["frame", "time_sec", "total_people", "queue_count", "waiting_min", "status"]


def build_dataframe(records: List[Dict]) -> pd.DataFrame:
    return pd.DataFrame(records, columns=COLUMNS)


def summarize(df: pd.DataFrame) -> Dict:
    if df.empty:
        return {}
    return {
        "frames_analysed": len(df),
        "avg_queue": round(df["queue_count"].mean(), 2),
        "peak_queue": int(df["queue_count"].max()),
        "avg_wait": round(df["waiting_min"].mean(), 2),
        "peak_wait": round(df["waiting_min"].max(), 2),
        "dominant_status": df["status"].mode().iloc[0],
    }


def plot_queue_history(df: pd.DataFrame):
    fig, ax1 = plt.subplots(figsize=(8, 3.4))
    ax1.plot(df["time_sec"], df["queue_count"], color="#1f77b4", linewidth=2, label="People in queue")
    ax1.fill_between(df["time_sec"], df["queue_count"], alpha=0.12, color="#1f77b4")
    ax1.set_xlabel("Video time (s)")
    ax1.set_ylabel("People in queue", color="#1f77b4")
    ax1.yaxis.get_major_locator().set_params(integer=True)
    ax2 = ax1.twinx()
    ax2.plot(df["time_sec"], df["waiting_min"], color="#d6604d", linestyle="--", label="Waiting time")
    ax2.set_ylabel("Waiting time (min)", color="#d6604d")
    ax1.set_title("Queue length and estimated waiting time")
    ax1.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def plot_status_distribution(df: pd.DataFrame):
    counts = df["status"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0)
    fig, ax = plt.subplots(figsize=(4, 3.4))
    ax.bar(counts.index, counts.values, color=[STATUS_COLORS[s] for s in counts.index])
    ax.set_title("Queue status distribution")
    ax.set_ylabel("Frames analysed")
    fig.tight_layout()
    return fig


def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def save_report(df: pd.DataFrame, video_name: str = "video") -> Path:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(video_name).stem
    path = REPORT_DIR / f"queue_report_{stem}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    df.to_csv(path, index=False)
    return path
