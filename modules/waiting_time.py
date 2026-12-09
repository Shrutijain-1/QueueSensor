"""Module 4: waiting-time estimation.

    Waiting Time (min) = People in Queue / Service Rate (people per minute)
"""
from utils.config import LOW_MAX_MINUTES, MEDIUM_MAX_MINUTES


def estimate_waiting_time(queue_count: int, service_rate: float) -> float:
    if service_rate <= 0:
        raise ValueError("Service rate must be greater than zero.")
    return queue_count / service_rate


def queue_status(waiting_minutes: float,
                 low_max: float = LOW_MAX_MINUTES,
                 medium_max: float = MEDIUM_MAX_MINUTES) -> str:
    if waiting_minutes <= low_max:
        return "Low"
    if waiting_minutes <= medium_max:
        return "Medium"
    return "High"
