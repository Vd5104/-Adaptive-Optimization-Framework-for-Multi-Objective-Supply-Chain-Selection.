"""
IoT Simulation Layer
Simulates real-time data from sensors:
- Traffic conditions
- Vehicle load
- Temperature
Updates RL decisions dynamically.
"""

import random
import numpy as np
from datetime import datetime, timedelta


def generate_iot_snapshot():
    """Generate a single real-time IoT reading."""
    traffic_options = ["low", "medium", "high"]
    traffic_weights = [0.4, 0.4, 0.2]
    traffic = random.choices(traffic_options, weights=traffic_weights)[0]

    vehicle_load = round(random.uniform(20, 95), 1)

    temperature = round(random.uniform(15, 35), 1)

    return {
        "timestamp": datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S"),
        "traffic": traffic,
        "vehicle_load": vehicle_load,
        "temperature": temperature,
        "traffic_index": {"low": 1, "medium": 2, "high": 3}[traffic]
    }


def generate_iot_history(n=24):
    """Generate 24 hours of simulated IoT readings (one per hour)."""
    history = []
    base_time = datetime.utcnow() - timedelta(hours=n)
    for i in range(n):
        t = base_time + timedelta(hours=i)
        hour = t.hour
        # Traffic peaks during rush hours
        if 7 <= hour <= 9 or 16 <= hour <= 18:
            traffic = random.choices(["medium", "high"], weights=[0.4, 0.6])[0]
        elif 22 <= hour or hour <= 5:
            traffic = "low"
        else:
            traffic = random.choices(["low", "medium"], weights=[0.3, 0.7])[0]

        # Vehicle load peaks midday
        if 10 <= hour <= 15:
            load = round(random.uniform(60, 95), 1)
        else:
            load = round(random.uniform(20, 65), 1)

        temp = round(18 + 10 * np.sin(np.pi * (hour - 6) / 12) + random.gauss(0, 2), 1)
        temp = max(5, min(45, temp))

        history.append({
            "timestamp": t.strftime("%Y-%m-%d %H:%M:%S"),
            "hour": hour,
            "traffic": traffic,
            "vehicle_load": load,
            "temperature": temp,
            "traffic_index": {"low": 1, "medium": 2, "high": 3}[traffic]
        })
    return history


def get_iot_summary(history):
    """Summarize IoT data for dashboard display."""
    loads = [r["vehicle_load"] for r in history]
    temps = [r["temperature"] for r in history]
    traffic_indices = [r["traffic_index"] for r in history]

    return {
        "avg_load": float(round(np.mean(loads), 1)),
        "max_load": float(round(max(loads), 1)),
        "avg_temp": float(round(np.mean(temps), 1)),
        "avg_traffic_index": float(round(np.mean(traffic_indices), 2)),
        "high_traffic_hours": int(sum(1 for t in history if t["traffic"] == "high")),
        "total_readings": len(history)
    }
