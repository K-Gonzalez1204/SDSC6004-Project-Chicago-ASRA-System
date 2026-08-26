import csv
import hashlib
from datetime import datetime, timedelta
from pathlib import Path


FIELDNAMES = [
    "Start_Time",
    "Weather_Condition",
    "Start_Lat",
    "Start_Lng",
    "Temperature(F)",
    "Humidity(%)",
    "Pressure(in)",
    "Visibility(mi)",
    "Wind_Speed(mph)",
    "Crossing",
    "Junction",
    "Railway",
    "Station",
    "Stop",
    "Traffic_Signal",
    "Risk_Label",
]


def write_fixture(path, rows=300):
    """Write deterministic raw-schema rows and return their SHA-256 digest."""
    if rows < 300 or rows % 2:
        raise ValueError("fixture requires at least 300 balanced rows")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    weather = ["Clear", "Rain", "Snow", "Fog", "Unmapped condition"]
    origin = datetime(2024, 1, 1, 0, 0)
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        for index in range(rows):
            timestamp = origin + timedelta(hours=index)
            writer.writerow(
                {
                    "Start_Time": timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                    "Weather_Condition": weather[index % len(weather)],
                    "Start_Lat": f"{41.70 + (index % 150) * 0.001:.6f}",
                    "Start_Lng": f"{-87.90 + (index // 150) * 0.001:.6f}",
                    "Temperature(F)": f"{35.0 + (index % 80) * 0.5:.2f}",
                    "Humidity(%)": f"{35.0 + (index % 60):.2f}",
                    "Pressure(in)": f"{29.0 + (index % 20) * 0.01:.2f}",
                    "Visibility(mi)": f"{3.0 + (index % 10) * 0.5:.2f}",
                    "Wind_Speed(mph)": f"{2.0 + (index % 15):.2f}",
                    "Crossing": index % 2,
                    "Junction": (index // 2) % 2,
                    "Railway": (index // 3) % 2,
                    "Station": (index // 4) % 2,
                    "Stop": (index // 5) % 2,
                    "Traffic_Signal": (index // 6) % 2,
                    "Risk_Label": index % 2,
                }
            )
    digest = hashlib.sha256()
    with target.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()
