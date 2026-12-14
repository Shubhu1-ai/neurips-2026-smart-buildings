"""Rank the shipped weather strips by how hard they are, from the CSVs alone.

Each preset in ``weather/*.yaml`` names a CSV and a start timestamp, and the
episode is 30 days from that start. This prints the mean, minimum and maximum
outdoor dry-bulb temperature over each preset's window, so the stress set can
pick the true cold extreme and the true hot extreme instead of guessing from
the name.

Usage: python scripts/weather_rank.py
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd
import yaml

WEATHER = Path("starter-kit/smart_buildings/weather")
DAYS = 30


def main() -> None:
    rows = []
    for yml in sorted(WEATHER.glob("*.yaml")):
        cfg = yaml.safe_load(yml.read_text())
        csv_path = WEATHER / cfg["weather_csv"]
        start = pd.to_datetime(cfg["start_timestamp"])
        df = pd.read_csv(csv_path)
        tcol = "TempC" if "TempC" in df.columns else next(
            c for c in df.columns if "temp" in c.lower()
        )
        ts = pd.to_datetime(df["Time"], format="%Y%m%d-%H%M")
        window = df[(ts >= start) & (ts < start + timedelta(days=DAYS))]
        temps = window[tcol].astype(float)
        rows.append(
            {
                "preset": cfg["name"],
                "start": str(start),
                "mean": round(float(temps.mean()), 2),
                "min": round(float(temps.min()), 2),
                "max": round(float(temps.max()), 2),
                "hours": len(temps),
            }
        )
    out = pd.DataFrame(rows).sort_values("mean")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
