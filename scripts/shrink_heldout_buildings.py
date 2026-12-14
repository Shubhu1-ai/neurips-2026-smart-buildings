"""Resize the held-out buildings to the footprint range of the shipped six.

The generator's default footprint ranges are larger than the six shipped
buildings, and a larger footprint means a much larger solver grid: 1.1M cells
against 0.2M, which is 5x the memory and does not fit several workers on a
16 GB machine. The hidden test buildings come from the same generator and
parameter ranges as the shipped six, so mirroring the shipped size is both
cheaper and closer to the test set.
"""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
BUILDINGS = ROOT / "starter-kit" / "smart_buildings" / "buildings"

# Footprint and room-size ranges of the six shipped buildings.
SHIPPED = {
    "width": (340, 380),
    "height": (180, 230),
    "min_room_size": (33, 40),
}
NEW = {
    "building_0500": dict(width=360, height=190, min_room_size=33, max_room_size=45),
    "building_0501": dict(width=350, height=215, min_room_size=36, max_room_size=50),
    "building_0502": dict(width=375, height=185, min_room_size=39, max_room_size=53),
}

for name, values in NEW.items():
    path = BUILDINGS / f"{name}.yaml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    for key, value in values.items():
        old = cfg["floor_plan"][key]
        cfg["floor_plan"][key] = value
        print(f"{name}: {key} {old} -> {value}")
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
print("done")
