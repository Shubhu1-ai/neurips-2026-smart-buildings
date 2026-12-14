"""Print the envelope of every shipped building definition, side by side.

The facade U-value is not stored directly. The scenario generator documents the
relation in each generated `config.gin`: heat leaves the building across half of
the facade control volume and then the surface film, so

    1 / U = 0.1 / k + 0.299        U in W/m2K, k in W/mK

and the glazing share is folded into `k` as an area-weighted blend, so there is
no separate window-area field to read.

Usage: python scripts/buildings_table.py
"""

from __future__ import annotations

from pathlib import Path

import yaml

BUILDINGS = Path("starter-kit/smart_buildings/buildings")
FILM = 0.299


def facade_u(k: float) -> float:
    return 1.0 / (0.1 / k + FILM)


def main() -> None:
    rows = []
    for yml in sorted(BUILDINGS.glob("*.yaml")):
        cfg = yaml.safe_load(yml.read_text())
        fp = cfg["floor_plan"]
        mat = cfg["materials"]
        k = float(mat["exterior_cv_conductivity"])
        rows.append(
            {
                "building": cfg["name"],
                "footprint": f"{fp['width']}x{fp['height']}",
                "floors": fp["num_floors"],
                "ahus": cfg["ahu"]["num_ahus"],
                "rooms": f"{fp['min_room_size']}-{fp['max_room_size']}",
                "occ/zone": cfg["simulation"]["occupants_per_zone"],
                "k_W_mK": k,
                "U_W_m2K": round(facade_u(k), 2),
                "cv_rho": round(float(mat["exterior_cv_density"]), 0),
                "cv_cp": round(float(mat["exterior_cv_heat_capacity"]), 0),
            }
        )
    import pandas as pd

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
