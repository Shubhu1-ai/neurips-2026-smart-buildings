import json
import sys

for path in sys.argv[1:]:
    nb = json.load(open(path, encoding="utf-8"))
    print("=" * 30, path, "cells=", len(nb["cells"]))
    for i, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"])
        print(f"--- [{i}] {cell['cell_type']} len={len(src)}")
        print(src[:1200])
