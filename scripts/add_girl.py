"""Add the girl with a 奶蛙 body. usage: add_girl.py GIRLDIR DATASET NEWDATASET

Pictures at least 0.80 similar to the validation picture local_0127 (directly or through each other)
never train: a few distinct poses become evaluation pictures, the rest are left out.
"""
import json, shutil, sys
from collections import Counter
from pathlib import Path

src, old, new = map(Path, sys.argv[1:4])
if new.exists(): sys.exit(f"{new} already exists")
PLACE = {n: "train" for n in ("0235", "0261", "0240", "0264", "0289", "0265", "0290", "0266")}
PLACE |= {"0238": "val", "0239": "test", "0258": "test", "0259": "test", "0263": "test"}
shutil.copytree(old, new, ignore=shutil.ignore_patterns("*.cache"))
meta = json.load(open(new / "meta.json")); meta["local_0127.jpg"]["kind"] = "naiwa_girl"
for r in json.load(open(src / "boxes.json")):
    s = PLACE.get(r["name"][3:7])
    if not s: continue
    w, h = r["size"]; shutil.copy(src / "images" / r["name"], new / "images" / s)
    (new / "labels" / s / r["name"]).with_suffix(".txt").write_text("".join(
        f"0 {(a+c)/2/w:.6f} {(b+d)/2/h:.6f} {(c-a)/w:.6f} {(d-b)/h:.6f}\n" for a, b, c, d in r["boxes"]))
    meta[r["name"]] = dict(kind="naiwa_girl", group=210000 + int(r["name"][3:7]), src="girl", split=s)
json.dump(meta, open(new / "meta.json", "w"))
y = (new / "data.yaml").read_text().replace(str(old.resolve()), str(new.resolve())); (new / "data.yaml").write_text(y)
print(Counter((m["kind"], m["split"]) for m in meta.values() if m["kind"] == "naiwa_girl"))
