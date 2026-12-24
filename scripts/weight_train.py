"""Write DATASET/train.txt so hard pictures are seen more often, and point data.yaml at it.

usage: weight_train.py DATASET HOT.txt     (HOT.txt: names of mined false-positive pictures)
Cow-character pictures x4, the girl with a 奶蛙 body x3, pictures with 2+ 奶蛙 x3, mined false positives x2, the rest x1.
"""
import json, sys
from collections import Counter
from pathlib import Path

D = Path(sys.argv[1]); meta = json.load(open(D / "meta.json")); hot = set(Path(sys.argv[2]).read_text().split())
out, count = [], Counter()
for f in sorted((D / "images/train").glob("*.jpg")):
    m = meta[f.name]; n = len((D / "labels/train" / f.name).with_suffix(".txt").read_text().split()) // 5
    k = "cow" if m["src"] == "aag" and m["kind"] == "other" else "hot" if f.name in hot else "girl" if m["kind"] == "naiwa_girl" else "multi" if m["kind"].startswith("naiwa") and n > 1 else "one"
    count[k] += 1; out += [str(f.resolve())] * dict(cow=4, hot=2, multi=3, girl=3, one=1)[k]
(D / "train.txt").write_text("\n".join(out))
y = (D / "data.yaml").read_text(); (D / "data.yaml").write_text(y.replace("train: images/train", "train: train.txt"))
print(dict(count), "entries", len(out))
