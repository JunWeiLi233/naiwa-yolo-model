"""Move whole near-duplicate groups from test to train until test is 20% of all images.

usage: rebalance.py DATASET NEWDATASET CROP_NAMES.json CROP_EMB.npy [0.80]
A group only moves if none of its creatures resembles (cosine > limit) one that stays in val or test.
"""
import json, random, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
names, emb = json.load(open(sys.argv[3])), np.load(sys.argv[4])
limit = float(sys.argv[5]) if len(sys.argv) > 5 else 0.80
emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
if dst.exists():
    sys.exit(f"{dst} already exists")
meta = json.load(open(src / "meta.json"))
rows = defaultdict(list)
for i, n in enumerate(names):
    rows[n if isinstance(n, str) else n[0]].append(i)
test = {n for n, m in meta.items() if m["split"] == "test"}
held = {n for n, m in meta.items() if m["split"] == "val"}
excess = len(test) - round(.2 * len(meta))
quota = {k: round(excess * c / len(test)) for k, c in Counter(meta[n]["kind"] for n in test).items()}
quota["naiwa"] += excess - sum(quota.values())
print("excess", excess, "quota", quota)
groups = defaultdict(list)
for n in sorted(test):
    groups[meta[n]["group"]].append(n)
order = sorted(groups); random.Random(0).shuffle(order)
for g in order:
    ns = groups[g]; kinds = Counter(meta[n]["kind"] for n in ns)
    if any(quota[k] < c for k, c in kinds.items()):
        continue
    mine = [i for n in ns for i in rows[n]]
    stay = [i for n in (test | held) - set(ns) for i in rows[n]]
    if mine and stay and (emb[mine] @ emb[stay].T).max() > limit:
        continue
    for n in ns:
        test.discard(n); meta[n]["split"] = "train"
    quota = {k: q - kinds.get(k, 0) for k, q in quota.items()}
print("left over", quota)
for s in ("train", "val", "test"):
    for d in ("images", "labels"):
        (dst / d / s).mkdir(parents=True)
old = json.load(open(src / "meta.json"))
for n, m in meta.items():
    t = Path(n).with_suffix(".txt").name
    shutil.copy2(src / "images" / old[n]["split"] / n, dst / "images" / m["split"] / n)
    shutil.copy2(src / "labels" / old[n]["split"] / t, dst / "labels" / m["split"] / t)
json.dump(meta, open(dst / "meta.json", "w"), ensure_ascii=False)
(dst / "data.yaml").write_text((src / "data.yaml").read_text().replace(str(src.resolve()), str(dst.resolve())))
c = Counter(m["split"] for m in meta.values()); print(c, "test share", c["test"] / len(meta))
print(Counter((m["split"], m["kind"]) for m in meta.values()))
