"""Remove train/val images that show the same picture as a held-out image.

usage: purge_leaks.py DATASET CROP_NAMES.json CROP_EMB.npy [threshold]
Compares DINOv2 embeddings of the boxed creatures, so borders, mats and crops do not hide a copy.
"""
import json, sys
from pathlib import Path
import numpy as np

root = Path(sys.argv[1]); names = json.load(open(sys.argv[2])); emb = np.load(sys.argv[3])
thr = float(sys.argv[4]) if len(sys.argv) > 4 else 0.80
meta = json.load(open(root / "meta.json"))


def purge(held, source):
    a = [i for i, n in enumerate(names) if n in meta and meta[n]["split"] in source]
    b = [i for i, n in enumerate(names) if n in meta and meta[n]["split"] == held]
    hit = {names[a[i]] for i in np.where((emb[a] @ emb[b].T).max(1) > thr)[0]}
    for n in hit:
        s = meta.pop(n)["split"]
        (root / "images" / s / n).unlink(); (root / "labels" / s / n).with_suffix(".txt").unlink()
    left = [i for i in a if names[i] in meta]
    print(f"{held} vs {source}: removed {len(hit)}; max similarity left {(emb[left] @ emb[b].T).max():.3f}")


purge("test", ("train", "val"))
purge("val", ("train",))
for c in (root / "labels").glob("*.cache"): c.unlink()
json.dump(meta, open(root / "meta.json", "w"))
for s in ("train", "val", "test"):
    k = [v["kind"] for v in meta.values() if v["split"] == s]
    print(s, {x: k.count(x) for x in sorted(set(k))})
