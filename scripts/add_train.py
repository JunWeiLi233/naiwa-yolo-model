"""Add a reviewed batch to the training split only, dropping anything that repeats a val/test picture.

usage: add_train.py BATCHDIR DATASET NEWDATASET CROP_NAMES.json CROP_EMB.npy [threshold]
BATCHDIR holds rev.json, pool/ and lab/*.json. DATASET is left untouched.
"""
import json, shutil, sys
from collections import Counter
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

X, old, new = map(Path, sys.argv[1:4])
names, emb = json.load(open(sys.argv[4])), np.load(sys.argv[5])
thr = float(sys.argv[6]) if len(sys.argv) > 6 else 0.80
if new.exists(): shutil.rmtree(new)
shutil.copytree(old, new, ignore=shutil.ignore_patterns("*.cache"))
meta = json.load(open(new / "meta.json"))
held = emb[[i for i, n in enumerate(names) if meta.get(n, {}).get("split") in ("val", "test")]]
rev, ans = json.load(open(X / "rev.json")), {}
for f in sorted((X / "lab").glob("*.json")): ans.update(json.load(open(f)))
assert all(str(i) in ans for i in range(len(rev))), "unlabelled ids"
net = AutoModel.from_pretrained("facebook/dinov2-small").eval()
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")


def embed(ims):
    with torch.no_grad():
        x = proc(images=[i.resize((224, 224)) for i in ims], return_tensors="pt", do_resize=False, do_center_crop=False)
        return torch.nn.functional.normalize(net(**x).last_hidden_state[:, 0], dim=1).numpy()


tally = Counter()
for i, r in enumerate(rev):
    a, (w, h) = ans[str(i)], r["size"]
    if a == "skip": tally["skip"] += 1; continue
    im = Image.open(X / "pool" / r["name"]).convert("RGB")
    boxes = [[b[k] / (w, h)[k % 2] for k in range(4)] if cited else b for cited, b in
             ((isinstance(b, int), r["boxes"][b] if isinstance(b, int) else b) for b in (a if isinstance(a, list) else []))]
    boxes = [[min(max(v, 0), 1) for v in b] for b in boxes]
    big = [b for b in boxes if (b[2]-b[0]) * (b[3]-b[1]) > 0.03]
    if big and (embed([im.crop((int(b[0]*w), int(b[1]*h), int(b[2]*w)+1, int(b[3]*h)+1)) for b in big]) @ held.T).max() > thr:
        tally["repeats held-out"] += 1; continue
    kind = "naiwa" if boxes else "nailong" if a == "nailong" else "other"
    shutil.copy(X / "pool" / r["name"], new / "images/train" / r["name"])
    (new / "labels/train" / r["name"]).with_suffix(".txt").write_text("".join(
        f"0 {(b[0]+b[2])/2:.6f} {(b[1]+b[3])/2:.6f} {b[2]-b[0]:.6f} {b[3]-b[1]:.6f}\n" for b in boxes))
    meta[r["name"]] = dict(kind=kind, group=r["group"], src=r["src"], split="train"); tally[kind] += 1
json.dump(meta, open(new / "meta.json", "w"))
y = (new / "data.yaml").read_text().replace(str(old.resolve()), str(new.resolve())); (new / "data.yaml").write_text(y)
print(dict(tally)); print("train", Counter(v["kind"] for v in meta.values() if v["split"] == "train"))
