"""Add the round-headed yellow 奶蛙 pictures, 80/20, with look-alike pictures kept on one side.

usage: add_round.py ROUNDDIR DATASET NEWDATASET      ROUNDDIR holds boxes.json and images/
"""
import json, random, shutil, sys
from collections import Counter
from pathlib import Path
import numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

THR = 0.80
src, old, new = map(Path, sys.argv[1:4])
if new.exists(): sys.exit(f"{new} already exists")
rows, meta = json.load(open(src / "boxes.json")), json.load(open(old / "meta.json"))
net = AutoModel.from_pretrained("facebook/dinov2-small").eval()
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small")


def embed(ims):
    out = []
    for k in range(0, len(ims), 32):
        x = proc(images=ims[k:k + 32], return_tensors="pt", do_resize=False, do_center_crop=False)
        with torch.no_grad():
            out.append(torch.nn.functional.normalize(net(**x).last_hidden_state[:, 0], dim=1).numpy())
    return np.concatenate(out)


def crop(f, b): return Image.open(f).convert("RGB").crop(tuple(map(int, b))).resize((224, 224))


E = embed([crop(src / "images" / r["name"], r["box"]) for r in rows])
near = {}      # highest similarity of each new picture to existing 奶蛙, per split
for split in ("train", "val", "test"):
    crops = []
    for n, m in meta.items():
        if m["split"] != split or m["kind"] != "naiwa" or n.startswith("synth"): continue
        W, H = Image.open(old / "images" / split / n).size
        for line in (old / "labels" / split / n).with_suffix(".txt").read_text().splitlines():
            _, x, y, w, h = map(float, line.split())
            if w * W >= 40 and h * H >= 40:
                crops.append(crop(old / "images" / split / n, [(x-w/2)*W, (y-h/2)*H, (x+w/2)*W, (y+h/2)*H]))
    near[split] = (E @ embed(crops).T).max(1)

parent = list(range(len(rows)))
def find(i):
    while parent[i] != i: i = parent[i]
    return i
for i in range(len(rows)):
    for j in range(i):
        if E[i] @ E[j] >= THR: parent[find(i)] = find(j)
groups = {}
for i in range(len(rows)): groups.setdefault(find(i), []).append(i)

# biggest group and anything close to existing training pictures train; the rest is drawn at random
order = sorted(groups.values(), key=len, reverse=True)
place = {i: "train" for i in order[0]}
rest = [g for g in order[1:]]
random.Random(0).shuffle(rest)
want = dict(test=round(len(rows) * .2), val=round(len(rows) * .1))
for g in rest:
    split = "train"
    if max(near["train"][g]) < THR:
        split = next((s for s in ("test", "val") if sum(v == s for v in place.values()) + len(g) <= want[s]), "train")
    for i in g: place[i] = split
for i, s in list(place.items()):
    if s == "train" and max(near["val"][i], near["test"][i]) >= THR: place[i] = "dropped"

shutil.copytree(old, new, ignore=shutil.ignore_patterns("*.cache"))
for i, r in enumerate(rows):
    if place[i] == "dropped": continue
    (w, h), (x1, y1, x2, y2) = r["size"], r["box"]
    shutil.copy(src / "images" / r["name"], new / "images" / place[i] / r["name"])
    (new / "labels" / place[i] / r["name"]).with_suffix(".txt").write_text(
        f"0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}\n")
    meta[r["name"]] = dict(kind="naiwa_round", group=200000 + find(i), src="round", split=place[i])
json.dump(meta, open(new / "meta.json", "w"))
y = (new / "data.yaml").read_text().replace(str(old.resolve()), str(new.resolve())); (new / "data.yaml").write_text(y)
print(Counter(place.values()), {s: [rows[i]["name"] for i in place if place[i] == s] for s in ("val", "test", "dropped")})
tr, ho = [i for i in place if place[i] == "train"], [i for i in place if place[i] in ("val", "test")]
print("closest new train/held-out pair", round(float((E[tr] @ E[ho].T).max()), 3))
print("real images", Counter("test" if m["split"] == "test" else "dev" for n, m in meta.items() if not n.startswith("synth")))
