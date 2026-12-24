"""Build the lookalike-animal set: animal photos alone (no labels) and the same photos with 奶蛙 pasted in.

usage: animal_set.py ANIMALS_DIR CUTOUTS OUTDIR [SKIP.txt]
ANIMALS_DIR comes from fetch_animals.py; SKIP.txt lists photos rejected by eye.
Photos split 60/20/20 into train/val/test per animal; near-duplicates stay together.
train holds only the plain photos; val and test hold both cases, using 奶蛙 cutouts of the same split.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel
from cutouts import warp

src, cuts, dst = map(Path, sys.argv[1:4])
skip = set(Path(sys.argv[4]).read_text().split()) if len(sys.argv) > 4 else set()
if dst.exists():
    sys.exit(f"{dst} already exists")
rec = [r for r in json.load(open(src / "animals.json")) if r["name"] not in skip]
proc = AutoImageProcessor.from_pretrained("facebook/dinov2-small"); net = AutoModel.from_pretrained("facebook/dinov2-small").eval()
E = []
for r in rec:
    with torch.no_grad():
        E.append(torch.nn.functional.normalize(net(**proc(images=Image.open(src / "img" / r["name"]).resize((224, 224)), return_tensors="pt",
                 do_resize=False, do_center_crop=False)).last_hidden_state[:, 0], dim=1)[0].numpy())
sim = np.array(E) @ np.array(E).T
group = list(range(len(rec)))
for i in range(len(rec)):
    for j in np.where(sim[i, :i] > .85)[0]:
        a, b = group[i], group[j]; group = [b if g == a else g for g in group]
by = defaultdict(lambda: defaultdict(list))
for r, g in zip(rec, group): by[rec[g]["animal"]][g].append(r)
rng, split = random.Random(0), {}
for animal, gs in sorted(by.items()):
    order = sorted(gs); rng.shuffle(order); total = sum(len(gs[g]) for g in order); done = 0
    for g in order:
        s = "test" if done < .2 * total else "val" if done < .4 * total else "train"; done += len(gs[g])
        for r in gs[g]: split[r["name"]] = s
meta = {}
for s in ("train", "val", "test"):
    for d in ("images", "labels"): (dst / d / s).mkdir(parents=True)
pos = {s: [(d["img"], d["mask"]) for d in map(np.load, sorted((cuts / s / "naiwa").glob("*.npz")))] for s in ("val", "test")}


def save(name, img, lab, **m):
    cv2.imwrite(str(dst / "images" / m["split"] / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    (dst / "labels" / m["split"] / f"{name}.txt").write_text("\n".join(lab)); meta[name + ".jpg"] = m


for r, g in zip(rec, group):
    s, stem = split[r["name"]], r["name"][:-4]; img = cv2.imread(str(src / "img" / r["name"])); H, W = img.shape[:2]
    base = dict(split=s, group=f"animal{g}", src="commons", animal=r["animal"], page=r["page"], licence=r["licence"])
    save(stem, img, [], kind="animal_only", **base)
    if s == "train": continue
    n, lab, canvas = rng.choice([1, 1, 2]), [], img.copy(); order = [0, 1]; rng.shuffle(order)
    for k in range(n):   # 奶蛙 near the left or right edge, so the animal in the middle stays visible
        im, m = warp(rng.choice(pos[s]), min(H, W) * rng.uniform(.3, .55), rng, rng.uniform(-15, 15)); h, w = m.shape
        x = rng.randint(0, max(1, W // 8)) if order[k] == 0 else W - w - rng.randint(0, max(1, W // 8)); y = rng.randint(max(0, H // 3), max(H // 3, H - h))
        x = max(0, min(x, W - w)); y = max(0, min(y, H - h))
        al = (cv2.GaussianBlur(m, (3, 3), 0) / 255.)[..., None]
        canvas[y:y+h, x:x+w] = canvas[y:y+h, x:x+w] * (1 - al) + im * al
        ys, xs = np.where(m > 127); q = (x + xs.min(), y + ys.min(), x + xs.max() + 1, y + ys.max() + 1)
        lab.append((q, f"0 {(q[0]+q[2])/2/W:.6f} {(q[1]+q[3])/2/H:.6f} {(q[2]-q[0])/W:.6f} {(q[3]-q[1])/H:.6f}"))
    if n == 2 and lab[0][0][2] > lab[1][0][0] and lab[0][0][0] < lab[1][0][2]: continue   # overlapping pair: skip, the hard set covers it
    save(stem + "_mix", canvas, [l for _, l in lab], kind="animal_with_naiwa", **base)
json.dump(meta, open(dst / "meta.json", "w"), ensure_ascii=False)
for s in ("train", "val", "test"): print(s, {k: sum(m["split"] == s and m["kind"] == k for m in meta.values()) for k in ("animal_only", "animal_with_naiwa")})
