"""Make training pictures of two or three same-coloured 奶蛙 lying over each other, often turned, sometimes degraded.

usage: pairs.py DATASET OUTDIR COUNT SEED NAILONG_CUTOUTS
Figures come from DATASET's training pictures only. Every fifth picture shows 奶龙 pairs instead and has no box.
Boxes cover the visible part; visible_box in cutouts.py decides which hidden figures count.
"""
import json, random, sys
from pathlib import Path
import cv2, numpy as np
from cutouts import cutout, head_on_canvas, head_warp, visible_box, warp_full

NO_FACE = {"aag_0173", "aag_0474", "aag_0401"}   # two rear views and a leg: nothing in a pasted copy says 奶蛙

D, out, count, seed = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
if out.exists(): sys.exit(f"{out} already exists")
rng, noise = random.Random(seed), np.random.default_rng(seed)
meta, pos, scenes, stem = json.load(open(D / "meta.json")), [], [], {}
for f in sorted((D / "images/train").glob("*.jpg")):
    kind = meta[f.name]["kind"]
    if f.stem in NO_FACE: continue
    if kind != "other" and not kind.startswith("naiwa"): continue
    im = cv2.imread(str(f)); h, w = im.shape[:2]
    if kind == "other":
        if min(h, w) >= 300: scenes.append(f)
        continue
    rows = [list(map(float, l.split()))[1:] for l in (D / "labels/train" / f"{f.stem}.txt").read_text().splitlines()]
    if len(rows) != 1: continue
    x, y, a, b = rows[0]; c = cutout(im, ((x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h))
    if c: pos.append(c); stem[id(c[0])] = f.stem
dragons = [(d["img"], d["mask"]) for d in map(np.load, sorted(Path(sys.argv[5]).glob("*.npz")))]
hue = lambda c: np.median(cv2.cvtColor(c[0], cv2.COLOR_BGR2LAB)[c[1] > 0], 0)
hues = {id(c): hue(c) for c in pos + dragons}
print(f"奶蛙 cutouts {len(pos)}, 奶龙 cutouts {len(dragons)}, backgrounds {len(scenes)}")
for k in ("images", "labels"): (out / k / "train").mkdir(parents=True)
new, boxes = {}, 0
for i in range(count):
    W, H = rng.choice([(640, 640), (640, 480), (480, 640)])
    if rng.random() < .5:
        canvas = np.full((H, W, 3), [rng.randint(200, 255)] * 3 if rng.random() < .6 else [rng.randint(90, 255) for _ in range(3)], np.uint8)
    else:
        b = cv2.imread(str(rng.choice(scenes))); h, w = b.shape[:2]; s = max(W / w, H / h)
        canvas = cv2.resize(b, (max(W, round(w*s)), max(H, round(h*s))))[:H, :W].copy()
    pool, yes = (dragons, 0) if i % 5 == 4 else (pos, 1)
    first = rng.choice(pool); near = sorted(pool, key=lambda c: np.abs(hues[id(c)] - hues[id(first)]).sum())[:15]   # includes the figure itself
    size = rng.uniform(.5, .95) * min(W, H); owner, full = np.zeros((H, W), int), {}
    px, py, step = W * rng.uniform(.3, .6), H * rng.uniform(.35, .6), rng.uniform(.2, .55) * size
    for j in range(1, 1 + rng.choice([2, 2, 2, 3])):
        turn = rng.uniform(-20, 20) if j == 1 and rng.random() < .7 else rng.choice([-90, 90, 180]) + rng.uniform(-30, 30) if rng.random() < .5 else rng.uniform(-45, 45)
        c = first if j == 1 else rng.choice(near); w_ = warp_full(c, size * (1 if j == 1 else rng.uniform(.6, 1.1)), rng, turn); im, m = w_[:2]
        if j > 1: px += rng.choice([-1, 1]) * step; py += rng.uniform(-.2, .9) * step
        x, y = int(px - m.shape[1]/2), int(py - m.shape[0]/2)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x+m.shape[1], W), min(y+m.shape[0], H)
        if x1-x0 < 30 or y1-y0 < 30: continue
        im, mm = im[y0-y:y1-y, x0-x:x1-x], m[y0-y:y1-y, x0-x:x1-x]; al = (cv2.GaussianBlur(mm, (3, 3), 0) / 255.)[..., None]
        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1-al) + im * al
        owner[y0:y1, x0:x1][mm > 127] = j; full[j] = ((m > 127).sum(), head_on_canvas(head_warp(c, stem.get(id(c[0])), w_), (H, W), x, y))
    if rng.random() < .35:   # small, blurred, dark, noisy
        s = rng.uniform(.25, .7); canvas = cv2.resize(cv2.resize(canvas, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (W, H))
        canvas = np.clip(canvas * rng.uniform(.35, 1.15) + noise.normal(0, rng.uniform(0, 12), canvas.shape), 0, 255).astype(np.uint8)
    lines = []
    for j, (area, head) in full.items():
        b = visible_box(owner, j, area, head) if yes else None
        if b: lines.append(f"0 {(b[0]+b[2])/2/W:.6f} {(b[1]+b[3])/2/H:.6f} {(b[2]-b[0])/W:.6f} {(b[3]-b[1])/H:.6f}")
    n = f"pair_{i:04d}"; boxes += len(lines)
    cv2.imwrite(str(out / f"images/train/{n}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 95)])
    (out / f"labels/train/{n}.txt").write_text("\n".join(lines)); new[n + ".jpg"] = dict(kind="synth", src="pair", split="train")
json.dump(new, open(out / "meta.json", "w")); print("pictures", len(new), "boxes", boxes)
