"""Make painting-style training pictures: small, overlapping 奶蛙 inside classic paintings.

usage: paint_crowds.py DATASET PAINTINGS OUTDIR COUNT SEED NAILONG_CUTOUTS
Figures come from DATASET's training pictures only. A quarter of the pictures hold no 奶蛙 (plain painting, or with 奶龙).
Boxes cover the visible part of each figure; visible_box in cutouts.py decides which hidden figures count.
"""
import json, random, sys
from pathlib import Path
import cv2, numpy as np
from cutouts import cutout, head_on_canvas, head_warp, visible_box, warp_full

D, P, out, count, seed = Path(sys.argv[1]), sorted(Path(sys.argv[2]).glob("*.jpg")), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
if out.exists(): sys.exit(f"{out} already exists")
rng, N = random.Random(seed), 640
meta = json.load(open(D / "meta.json")); pos, stem = [], {}
for f in sorted((D / "images/train").glob("*.jpg")):
    if not meta[f.name]["kind"].startswith("naiwa"): continue
    rows = [list(map(float, l.split()))[1:] for l in (D / "labels/train" / f"{f.stem}.txt").read_text().splitlines()]
    if len(rows) != 1: continue
    im = cv2.imread(str(f)); h, w = im.shape[:2]; x, y, a, b = rows[0]
    c = cutout(im, ((x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h))
    if c: pos.append(c); stem[id(c[0])] = f.stem
dragons = [(d["img"], d["mask"]) for d in map(np.load, sorted(Path(sys.argv[6]).glob("*.npz")))]
print(f"奶蛙 cutouts {len(pos)}, 奶龙 cutouts {len(dragons)}, paintings {len(P)}")


def match(im, m, ref, k):
    """Move the figure's colours part of the way to those of the painting behind it."""
    a, b = (cv2.cvtColor(i, cv2.COLOR_BGR2LAB).astype(np.float32) for i in (im, ref)); v = a[m > 127]
    if len(v) < 20: return im
    t = (a - v.mean(0)) * ((1-k) + k * np.clip(b.std((0, 1)) / (v.std(0) + 1), .5, 1.5)) + v.mean(0) * (1-k) + b.mean((0, 1)) * k
    return cv2.cvtColor(t.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)


for k in ("images", "labels"): (out / k / "train").mkdir(parents=True)
new, boxes = {}, 0
for i in range(count):
    b = cv2.imread(str(rng.choice(P))); h, w = b.shape[:2]; s = N / min(h, w) * rng.uniform(1, 1.5)
    b = cv2.resize(b, (max(N, round(w*s)), max(N, round(h*s)))); H = rng.choice([N, N, 420]); x, y = rng.randint(0, b.shape[1]-N), rng.randint(0, b.shape[0]-H)
    canvas = b[y:y+H, x:x+N].copy(); owner = np.zeros((H, N), int); full = {}
    empty = rng.random() < .25; items = [0] * rng.choice([0, 0, 1, 2]) if empty else [1] * rng.randint(3, 14) + [0] * rng.choice([0, 0, 1, 2])
    base = rng.uniform(150, 300) if len(items) < 5 else rng.uniform(70, 200); clumps = [(rng.uniform(.15, .85) * N, rng.uniform(.2, .8) * H) for _ in range(rng.randint(1, 3))]
    items = sorted(((base * rng.uniform(.4, 1.5), p) for p in items), key=lambda t: t[0] + rng.uniform(-60, 60)); mix = rng.uniform(0, .45)
    for j, (size, p) in enumerate(items, 1):
        c = rng.choice(pos if p else dragons); w_ = warp_full(c, max(size, 36), rng, rng.uniform(-180, 180) if rng.random() < .25 else None); im, m = w_[:2]
        cx, cy = rng.choice(clumps); x = int(cx + rng.gauss(0, base*.8) - m.shape[1]/2); y = int(cy + rng.gauss(0, base*.5) - m.shape[0]/2)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x+m.shape[1], N), min(y+m.shape[0], H)
        if x1-x0 < 16 or y1-y0 < 16: continue
        im = match(im, m, canvas[y0:y1, x0:x1], mix); im, mm = im[y0-y:y1-y, x0-x:x1-x], m[y0-y:y1-y, x0-x:x1-x]
        al = (cv2.GaussianBlur(mm, (3, 3), 0) / 255.)[..., None]; canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1-al) + im * al
        owner[y0:y1, x0:x1][mm > 127] = j; full[j] = (p, (m > 127).sum(), head_on_canvas(head_warp(c, stem.get(id(c[0])), w_), (H, N), x, y))
    style = rng.random()   # brush strokes over figures and background together
    if style < .1: canvas = cv2.stylization(canvas, sigma_s=rng.uniform(8, 40), sigma_r=rng.uniform(.15, .4))
    elif style < .65: canvas = cv2.edgePreservingFilter(canvas, flags=1, sigma_s=rng.uniform(8, 30), sigma_r=rng.uniform(.15, .35))
    if rng.random() < .5:   # canvas grain
        g = cv2.GaussianBlur(np.random.default_rng(seed*100000+i).normal(0, 1, (H, N)).astype(np.float32), (0, 0), .8); canvas = np.clip(canvas + (g * rng.uniform(6, 22))[..., None], 0, 255).astype(np.uint8)
    lab = []
    for j, (p, area, head) in full.items():
        b = visible_box(owner, j, area, head) if p else None
        if b: lab.append(f"0 {(b[0]+b[2])/2/N:.6f} {(b[1]+b[3])/2/H:.6f} {(b[2]-b[0])/N:.6f} {(b[3]-b[1])/H:.6f}")
    name = f"paint_{i:04d}"; cv2.imwrite(str(out / f"images/train/{name}.jpg"), canvas, [1, rng.randint(50, 95)]); (out / f"labels/train/{name}.txt").write_text("\n".join(lab))
    boxes += len(lab); new[name + ".jpg"] = dict(kind="synth", group=name, src="paint", split="train")
json.dump(new, open(out / "meta.json", "w")); print("pictures", count, "boxes", boxes)
