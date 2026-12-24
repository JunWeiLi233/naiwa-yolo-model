"""Make training pictures of one big 奶蛙 with smaller, same-coloured ones peeking out from behind it.

usage: huddles.py DATASET PAINTINGS OUTDIR COUNT SEED
Figures come from DATASET's training pictures only. Backgrounds: paintings, training scenes or plain colour.
"""
import json, math, random, sys
from pathlib import Path
import cv2, numpy as np
from cutouts import HEAD_NOT_ON_TOP, cutout, head_on_canvas, head_warp, visible_box, warp_full

D, P, out, count, seed = Path(sys.argv[1]), sorted(Path(sys.argv[2]).glob("*.jpg")), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
if out.exists(): sys.exit(f"{out} already exists")
rng = random.Random(seed); meta = json.load(open(D / "meta.json")); pos, scenes = [], []
for f in sorted((D / "images/train").glob("*.jpg")):
    kind = meta[f.name]["kind"]
    if kind == "other": scenes.append(f)
    if not kind.startswith("naiwa") or f.stem in HEAD_NOT_ON_TOP: continue
    im = cv2.imread(str(f)); h, w = im.shape[:2]
    rows = [list(map(float, l.split()))[1:] for l in (D / "labels/train" / f"{f.stem}.txt").read_text().splitlines()]
    if len(rows) != 1: continue
    x, y, a, b = rows[0]; c = cutout(im, ((x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h))
    if c: pos.append((f.stem, c, np.median(cv2.cvtColor(c[0], cv2.COLOR_BGR2LAB)[c[1] > 0], 0)))
print(f"奶蛙 cutouts {len(pos)}, paintings {len(P)}, scenes {len(scenes)}")
for k in ("images", "labels"): (out / k / "train").mkdir(parents=True)
new, boxes = {}, 0
for i in range(count):
    W, H = rng.choice([(640, 640), (640, 480), (640, 400), (480, 640)]); r = rng.random()
    if r < .2: canvas = np.full((H, W, 3), [rng.randint(90, 255) for _ in range(3)], np.uint8)
    else:
        b = cv2.imread(str(rng.choice(P if r < .65 else scenes))); h, w = b.shape[:2]; s = max(W / w, H / h) * rng.uniform(1, 1.4)
        b = cv2.resize(b, (max(W, round(w*s)), max(H, round(h*s)))); x, y = rng.randint(0, b.shape[1]-W), rng.randint(0, b.shape[0]-H); canvas = b[y:y+H, x:x+W].copy()
    big = rng.choice(pos); near = sorted(pos, key=lambda c: np.abs(c[2] - big[2]).sum())[:20 if rng.random() < .75 else len(pos)]
    size = rng.uniform(.6, 1) * min(W, H); cx, cy = W * rng.uniform(.35, .65), H * rng.uniform(.4, .65)
    turn = rng.uniform(-80, 80) if rng.random() < .4 else rng.uniform(-15, 15)   # a lying big figure in 40%
    n = rng.randint(2, 9); small = size * rng.uniform(.3, .65); start = rng.uniform(0, 6.3)
    items = []
    for k in range(n):   # around the upper two thirds of the big figure, heads pointing away from it
        t = start + k * 6.28 / n + rng.uniform(-.25, .25)
        if math.sin(t) > .6: continue
        d = rng.uniform(.22, .45) * size
        items.append((rng.choice(near), small * rng.uniform(.75, 1.25), rng.uniform(-30, 30) + 25 * math.cos(t) * -1, cx + d * math.cos(t), cy + d * math.sin(t)))
    rng.shuffle(items); items.append((big, size, turn, cx, cy))
    if rng.random() < .4: items.append((rng.choice(near), small, rng.uniform(-60, 60), cx + rng.uniform(-.35, .35)*size, cy + rng.uniform(.2, .45)*size))   # one in front
    owner, full = np.zeros((H, W), int), {}
    for j, ((stem, c, _), sz, a, px, py) in enumerate(items, 1):
        w_ = warp_full(c, sz, rng, a); im, m = w_[:2]; x, y = int(px - m.shape[1]/2), int(py - m.shape[0]/2)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x+m.shape[1], W), min(y+m.shape[0], H)
        if x1-x0 < 16 or y1-y0 < 16: continue
        im, mm = im[y0-y:y1-y, x0-x:x1-x], m[y0-y:y1-y, x0-x:x1-x]; al = (cv2.GaussianBlur(mm, (3, 3), 0) / 255.)[..., None]
        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1-al) + im * al
        owner[y0:y1, x0:x1][mm > 127] = j; full[j] = ((m > 127).sum(), head_on_canvas(head_warp(c, stem, w_), (H, W), x, y))
    if rng.random() < .45: canvas = cv2.edgePreservingFilter(canvas, flags=1, sigma_s=rng.uniform(8, 30), sigma_r=rng.uniform(.15, .35))
    if rng.random() < .3: canvas = np.clip(canvas * rng.uniform(.4, 1.1) + np.random.default_rng(seed*100000+i).normal(0, rng.uniform(0, 10), canvas.shape), 0, 255).astype(np.uint8)
    lab = []
    for j, (area, head) in full.items():
        b = visible_box(owner, j, area, head)
        if b: lab.append(f"0 {(b[0]+b[2])/2/W:.6f} {(b[1]+b[3])/2/H:.6f} {(b[2]-b[0])/W:.6f} {(b[3]-b[1])/H:.6f}")
    name = f"huddle_{i:04d}"; cv2.imwrite(str(out / f"images/train/{name}.jpg"), canvas, [1, rng.randint(40, 95)]); (out / f"labels/train/{name}.txt").write_text("\n".join(lab))
    boxes += len(lab); new[name + ".jpg"] = dict(kind="synth", src="huddle", split="train")
json.dump(new, open(out / "meta.json", "w")); print("pictures", count, "boxes", boxes)
