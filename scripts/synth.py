"""Add composite pictures to the TRAIN split: 奶蛙 cutouts, often overlapping, with unlabelled
奶龙 / other-character cutouts as distractors. Uses training pictures only.

usage: synth.py DATASET NEWDATASET COUNT SEED NAILONG_CUTOUTS
"""
import json, random, shutil, sys
from pathlib import Path
import cv2, numpy as np
from cutouts import cutout, head_on_canvas, head_warp, visible_box, warp_full

src, dst, count = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
rng = random.Random(int(sys.argv[4]))
if dst.exists():
    sys.exit(f"{dst} already exists")
meta = json.load(open(src / "meta.json"))
train = sorted((src / "images/train").glob("*.jpg"))


pos, neg, scenes, stem = [], [], [], {}   # stem: which picture a 奶蛙 cutout came from
for f in train:
    img = cv2.imread(str(f)); h, w = img.shape[:2]
    rows = [list(map(float, l.split()))[1:] for l in (src / "labels/train" / f.name).with_suffix(".txt").read_text().splitlines()]
    kind = meta[f.name]["kind"]
    if kind.startswith("naiwa"):
        if len(rows) == 1:
            x, y, bw, bh = rows[0]
            c = cutout(img, ((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
            if c: pos.append(c); stem[id(c[0])] = f.stem
    else:
        c = cutout(img, None)
        if c: neg.append(c)
        if kind == "other" and not c and min(h, w) >= 200: scenes.append(f)
print(f"cutouts: naiwa={len(pos)} distractor={len(neg)} scenes={len(scenes)}")
dragons = [(d["img"], d["mask"]) for d in map(np.load, sorted(Path(sys.argv[5]).glob("*.npz")))]
print("奶龙 cutouts:", len(dragons))


shutil.copytree(src, dst)
for i in range(count):
    N = 640
    if rng.random() < .75:
        b = cv2.imread(str(rng.choice(scenes))); h, w = b.shape[:2]; s = N / min(h, w)
        b = cv2.resize(b, (max(N, round(w * s)), max(N, round(h * s))))
        x, y = rng.randint(0, b.shape[1] - N), rng.randint(0, b.shape[0] - N); canvas = b[y:y + N, x:x + N].copy()
    else:
        canvas = np.full((N, N, 3), [rng.randint(120, 255) for _ in range(3)], np.uint8)
    owner = np.zeros((N, N), np.int32); full = {}
    crowd = rng.random() < .3
    k = rng.randint(5, 10) if crowd else rng.randint(1, 4)
    base = rng.uniform(100, 220) if crowd else rng.uniform(180, 420)
    tiny, turned = rng.random() < .2, rng.random() < .35
    if tiny: base = rng.uniform(45, 110)
    items = [1] * k + [0] * rng.choice([0, 1, 1, 2, 3]); rng.shuffle(items)
    if rng.random() < .15: items = [0] * rng.randint(1, 3)
    cx, cy = rng.uniform(200, 440), rng.uniform(200, 440)
    for j, p in enumerate(items, 1):
        c = rng.choice(pos if p else dragons if rng.random() < .75 else neg)
        who = stem.get(id(c[0])) if p else None
        if rng.random() < .25:   # odd colours for both characters, so colour does not decide the class
            hsv = cv2.cvtColor(c[0], cv2.COLOR_BGR2HSV); hsv[..., 0] = (hsv[..., 0].astype(int) + rng.randint(15, 165)) % 180
            c = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), c[1]
        w_ = warp_full(c, base * rng.uniform(.6, 1.3), rng, rng.uniform(-180, 180) if turned else None); im, m = w_[:2]
        spread = 300 if tiny else base * (.9 if rng.random() < .6 else 2)
        x = int(cx + rng.uniform(-spread, spread) - m.shape[1] / 2); y = int(cy + rng.uniform(-spread, spread) - m.shape[0] / 2)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + m.shape[1], N), min(y + m.shape[0], N)
        if x1 - x0 < 20 or y1 - y0 < 20: continue
        im, mm = im[y0 - y:y1 - y, x0 - x:x1 - x], m[y0 - y:y1 - y, x0 - x:x1 - x]
        al = (cv2.GaussianBlur(mm, (3, 3), 0) / 255.)[..., None]
        canvas[y0:y1, x0:x1] = canvas[y0:y1, x0:x1] * (1 - al) + im * al
        owner[y0:y1, x0:x1][mm > 127] = j; full[j] = (p, (m > 127).sum(), head_on_canvas(head_warp(c, who, w_), (N, N), x, y))
    if rng.random() < .3:   # dark, blurred, noisy
        if rng.random() < .7: canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(.8, 3.5))
        noise = np.random.default_rng(i).normal(0, rng.uniform(0, 10), canvas.shape)
        canvas = np.clip(canvas * rng.uniform(.3, 1.1) + noise, 0, 255).astype(np.uint8)
    out = []
    for j, (p, area, head) in full.items():
        b = visible_box(owner, j, area, head) if p else None
        if b: out.append(f"0 {(b[0]+b[2])/2/N:.6f} {(b[1]+b[3])/2/N:.6f} {(b[2]-b[0])/N:.6f} {(b[3]-b[1])/N:.6f}")
    name = f"synth_{i:04d}"
    cv2.imwrite(str(dst / f"images/train/{name}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 95)])
    (dst / f"labels/train/{name}.txt").write_text("\n".join(out))
    meta[name + ".jpg"] = dict(kind="synth", group=name, src="synth", split="train")
json.dump(meta, open(dst / "meta.json", "w"), ensure_ascii=False)
