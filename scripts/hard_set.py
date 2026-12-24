"""Build hard composites that mix 奶蛙 (labelled) with 奶龙 (never labelled).

usage: hard_set.py DATASET CUTOUTS OUTDIR PER_CASE
CUTOUTS holds hand-checked {val,test}/{naiwa,nailong}/*.npz (img, mask). Writes OUTDIR/images/{val,test}. Each split uses only cutouts and scenes from the same split of DATASET.
"""
import json, random, sys
from pathlib import Path
import cv2, numpy as np
from cutouts import cutout, warp

src, cuts, dst, per = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])
if dst.exists():
    sys.exit(f"{dst} already exists")
meta, N = json.load(open(src / "meta.json")), 640
CASES = ["side_by_side", "overlap", "crowd", "same_colour", "rotated", "small", "degraded", "nailong_only"]
out_meta = {}


def recolour(c, ref):
    """Shift the figure's mean colour to that of `ref`, so colour alone cannot separate the two."""
    a, b = (cv2.cvtColor(i, cv2.COLOR_BGR2LAB).astype(float) for i in (c[0], ref[0]))
    a += b[ref[1] > 0].mean(0) - a[c[1] > 0].mean(0)
    return cv2.cvtColor(a.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR), c[1]


for split in ("val", "test"):
    rng = random.Random(split)
    pos, neg = ([(d["img"], d["mask"]) for d in map(np.load, sorted((cuts / split / k).glob("*.npz")))] for k in ("naiwa", "nailong"))
    scenes = []
    for f in sorted((src / "images" / split).glob("*.jpg")):
        if meta[f.name]["kind"] == "other":
            img = cv2.imread(str(f))
            if min(img.shape[:2]) >= 200 and not cutout(img, None): scenes.append(f)
    print(f"{split}: cutouts naiwa={len(pos)} nailong={len(neg)} scenes={len(scenes)}")
    for d in ("images", "labels"): (dst / d / split).mkdir(parents=True)
    for case in CASES:
        for i in range(per):
            b = cv2.imread(str(rng.choice(scenes))); h, w = b.shape[:2]; s = N / min(h, w)
            b = cv2.resize(b, (max(N, round(w * s)), max(N, round(h * s))))
            x, y = rng.randint(0, b.shape[1] - N), rng.randint(0, b.shape[0] - N)
            canvas = b[y:y+N, x:x+N].copy()
            a = [1, 0]
            if case == "crowd": a = [1] * rng.randint(2, 4) + [0] * rng.randint(2, 4)
            if case == "nailong_only": a = [0] * rng.randint(1, 3)
            rng.shuffle(a)
            size = {"crowd": 200, "small": 85, "overlap": 330}.get(case, 270)
            if case == "nailong_only": size = [420, 290, 210][len(a) - 1]
            order = list(range(len(a))); rng.shuffle(order)
            owner, area = np.zeros((N, N), int), {}
            for j, p in enumerate(a, 1):
                c = rng.choice(pos if p else neg)
                if case == "same_colour" and not p: c = recolour(c, rng.choice(pos))
                ang = rng.uniform(-180, 180) if case == "rotated" else rng.uniform(-12, 12)
                im, m = warp(c, size * rng.uniform(.85, 1.15), rng, ang)
                mh, mw = m.shape
                if case == "crowd":
                    cx, cy = 130 + 190 * (order[j-1] % 3), 130 + 190 * (order[j-1] // 3)
                elif case == "small":
                    cx, cy = rng.uniform(60, 260) + 320 * (j - 1), rng.uniform(80, 560)
                else:
                    gap = 85 if case == "overlap" else 155
                    cx = 320 if len(a) == 1 else 320 + gap * (2 * j - 1 - len(a)) * (.68 if len(a) == 3 else 1)
                    cy = 320 + rng.uniform(-60, 60)
                x = int(np.clip(cx - mw / 2, 0, max(N - mw, 0))); y = int(np.clip(cy - mh / 2, 0, max(N - mh, 0)))
                im, m = im[:N-y, :N-x], m[:N-y, :N-x]; hh, ww = m.shape
                al = (cv2.GaussianBlur(m, (3, 3), 0) / 255.)[..., None]
                canvas[y:y+hh, x:x+ww] = canvas[y:y+hh, x:x+ww] * (1 - al) + im * al
                owner[y:y+hh, x:x+ww][m > 127] = j; area[j] = (m > 127).sum()
            if case == "degraded":
                canvas = cv2.GaussianBlur(canvas, (0, 0), rng.uniform(1.5, 3.5))
                canvas = np.clip(canvas * rng.uniform(.3, .75) + np.random.default_rng(i).normal(0, 8, canvas.shape), 0, 255).astype(np.uint8)
            lab, dragons = [], []
            for j, p in enumerate(a, 1):
                ys, xs = np.where(owner == j)
                if len(xs) < .3 * area[j]: continue
                q = [int(v) for v in (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)]
                if p: lab.append(f"0 {(q[0]+q[2])/2/N:.6f} {(q[1]+q[3])/2/N:.6f} {(q[2]-q[0])/N:.6f} {(q[3]-q[1])/N:.6f}")
                else: dragons.append(q)
            name = f"{split}_{case}_{i:03d}"
            cv2.imwrite(str(dst / "images" / split / f"{name}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 25 if case == "degraded" else 90])
            (dst / "labels" / split / f"{name}.txt").write_text("\n".join(lab))
            out_meta[name + ".jpg"] = dict(kind=case, group=name, src="hard", split=split, nailong=dragons)
json.dump(out_meta, open(dst / "meta.json", "w"))
