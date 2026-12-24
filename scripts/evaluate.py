"""Detection precision/recall/F1 at IoU 0.5.

usage: evaluate.py WEIGHTS DATASET val            picks the confidence that maximises val F1
       evaluate.py WEIGHTS DATASET test --conf C  scores at that fixed confidence
"""
import argparse, json, random
from collections import defaultdict
from pathlib import Path
from PIL import Image
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument("weights"); p.add_argument("dataset"); p.add_argument("split")
p.add_argument("--conf", type=float); p.add_argument("--imgsz", type=int, default=640)
p.add_argument("--nms", type=float, default=0.6); p.add_argument("--errors")
a = p.parse_args()
root = Path(a.dataset)
if a.split == "test" and a.conf is None:
    p.error("test needs --conf chosen on val")
meta = defaultdict(lambda: dict(kind="all pictures"))     # meta.json (picture groups) is optional
if (root / "meta.json").exists(): meta.update(json.load(open(root / "meta.json")))
model = YOLO(a.weights)


def iou(p, q):
    w = min(p[2], q[2]) - max(p[0], q[0]); h = min(p[3], q[3]) - max(p[1], q[1])
    i = max(w, 0) * max(h, 0)
    return i / ((p[2]-p[0])*(p[3]-p[1]) + (q[2]-q[0])*(q[3]-q[1]) - i)


data = []
for f in sorted((root / "images" / a.split).glob("*.jpg")):
    w, h = Image.open(f).size
    gt = []
    for line in (root / "labels" / a.split / f.name).with_suffix(".txt").read_text().splitlines():
        _, x, y, bw, bh = map(float, line.split())
        gt.append(((x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h))
    r = model.predict(f, conf=0.01, iou=a.nms, imgsz=a.imgsz, verbose=False)[0].boxes
    data.append((f.name, gt, sorted(zip(r.conf.tolist(), r.xyxy.tolist()), reverse=True)))


def score(conf, rows):
    tp = fp = fn = 0; per = {}
    for name, gt, pred in rows:
        left, t, x = list(gt), 0, 0
        for c, b in pred:
            if c < conf: break
            best = max(left, key=lambda g: iou(g, b), default=None)
            if best is not None and iou(best, b) >= 0.5: left.remove(best); t += 1
            else: x += 1
        tp += t; fp += x; fn += len(left); per[name] = (t, x, len(left))
    P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return 2 * tp / max(2 * tp + fp + fn, 1), P, R, tp, fp, fn, per


conf = a.conf if a.conf is not None else max((c / 100 for c in range(5, 95)), key=lambda c: (score(c, data)[0], -abs(c - 0.5)))
F, P, R, tp, fp, fn, per = score(conf, data)
groups = defaultdict(list)
for row in data: groups[meta[row[0]].get("group", row[0])].append(row)
ks, rng, boot = list(groups), random.Random(0), []
for _ in range(1000):
    boot.append(score(conf, [r for k in rng.choices(ks, k=len(ks)) for r in groups[k]])[0])
boot.sort()
img = [(bool(g), any(c >= conf for c, _ in q)) for _, g, q in data]
itp = sum(g and q for g, q in img); iw = sum(g != q for g, q in img)
print(f"{a.split}: images={len(data)} gt={tp+fn} conf={conf:.2f} P={P:.4f} R={R:.4f} F1={F:.4f} "
      f"95%CI=[{boot[25]:.4f},{boot[975]:.4f}] tp={tp} fp={fp} fn={fn} imageF1={2*itp/(2*itp+iw):.4f}")
for kind in sorted({meta[n]["kind"] for n in per}):
    rows = [per[n] for n in per if meta[n]["kind"] == kind]
    t, x, m = (sum(c) for c in zip(*rows))
    print(f"  {kind}: F1={f"{2*t/(2*t+x+m):.3f}" if t + m else "n/a"} tp={t} fp={x} images={len(rows)} images_with_fp={sum(x > 0 for _, x, _ in rows)} fn={sum(m for *_, m in rows)}")
dragons = [(n, d) for n in per for d in meta[n].get("nailong", [])]
if dragons:   # hard set: how many 奶龙 were called 奶蛙 (a false box covering the 奶龙)
    found = {n: [b for c, b in q if c >= conf and not any(iou(b, g) >= 0.5 for g in gt)] for n, gt, q in data}
    hit = sum(any(iou(b, d) >= 0.5 for b in found[n]) for n, d in dragons)
    print(f"  奶龙 called 奶蛙: {hit} of {len(dragons)}")
animals = defaultdict(lambda: [0, 0])
for n in per:
    if "animal" in meta[n]: animals[meta[n]["animal"]][0] += per[n][1] > 0; animals[meta[n]["animal"]][1] += 1
if animals:
    print("  images with a false box:", ", ".join(f"{k} {x}/{t}" for k, (x, t) in sorted(animals.items(), key=lambda i: -i[1][0]) if x))
if a.errors:
    json.dump([dict(name=n, gt=g, pred=[(c, b) for c, b in q if c >= conf], tfm=per[n]) for n, g, q in data if per[n][1] or per[n][2]], open(a.errors, "w"))
