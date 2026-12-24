"""Yes/no score: does an image contain 奶蛙? (highest box confidence >= threshold)

usage: gallery_score.py WEIGHTS NORMAL GALLERY ANIMALS val             picks the threshold on all val pictures together
       gallery_score.py WEIGHTS NORMAL GALLERY ANIMALS test --conf C
"""
import argparse, json
from pathlib import Path
from ultralytics import YOLO

p = argparse.ArgumentParser()
for k in ("weights", "normal", "gallery", "animals", "split"): p.add_argument(k)
p.add_argument("--conf", type=float); p.add_argument("--errors")
a = p.parse_args()
if a.split == "test" and a.conf is None: p.error("test needs --conf chosen on val")
model, rows = YOLO(a.weights), []
for name, root in (("normal", a.normal), ("upload-like", a.gallery), ("animals", a.animals)):
    root = Path(root); meta = json.load(open(root / "meta.json"))
    for f in sorted((root / "images" / a.split).glob("*.jpg")):
        m = meta[f.name]
        if name == "animals" and m["kind"] != "animal_only": continue
        l = (root / "labels" / a.split / f.name).with_suffix(".txt")
        yes = m["has"] == "naiwa" if "has" in m else bool(l.read_text().strip())
        c = model.predict(f, conf=0.01, imgsz=640, verbose=False)[0].boxes.conf
        rows.append((name, m["kind"] if name != "animals" else "animal photo", m.get("has", ""), yes, float(c.max()) if len(c) else 0.0, f.name))


def f1(rs, t):
    tp = sum(y and c >= t for *_, y, c, _ in rs); fp = sum(not y and c >= t for *_, y, c, _ in rs); fn = sum(y and c < t for *_, y, c, _ in rs)
    return 2*tp / max(2*tp+fp+fn, 1), tp, fp, fn


t = a.conf if a.conf is not None else max((i/100 for i in range(5, 96)), key=lambda t: (f1(rows, t)[0], -abs(t-.5)))
def show(k, rs):
    F, tp, fp, fn = f1(rs, t); n = sum(not r[3] for r in rs)
    print(f"  {k}: F1={f'{F:.3f}' if tp+fn else 'n/a'} found {tp}/{tp+fn} wrongly accepted {fp}/{n}")
F = f1(rows, t); print(f"{a.split} yes/no: images={len(rows)} threshold={t:.2f} F1={F[0]:.4f} tp={F[1]} fp={F[2]} fn={F[3]}")
for n in ("normal", "upload-like", "animals"): show(n, [r for r in rows if r[0] == n])
for k in sorted({r[1] for r in rows if r[0] == "upload-like"}): show("  " + k, [r for r in rows if r[0] == "upload-like" and r[1] == k])
show("  upload-like 奶龙 pictures", [r for r in rows if r[0] == "upload-like" and r[2] == "nailong"])
if a.errors: json.dump([dict(set=r[0], kind=r[1], name=r[5], yes=r[3], conf=round(r[4], 3)) for r in rows if r[3] != (r[4] >= t)], open(a.errors, "w"), indent=0)
