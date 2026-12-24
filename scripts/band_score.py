"""Score the yes / no / unsure answers of gallery_check.py on labelled pictures, with the limits in model/gallery.json.

usage: band_score.py NORMAL GALLERY ANIMALS HARD val|test [OUT.json]
A picture handed to a person counts as neither right nor wrong; how many are handed over is reported next to the mistakes.
"""
import json, sys
from pathlib import Path
from gallery_check import CONFIG, Checker

split, checker, rows = sys.argv[5], Checker(), []
for name, root in zip(("normal", "upload-like", "animals", "hard"), map(Path, sys.argv[1:5])):
    meta = json.load(open(root / "meta.json"))
    for f in sorted((root / "images" / split).glob("*.jpg")):
        m = meta.get(f.name, {})
        if name == "animals" and m["kind"] != "animal_only": continue
        yes = m["has"] == "naiwa" if "has" in m else bool((root / "labels" / split / f.name).with_suffix(".txt").read_text().strip())
        r = checker.check(f); rows.append(dict(set=name, kind=m.get("kind"), name=f.name, yes=yes, answer=r["answer"], score=r["score"]))


def show(k, rs):
    n, pos = len(rs), sum(r["yes"] for r in rs); u = [r for r in rs if r["answer"] == "unsure"]
    tp, fp = (sum(r["answer"] == "yes" and r["yes"] == v for r in rs) for v in (True, False)); fn = sum(r["answer"] == "no" and r["yes"] for r in rs)
    f = lambda a, b, c: f"{2*a/(2*a+b+c):.3f}" if a+b+c else "n/a"
    a = sum(r["yes"] for r in u)
    print(f"{k}: {n} pictures ({pos} with 奶蛙) | to a person {len(u)} ({len(u)/n:.1%}) | wrongly accepted {fp} | wrongly refused {fn} | F1 of automatic answers {f(tp, fp, fn)} | F1 if the person is always right {f(tp+a, fp, fn)}")


print(split, "limits", CONFIG["low"], CONFIG["high"])
show("all but hard", [r for r in rows if r["set"] != "hard"])
for n in ("normal", "upload-like", "animals", "hard"): show("  " + n, [r for r in rows if r["set"] == n])
if len(sys.argv) > 6: json.dump(rows, open(sys.argv[6], "w"), ensure_ascii=False, indent=0)
