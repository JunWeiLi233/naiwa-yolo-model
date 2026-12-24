"""Turn reviewed labels into a YOLO dataset. Near-duplicate groups never cross splits.

usage: build_dataset.py WORKDIR OUTDIR
WORKDIR holds pool.json, rev_frozen.json, pool/ and ../lab/*.json.
"""
import json, random, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

work, out = Path(sys.argv[1]), Path(sys.argv[2])
pool = {r["name"]: r for r in json.load(open(work / "pool.json"))}
rev = json.load(open(work / "rev_frozen.json"))
answers = {}
for f in sorted((work.parent / "lab").glob("*.json")):
    answers.update(json.load(open(f)))
missing = [i for i in range(len(rev)) if str(i) not in answers]
assert not missing, f"unlabelled ids: {missing[:20]}"

items, tally = [], Counter()
for i, r in enumerate(rev):
    a, (w, h) = answers[str(i)], r["size"]
    if a == "skip":
        tally["skip"] += 1
        continue
    boxes = []
    for b in [] if isinstance(a, str) else a:
        b = [b] if isinstance(b, int) else b
        x1, y1, x2, y2 = (
            [r["boxes"][b[0]][k] / (w, h)[k % 2] for k in range(4)] if len(b) == 1 else b
        )
        x1, y1, x2, y2 = (min(max(v, 0), 1) for v in (x1, y1, x2, y2))
        assert x2 - x1 > 0.005 and y2 - y1 > 0.005, (i, b)
        boxes.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    kind = "naiwa" if boxes else ("nailong" if a == "nailong" else "other")
    tally[kind] += 1
    items.append((r["name"], pool[r["name"]]["group"], kind, boxes, r["src"]))

rng = random.Random(0)
seen, extra = Counter(), {"whxnl": [], "bqb": []}
names = sorted(pool)
rng.shuffle(names)
for n in names:
    r = pool[n]
    if r["src"] in extra and seen[r["group"]] < 4:
        seen[r["group"]] += 1
        extra[r["src"]].append((n, r["group"], "nailong" if r["src"] == "whxnl" else "other", [], r["src"]))
items += extra["whxnl"] + extra["bqb"][:500]

groups = defaultdict(list)
for it in items:
    groups[it[1]].append(it)
strata = defaultdict(list)
for g, its in groups.items():
    lead = Counter(("user" if i[4] == "local" else "web") + "-" + i[2] for i in its).most_common(1)[0][0]
    strata[lead].append(g)
if out.exists():
    shutil.rmtree(out)
split_of, stats = {}, Counter()
for lead, gs in sorted(strata.items()):
    gs.sort()
    rng.shuffle(gs)
    for k, g in enumerate(gs):
        split_of[g] = "test" if k < 0.2 * len(gs) else "val" if k < 0.35 * len(gs) else "train"
for n, g, kind, boxes, src in items:
    s = split_of[g]
    for sub in ("images", "labels"):
        (out / sub / s).mkdir(parents=True, exist_ok=True)
    shutil.copy(work / "pool" / n, out / "images" / s / n)
    (out / "labels" / s / n).with_suffix(".txt").write_text(
        "".join("0 " + " ".join(f"{v:.6f}" for v in b) + "\n" for b in boxes)
    )
    stats[s, kind] += 1
    stats[s, "boxes"] += len(boxes)
(out / "data.yaml").write_text(
    f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: naiwa\n"
)
json.dump({n: {"kind": k, "group": g, "src": s, "split": split_of[g]} for n, g, k, _, s in items}, open(out / "meta.json", "w"))
print("review:", dict(tally))
for s in ("train", "val", "test"):
    print(s, {k: v for (a, k), v in sorted(stats.items()) if a == s})
