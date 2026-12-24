"""Copy DATASET to NEW and add EXTRA's train pictures (weight 1). usage: merge_train.py DATASET EXTRA NEW"""
import json, shutil, sys
from pathlib import Path

old, extra, new = map(Path, sys.argv[1:4])
if new.exists(): sys.exit(f"{new} already exists")
shutil.copytree(old, new, ignore=shutil.ignore_patterns("*.cache"))
meta, add = json.load(open(new / "meta.json")), json.load(open(extra / "meta.json"))
held = {n for n, m in meta.items() if m["split"] != "train"}
for n, m in add.items():
    assert m["split"] == "train" and m["src"] not in held and n not in meta, n
    shutil.copy(extra / "images/train" / n, new / "images/train" / n)
    shutil.copy((extra / "labels/train" / n).with_suffix(".txt"), new / "labels/train")
    meta[n] = dict(kind="synth", group=n, src="upload", split="train")
json.dump(meta, open(new / "meta.json", "w"))
rows = (old / "train.txt").read_text().replace(str(old.resolve()) + "/", str(new.resolve()) + "/").split("\n")
rows += [str((new / "images/train" / n).resolve()) for n in add]
(new / "train.txt").write_text("\n".join(rows))
y = (new / "data.yaml").read_text().replace(str(old.resolve()), str(new.resolve())); (new / "data.yaml").write_text(y)
print("train entries", len(rows), "missing files", sum(not Path(r).exists() for r in rows))
