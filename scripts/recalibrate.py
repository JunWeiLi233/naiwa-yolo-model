"""Recompute batch-norm statistics of an averaged model from training pictures. usage: recalibrate.py WEIGHTS DATASET OUT [PICTURES]"""
import random, sys
from pathlib import Path
import cv2, numpy as np, torch
from ultralytics.data.augment import LetterBox

src, D, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3]; n = int(sys.argv[4]) if len(sys.argv) > 4 else 1024
files = (D / "train.txt").read_text().split("\n"); random.Random(0).shuffle(files); files = files[:n]
c = torch.load(src, map_location="cpu", weights_only=False); m = (c.get("ema") or c["model"]).float().to("mps")
bns = [b for b in m.modules() if isinstance(b, torch.nn.BatchNorm2d)]
m.eval()
for b in bns: b.reset_running_stats(); b.momentum = None; b.train()   # momentum None = plain average over all batches
box = LetterBox((640, 640), auto=False)
with torch.no_grad():
    for i in range(0, len(files), 16):
        x = np.stack([box(image=cv2.imread(f)) for f in files[i:i+16]])[..., ::-1].transpose(0, 3, 1, 2)
        m(torch.from_numpy(np.ascontiguousarray(x)).to("mps").float() / 255)
for b in bns: b.momentum = .03
c["model"] = m.eval().cpu().half(); c["ema"] = None; torch.save(c, out); print("batch-norm layers", len(bns), "pictures", len(files))
