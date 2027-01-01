"""Does a picture contain 奶蛙, and where? The light version of gallery_check.py, for a plain processor without PyTorch.

usage: student_detect.py check PICTURE_OR_FOLDER...    answers yes, no or unsure for each picture; saves nothing

From Python: Checker().check(path) returns the same as gallery_check.Checker: {"answer", "score", "boxes", "frame", "note"}.
Checker().check_and_save(path) also puts the picture on the review list of gallery_check.py.
The settings are in model/student/detect.json, the model in model/student/detect.onnx.
"""
import hashlib, json, sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import gallery_check
from student_core import MODELS, file_of, net, open_picture, pictures, pixels, run, sigmoid

STEPS = 8, 16, 32       # the model looks at the picture in three grids with these distances, in pixels
MOST = 1000             # boxes per picture
seen, REMEMBER = OrderedDict(), 16      # the last answers: several programs ask about the same picture, and only the first one has to wait
cv2.setNumThreads(1)


def letterbox(im, size, square=False):
    """The picture with its long side made `size`, on grey. Not square: only as much grey as needed for a multiple of 32, which is faster.
    Returns the network's input, the size of the picture in it and its left upper corner."""
    h, w = im.shape[:2]; r = min(size / h, size / w); nw, nh = max(round(w * r), 1), max(round(h * r), 1); dw, dh = size - nw, size - nh
    if not square: dw, dh = dw % 32, dh % 32
    if (w, h) != (nw, nh): im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    x, y = round(dw / 2 - .1), round(dh / 2 - .1); out = np.full((nh + dh, nw + dw, 3), 114, np.uint8); out[y:y + nh, x:x + nw] = im
    return out.transpose(2, 0, 1)[None], (nw, nh), (x, y)


def decode(edges, logits, h, w, conf):
    """The network's answer as boxes x0 y0 x1 y1 in its own pixels, with scores. edges: how far each side is from the grid point, as 16 votes."""
    score = sigmoid(logits.astype(np.float32)); k = np.flatnonzero(score > conf)
    at = np.concatenate([np.stack([*np.meshgrid(np.arange(w // s) + .5, np.arange(h // s) + .5), np.full((h // s, w // s), s)], -1).reshape(-1, 3) for s in STEPS])[k].astype(np.float32)
    p = edges[:, k].reshape(4, 16, -1).astype(np.float32); p = np.exp(p - p.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); d = np.einsum("abc,b->ca", p, np.arange(16, dtype=np.float32))
    return np.concatenate([at[:, :2] - d[:, :2], at[:, :2] + d[:, 2:]], 1) * at[:, 2:], score[k]


def mirror(v, h, w):
    """The network's answer for a mirrored picture, turned back: every grid row from right to left."""
    k = np.cumsum([0, *((h // s) * (w // s) for s in STEPS)]); return np.concatenate([v[..., a:b].reshape(*v.shape[:-1], h // s, w // s)[..., ::-1].reshape(*v.shape[:-1], b - a) for s, a, b in zip(STEPS, k, k[1:])], -1)


def suppress(boxes, score, iou):
    """Keeps the surest box of each group of boxes that overlap by more than `iou`. Returns the positions, surest first."""
    order = np.argsort(-score, kind="stable"); b = boxes[order]; area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]); left = np.arange(len(b)); keep = []
    while len(left) and len(keep) < MOST:
        i, left = left[0], left[1:]; keep.append(i)
        both = (np.minimum(b[i, 2:], b[left, 2:]) - np.maximum(b[i, :2], b[left, :2])).clip(0).prod(1); left = left[~(both / np.maximum(area[i] + area[left] - both, 1e-9) > iou)]
    return order[keep]


class Checker(gallery_check.Checker):
    keeps = True        # check() knows keep, which that of gallery_check does not

    def __init__(self, config=MODELS / "detect.json"):
        """config: a .json file, or a dict. "file" is a name in model/student or the path of an .onnx file."""
        self.config = c = config if isinstance(config, dict) else json.load(open(config)); self.file, self.size, self.square, self.flip = c["file"], c["size"], c.get("square", False), c.get("flip", False); net(self.file)
        self.made = file_of(self.file).stat().st_mtime_ns      # answers of an older file with the same name do not count

    def find(self, im, conf=.01, iou=.5):
        """All boxes in an RGB picture (numpy), surest first: x0 y0 x1 y1 in its pixels, and the confidence."""
        x, (nw, nh), at = letterbox(im, self.size, self.square); x = np.ascontiguousarray(x); h, w = im.shape[:2]; key = hashlib.sha1(x).digest(), x.shape, h, w, conf, iou, str(self.file), self.made, self.flip
        if key in seen: seen.move_to_end(key); return seen[key].copy()
        edges, logits = run(self.file, x)
        if self.flip:       # looks at the mirrored picture too and takes the middle; there left is right
            e, z = (mirror(v, *x.shape[2:]) for v in run(self.file, np.ascontiguousarray(x[..., ::-1]))); edges = (edges + e.reshape(1, 4, 16, -1)[:, [2, 1, 0, 3]].reshape(edges.shape)) / 2; logits = (logits + z) / 2
        b, s = decode(edges[0], logits[0, 0], *x.shape[2:], conf); k = suppress(b, s, iou)
        b = (b[k] - np.tile(at, 2)) / np.tile([nw / w, nh / h], 2); seen[key] = b = np.concatenate([b.clip(0, [w, h, w, h]), s[k, None]], 1)
        while len(seen) > REMEMBER: seen.popitem(last=False)
        return b.copy()

    def check(self, path, keep=None):
        """The surest of up to 8 moments of an animation counts. A picture that cannot be opened is unsure. path: a file, or a PIL picture in RGB.
        keep: a list that gets the picture at that moment, for programs that want to look at it too and do not have to open it again."""
        score, frame, found = -1., 0, None
        try:
            for i in [0] if isinstance(path, Image.Image) else gallery_check.frames(path):
                im = path if isinstance(path, Image.Image) else open_picture(path, i); w, h = im.size; b = self.find(pixels(im)); c = float(b[0, 4]) if len(b) else 0.
                if c > score:
                    score, frame, found = c, i, b / [w, h, w, h, 1]
                    if keep is not None: keep[:] = [im]
        except Exception as e: return dict(answer="unsure", score=None, boxes=[], frame=0, note=f"could not open: {type(e).__name__}")
        low, high = self.config["low"], self.config["high"]
        return dict(answer=gallery_check.answer(score, low, high), score=round(score, 4), boxes=[[*(round(float(v), 4) for v in b[:4]), round(float(b[4]), 3)] for b in found if b[4] >= low], frame=frame, note="")


if __name__ == "__main__":
    if sys.argv[1:2] != ["check"] or len(sys.argv) < 3: sys.exit(__doc__)
    checker, n = Checker(), dict(yes=0, no=0, unsure=0)
    for p in map(Path, sys.argv[2:]):
        if not p.exists(): sys.exit(f"not found: {p}")
        for f in pictures(p):
            r = checker.check(f); n[r["answer"]] += 1; print(f"{r['answer']:<7}{'  -  ' if r['score'] is None else format(r['score'], '.3f')}  {len(r['boxes'])} boxes  {f}{'  ' + r['note'] if r['note'] else ''}")
    print(f"\n{sum(n.values())} pictures: {n['yes']} yes, {n['no']} no, {n['unsure']} for a person to decide")
