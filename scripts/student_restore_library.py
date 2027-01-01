"""Find a larger original of a small picture in your own collection, so that restoring can use real detail instead of inventing it. The light version of restore_library.py, without PyTorch.

usage: student_restore_library.py index FOLDER [FOLDER ...]      look at every picture once; run it again after adding pictures
student_restore.py then uses the index (review/student_restore_library.npz) by itself. It is another file than the one of restore_library.py, because the vectors differ.
"""
import hashlib, os, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from student_core import MODELS, THREADS, net, square, unit

INDEX = Path(__file__).parent.parent / "review" / "student_restore_library.npz"
KINDS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}  # no GIF: its colours are too coarse to copy from
SURE = .85   # likeness of the outlines. In our collection the right pictures scored .85 and more, all others less than .5
LARGER = 1.4  # an original must be at least this much larger


def tools():
    """The only place that knows the other student models. Returns (boxes, vectors, version): boxes(array) gives rows x0 y0 x1 y1 confidence in pixels,
    vectors(arrays) one vector per cut-out 奶蛙, and vectors of different versions cannot be compared. Raises FileNotFoundError without the models."""
    from student_detect import Checker
    look, boxes = MODELS / "look.onnx", Checker().find
    if not look.exists(): raise FileNotFoundError(f"{look} is missing")

    def vectors(parts):  # the network takes a whole picture and the part with 奶蛙; only the second one counts for this answer
        s = net("look"); x = [np.stack([square(Image.fromarray(p))] * 2) for p in parts]; return [s.run(["crop"], {s.get_inputs()[0].name: v})[0] for v in x]
    return boxes, vectors, hashlib.sha256(look.read_bytes()).hexdigest()[:16]


def open_rgb(p): return ImageOps.exif_transpose(p if isinstance(p, Image.Image) else Image.open(p)).convert("RGB")
def grey(a, s): return cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (0, 0), s).astype(np.float32) / 255
def edges(g): return np.stack([cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)])


def place(small, box, big, big_box):
    """Finds the 奶蛙 of `small` in `big`. Returns (likeness of the outlines, big pixels per small pixel, 2 x 3 matrix from small to big pixels) or None."""
    H, W = small.shape[:2]; x0, y0, x1, y1 = (int(v) for v in box); y1 = int(y0 + (y1 - y0) * .78)  # captions are mostly at the bottom
    t = small[y0:y1, x0:x1]; B, C = big.shape[:2]
    if min(t.shape[:2]) < 24: return None
    k = 72 / max(t.shape[:2]); t = cv2.resize(t, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR); best = None
    e = int(.15 * B), int(.15 * C); wide = cv2.copyMakeBorder(big, e[0], e[0], e[1], e[1], cv2.BORDER_REPLICATE)
    base = max(big_box[2] - big_box[0], big_box[3] - big_box[1]) / max(x1 - x0, box[3] - box[1])
    for r in base * np.exp(np.linspace(-.55, .55, 23)):  # try sizes, because one of the two may be cropped
        s = cv2.resize(wide, None, fx=k / r, fy=k / r, interpolation=cv2.INTER_AREA)
        if s.shape[0] <= t.shape[0] or s.shape[1] <= t.shape[1]: continue
        _, v, _, p = cv2.minMaxLoc(cv2.matchTemplate(s, t, cv2.TM_CCOEFF_NORMED))
        if best is None or v > best[0]: best = v, r, p[0] * r / k - e[1], p[1] * r / k - e[0]
    if best is None or best[0] < .8 or best[1] < LARGER * .9: return None
    _, r, px, py = best; q = min(1, 360 / max(H, W)); shrink = lambda a, f: cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    a, b = shrink(small, q), shrink(big, q / r); fx, fy = b.shape[1] / C, b.shape[0] / B
    u0, v0, u1, v1 = (int(v * q) for v in (x0, y0, x1, y1)); a = a[v0:v1, u0:u1]; m = np.float32([[1, 0, px * fx], [0, 1, py * fy]])
    try: _, m = cv2.findTransformECC(grey(a, 1.5), grey(b, 1.5), m, cv2.MOTION_AFFINE, (3, 120, 1e-6), None, 3)
    except cv2.error: return None
    w = cv2.warpAffine(b, m, a.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    g, h = edges(grey(w, 1)), edges(grey(a, 1)); like = float((g * h).sum() / np.sqrt((g * g).sum() * (h * h).sum() + 1e-9))
    m = m.astype(np.float64); m[:, 2] -= m[:, :2] @ [u0, v0]; m[:, :2] *= q; m = np.diag([1 / fx, 1 / fy]) @ m
    return like, float(np.sqrt(abs(np.linalg.det(m[:, :2])))), m


def grain(a, box):
    """How speckled the middle of the 奶蛙 is."""
    x0, y0, x1, y1 = (int(v) for v in box); x, y = (x1 - x0) // 5, (y1 - y0) // 6; g = cv2.cvtColor(a[y0 + y:y1 - y, x0 + x:x1 - x], cv2.COLOR_RGB2GRAY).astype(np.float32)
    return float(np.median(np.abs(g - cv2.GaussianBlur(g, (0, 0), 1.5))))


class Library:
    def __init__(self, index=INDEX, find=None):
        """find: other finders than tools(), see there."""
        self.boxes_of, self.vectors_of, self.version = find or tools(); self.path = Path(index); self.names, self.boxes, self.stamps, self.vectors = [], [], [], None
        if self.path.exists():
            with np.load(self.path) as z:
                if str(z["version"]) == self.version: self.names, self.stamps, self.boxes, self.vectors = z["names"].tolist(), z["stamps"].tolist(), z["boxes"].tolist(), z["vectors"]
                else: print(f"{self.path.name} was made with another model: make it again with student_restore_library.py index FOLDER", file=sys.stderr)

    def look(self, im):
        """The box of the largest 奶蛙, and what is in it as two vectors: as it is, and mirrored. None without 奶蛙."""
        a = np.asarray(im); b = self.boxes_of(a); b = b[b[:, 4] >= .3] if len(b) else b
        if not len(b): return None
        b = b[((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax(), :4].tolist(); x0, y0, x1, y1 = (int(v) for v in b); a = np.ascontiguousarray(a[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)])
        return b, unit(np.asarray(self.vectors_of([a, np.ascontiguousarray(a[:, ::-1])]), np.float32).reshape(2, -1))

    def index(self, folders):
        files = sorted(f.resolve() for d in folders for f in Path(d).rglob("*") if f.suffix.lower() in KINDS); old = {n: i for i, n in enumerate(self.names)}; rows = []
        for n, f in enumerate(files):
            s = f.stat().st_mtime; i = old.get(str(f))
            if i is not None and self.stamps[i] == s: rows.append((str(f), s, self.boxes[i], self.vectors[i])); continue
            try: r = self.look(open_rgb(f))
            except OSError: continue
            if r: rows.append((str(f), s, *r))
            if n % 200 == 199: print(f"{n + 1} of {len(files)}", flush=True)
        if not rows: sys.exit("no picture with 奶蛙 found")
        self.names, self.stamps, self.boxes = ([r[k] for r in rows] for k in range(3)); self.vectors = np.stack([r[3] for r in rows])
        self.path.parent.mkdir(parents=True, exist_ok=True); np.savez(self.path, names=np.array(self.names), stamps=np.array(self.stamps), boxes=np.array(self.boxes), vectors=self.vectors, version=self.version)
        print(f"{len(rows)} pictures with 奶蛙 in {self.path}")

    def find(self, im, skip=None, tries=16):
        """The best larger original of `im` as (path, mirrored, scale, matrix, likeness), or None. skip: a path to leave out."""
        r = self.look(im) if self.names else None
        if r is None: return None
        box, v = r; s = self.vectors[:, 0] @ v.T; order = s.max(1).argsort()[::-1][:tries]; small = np.array(im)

        def test(i):
            if not os.path.exists(self.names[i]) or skip and os.path.samefile(self.names[i], skip): return None
            big = np.array(open_rgb(self.names[i])); b = self.boxes[i]; flip = bool(s[i, 1] > s[i, 0])
            if flip: big = big[:, ::-1].copy(); b = [big.shape[1] - b[2], b[1], big.shape[1] - b[0], b[3]]
            p = place(small, box, big, b)
            if not p or p[0] < SURE or p[1] < LARGER: return None
            low = cv2.warpAffine(cv2.GaussianBlur(big, (0, 0), .5 * p[1]), p[2], small.shape[1::-1], flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
            if grain(low, box) > 1.6 * grain(small, box) + .05: return None  # speckled; good originals reached 1.1 times, speckled ones 2.5 and more
            return p[1], self.names[i], flip, p[1], p[2], p[0]
        with ThreadPoolExecutor(THREADS) as pool: found = [f for f in pool.map(test, order) if f]
        return max(found, key=lambda f: f[0])[1:] if found else None


def blend(small, plain, big, matrix):
    """Puts the real detail of `big` into `plain`, the restored picture, wherever both show the same.

    small, plain, big: RGB arrays, 0..1. small is the picture without watermark, plain the same enlarged. matrix: from small to big pixels.
    Returns the new picture and how much of it is real (0..1 per pixel)."""
    h, w = small.shape[:2]; H, W = plain.shape[:2]; k = W / w, H / h; m = np.asarray(matrix, np.float64)
    flags = cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP; s = np.sqrt(abs(np.linalg.det(m[:, :2])))
    low = cv2.warpAffine(cv2.GaussianBlur(big, (0, 0), max(.5 * s, .3)), m, (w, h), flags=flags, borderMode=cv2.BORDER_REPLICATE)
    inside = cv2.warpAffine(np.ones(big.shape[:2], np.float32), m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP); inside = cv2.erode(inside, np.ones((5, 5)), borderValue=1) > .99
    soft = lambda a, r=1.2: cv2.GaussianBlur(a, (0, 0), r); a, b = soft(small), soft(low); ok = inside.copy()
    for _ in range(6):  # one colour change for the whole picture, learned only where both agree
        if ok.sum() < 200: return plain, np.zeros((H, W), np.float32)
        x = np.c_[b[ok], np.ones(ok.sum())]; c = np.linalg.solve(x.T @ x + np.diag([3, 3, 3, .01]), x.T @ a[ok] + np.vstack([3 * np.eye(3), np.zeros(3)]))
        d = a - (b @ c[:3] + c[3]); off = np.maximum(np.abs(d @ [.3, .59, .11]) * 1.6, np.abs(soft(d, 3)).max(2)); ok = inside & (off < .09)
    bad = (off > .13).astype(np.uint8); n, lab, stat, _ = cv2.connectedComponentsWithStats(cv2.dilate(bad, np.ones((3, 3))))
    keep = np.isin(lab, [i for i in range(1, n) if stat[i, 4] > .004 * h * w])  # small differences are damage of the small picture, large ones are captions
    keep = cv2.dilate((keep | ~inside).astype(np.uint8), np.ones((5, 5))); real = 1 - cv2.GaussianBlur(cv2.resize(keep.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR), (0, 0), .7 * k[0])
    to = m @ np.array([[1 / k[0], 0, .5 / k[0] - .5], [0, 1 / k[1], .5 / k[1] - .5], [0, 0, 1]])
    big = cv2.warpAffine(big, to, (W, H), flags=flags, borderMode=cv2.BORDER_REPLICATE); real = np.clip(real, 0, 1)[..., None]
    if real.mean() > .6 and np.abs(b[ok] @ c[:3] + c[3] - b[ok]).mean(0).max() < .07 and np.linalg.cond(c[:3]) < 2.5: plain = np.stack([np.clip((plain[..., i] - np.float32((f := np.polyfit(b[ok][:, i], a[ok][:, i], 1))[1])) / np.float32(max(f[0], .5)), 0, 1) for i in range(3)], -1)  # a slight tint is damage: back to the colours of the original
    else: big = big @ c[:3].astype(np.float32) + c[3].astype(np.float32)  # recoloured on purpose, such as a green 奶蛙: follow the small picture
    return (plain * (1 - real) + np.clip(big, 0, 1) * real).astype(np.float32), real[..., 0]


if __name__ == "__main__":
    if sys.argv[1:2] == ["index"] and len(sys.argv) > 2:
        try: library = Library()
        except FileNotFoundError as e: sys.exit(f"the models for pictures with 奶蛙 are needed: {e}")
        library.index(sys.argv[2:])
    else: print(__doc__)
