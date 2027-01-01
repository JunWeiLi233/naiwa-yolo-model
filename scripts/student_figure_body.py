"""For student_figure.py: what to do when the picture shows only a part of 奶蛙. Follows splat_solid.py without its editor: the lower body of a real 奶蛙 (model/splat_body.png) goes under the part that the picture shows, in its colours.

This works for a 奶蛙 without clothes whose lower part is missing. Clothes, a missing side and a missing head cannot be made up this way: then the figure ends where the picture ends, and the program says so."""
import cv2
import numpy as np
from PIL import Image

from student_core import ROOT

BODY = ROOT / "model" / "splat_body.png"      # a whole 奶蛙 without arms
CUT, LOW = .3, .21                             # from how much of its width on the edge of the picture it counts as cut off, and at the bottom, where legs are narrow
CROSS = np.uint8([[0, 1, 0], [1, 1, 1], [0, 1, 0]])


def box(a): y, x = (np.flatnonzero(a.any(i)) for i in (1, 0)); return x.min(), y.min(), x.max() + 1, y.max() + 1


def blur(v, s): k = 2 * int(4 * s + .5) + 1; return cv2.GaussianBlur(np.asarray(v, np.float32), (k, k), s, borderType=cv2.BORDER_REFLECT)


def lab(c):
    """Colours (0..1) as light, green-red and blue-yellow."""
    c = np.clip(c, 0, 1); x = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92) @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / np.array([.9505, 1, 1.089]); f = np.where(x > .008856, np.cbrt(x), 7.787 * x + 16 / 116); return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def from_lab(c):
    y = (c[..., 0] + 16) / 116; f = np.stack([y + c[..., 1] / 500, y, y - c[..., 2] / 200], -1); x = np.where(f > .206893, f ** 3, (f - 16 / 116) / 7.787) * np.array([.9505, 1, 1.089]); c = x @ np.linalg.inv(np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]])); return np.where(c > .0031308, 1.055 * np.clip(c, 1e-9, None) ** (1 / 2.4) - .055, 12.92 * c)


def yellow(p): turn = np.arctan2(p[..., 2], p[..., 1]); return (turn > .8) & (turn < 1.95) & (np.hypot(p[..., 1], p[..., 2]) > 10)


def cut(rgba):
    """At which sides the picture cuts the subject off, and how wide the cut is there."""
    a = np.asarray(rgba)[..., 3] > 127; k = max(2, round(.006 * max(a.shape))); x0, y0, x1, y1 = box(a); wide, high = x1 - x0, y1 - y0; low = a[-k:].any(0).sum(); legs = low > .12 * wide and low > .9 * a[max(0, len(a) - k - round(.05 * high))].sum()
    return {s: float(v) for s, v, least in (("bottom", max(low / wide, straight(a)), .12 if legs else LOW), ("top", a[:k].any(0).sum() / wide, CUT), ("left", a[:, :k].any(1).sum() / high, CUT), ("right", a[:, -k:].any(1).sum() / high, CUT)) if v > least}


def straight(a):
    """How wide the subject ends in a straight line at the bottom, or 0. Such a line is a cut too, when the photo stands in a frame or somebody stands behind a table."""
    x0, y0, x1, y1 = box(a); a = a[y0:y1, x0:x1]; h, w = a.shape; longest = lambda v: max((len(k) for k in "".join("x" if q else " " for q in v).split()), default=0); line = longest(h - 1 - np.argmax(a[::-1], 0) >= h - 1 - max(2, .018 * h)); return line / w if line > .6 * w and line > .9 * longest(a[round(.94 * h)]) else 0


def headless(rgba, sides, size=400):
    """Is the head outside the picture? Then the top is cut off, and in the upper part of the figure nothing is dark: neither eyes nor a mouth."""
    if "top" not in sides: return False
    im = rgba.crop(box(np.asarray(rgba)[..., 3] > 127)); k = size / max(im.size); a = np.asarray(im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)) / 255; m = cv2.erode(np.pad(a[..., 3] > .9, ((20, 0), (0, 0)), mode="edge").astype(np.uint8), CROSS, iterations=6, borderType=cv2.BORDER_CONSTANT, borderValue=0)[20:] > 0; m[int(.6 * len(m)):] = False
    light = lab(a[..., :3])[..., 0]; mean = lambda v: cv2.blur(v.astype(np.float64), (41, 41), borderType=cv2.BORDER_REFLECT); around = mean(light * m) / (mean(m) + 1e-6); n, _, much, _ = cv2.connectedComponentsWithStats(((light < .62 * around) & m).astype(np.uint8), connectivity=4); return bool(much[1:, 4].max(initial=0) < 150)


def dressed(part, high=.05):
    """Whether it wears clothes where the picture cuts it off: they go on below, so there it must not get a bare body."""
    a = np.asarray(part); m = a[..., 3] > 127; y0, y1 = box(m)[1::2]; look = lambda k: lab(a[k][m[k]][:, :3] / 255.); low, top = look(slice(y1 - max(3, round(high * (y1 - y0))), y1 - 1)), look(slice(y0, y0 + round(.6 * (y1 - y0)))); own = yellow(low)
    if yellow(top).mean() < .15:  # a green, blue or white one
        _, i, n = np.unique((top // [20, 8, 8]).astype(int), axis=0, return_inverse=True, return_counts=True); most = np.median(top[i.ravel() == n.argmax()], 0); own = (np.linalg.norm((low - most)[:, 1:], axis=1) < 15) & (np.abs(low[:, 0] - most[0]) < 40) | (low[:, 0] > 65) & (np.hypot(low[:, 1], low[:, 2]) < 20)
    return float((~own | (low[:, 0] < 30)).mean()) > .12      # and a black coat is no skin


def matching(front, back, kinds=10, near=30):
    """The picture `back` in the colours of `front`: each kind of colour moves to the nearest kind that the front has. The large ones pull more."""
    r = np.random.default_rng(0); a, b = (np.asarray(i).astype(float) / 255 for i in (front, back)); W = np.array([.35, 1, 1])
    def split(x):
        p = x[x[..., 3] > .95][:, :3]; p = lab(p[r.choice(len(p), min(4000, len(p)), replace=False)]) * W; mid = p[:1]
        while len(mid) < kinds: mid = np.concatenate([mid, p[[((p[:, None] - mid[None]) ** 2).sum(-1).min(1).argmax()]]])
        for _ in range(20): q = ((p[:, None] - mid[None]) ** 2).sum(-1).argmin(1); mid = np.stack([p[q == j].mean(0) if (q == j).any() else mid[j] for j in range(kinds)])
        return mid, np.bincount(q, minlength=kinds) / len(p)
    (A, much), (B, _) = split(a), split(b); A, much = A[much > .004], much[much > .004]; look = lab(b[..., :3].reshape(-1, 3)); d = ((look[:, None] * W - B) ** 2).sum(-1); soft = np.exp(-(d - d.min(1, keepdims=True)) / 72); soft /= soft.sum(1, keepdims=True); move = np.zeros((kinds, 3))
    for j in range(kinds):
        close = np.linalg.norm(A - B[j], axis=1) - 8 * much ** .5 + 99 * (np.abs(A - B[j])[:, 0] > 25 * W[0]); k = close.argmin()
        if close[k] < 60 and np.linalg.norm(A[k] - B[j]) < near: move[j] = (A[k] - B[j]) / W * [.7, 1, 1]
    b[..., :3] = from_lab(look + soft @ move).clip(0, 1).reshape(b[..., :3].shape); return Image.fromarray((b * 255).round().astype("uint8"), "RGBA")


def ends(a):
    """The left and right end of the subject in every row, NaN where there is none."""
    has = a.any(1); l, r = a.argmax(1).astype(float), (a.shape[1] - a[:, ::-1].argmax(1)).astype(float); l[~has] = r[~has] = np.nan; return l, r


def under(im, side=900):
    """The picture with the lower body of a real 奶蛙 under it, or None where that does not fit. The two have the same width where they meet, and the outline of the one becomes that of the other slowly."""
    im = im.crop(box(np.asarray(im)[..., 3] > 127)); k = min(1, side / max(im.size)); im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS) if k < 1 else im; a = np.asarray(im)[..., 3] > 127; back = max(2, round(.03 * len(a))); L, R = ends(a[:len(a) - back]); tall = len(L); l, r = (float(np.nanmedian(v[-max(3, tall // 25):])) for v in (L, R)); wide = r - l
    body = Image.open(BODY); body = body.crop(box(np.asarray(body)[..., 3] > 127)); b = np.asarray(body)[..., 3] > 127; bl, br = ends(b); bw = br - bl; H = len(b)
    # how much of the body is above the cut: there, height and width of the picture are in the same proportion as on the real one. Never above the chest, or it gets two bellies, and never below the hips
    rows = np.arange(round(.3 * H), round(.74 * H)); at = int(rows[np.abs(np.log(rows / bw[rows] / (tall / wide))).argmin()]); size = wide / bw[at]
    last = a[max(0, tall - max(3, tall // 40)):tall, int(l):int(np.ceil(r))]
    if last.mean() < .93 or not .4 < (tall / wide) / (at / bw[at]) < 2.2: return None      # it stands on several legs or has a hole there, or is much wider or narrower than a body
    body = matching(im, body).resize((round(body.width * size), round(H * size)), Image.LANCZOS); b = np.asarray(body).astype(np.float32); cut_ = round(at * size); rest = b[cut_:]; shift = (l + r) / 2 - (bl[at] + br[at]) / 2 * size; half = lambda v: np.interp(np.arange(len(rest)) / size + at, np.arange(H), v) * size + shift
    left, right = min(0, int(np.floor(np.nanmin(half(bl)))) - 4), max(im.width, int(np.ceil(np.nanmax(half(br)))) + 4); W, x = right - left, np.arange(right - left, dtype=np.float32); f = np.zeros((tall + len(rest), W, 4), np.float32); f[:tall, -left:im.width - left] = np.asarray(im)[:tall]; full = f.copy()
    slope = [np.polyfit(np.arange(-n, 0), v[-n:], 1)[0] if np.isfinite(v[-n:]).all() else 0. for v in (L, R) for n in (max(4, tall // 12),)]; reach = max(8, round(.22 * H * size))      # the outline first goes on as it was
    tone = np.stack([np.interp(x, np.linspace(l - left, r - left, 60), blur(np.asarray(im)[tall - max(3, tall // 30):tall, :, c].mean(0, keepdims=True).repeat(5, 0), .02 * im.width)[2][np.linspace(l, r - 1, 60).round().astype(int).clip(0, im.width - 1)]) for c in range(3)], -1)
    for y in range(len(rest)):
        row = rest[y]; own = np.flatnonzero(row[:, 3] > 127)
        if not len(own): continue
        t = min(1., y / reach); t = t * t * (3 - 2 * t); lo, hi = own[0] + shift - left, own[-1] + 1 + shift - left; go = y * np.exp(-y / (.5 * reach)); A, B = (1 - t) * (l - left + np.clip(slope[0], -.6, .3) * go) + t * lo, (1 - t) * (r - left + np.clip(slope[1], -.3, .6) * go) + t * hi
        src = own[0] + (x + .5 - A) * (own[-1] + 1 - own[0]) / max(B - A, 1) - .5; full[tall + y] = np.stack([np.interp(src, np.arange(len(row)), row[:, c], 0, 0) for c in range(4)], -1)
        t = min(1., y / (.7 * reach)); t = t * t * (3 - 2 * t); full[tall + y, :, :3] = (1 - t) * tone + t * full[tall + y, :, :3]
    m = full[..., 3:] / 255; s = .012 * len(full); soft = blur(full[..., :3] * m, s) / np.maximum(blur(m, s), 1e-3)[..., None]; near = np.exp(-((np.arange(len(full)) - tall) / (1.6 * s)) ** 2)[:, None, None]; full[..., :3] = full[..., :3] * (1 - near) + soft * near; return Image.fromarray(full.round().clip(0, 255).astype(np.uint8), "RGBA")


def complete(im):
    """The cut-out picture (RGBA), with a lower body when that is what it needs, and what the visitor should know: (picture, remark)."""
    sides = cut(im)
    if headless(im, sides): raise ValueError("its head is outside of the picture, so the figure would not make sense")
    if not sides: return im, ""
    where = " and ".join(dict(bottom="below", top="above", left="on the left", right="on the right")[s] for s in sides)
    if "bottom" not in sides or not BODY.exists(): return im, f"the picture cuts 奶蛙 off {where}: the figure ends there"
    if dressed(im): return im, "the picture cuts 奶蛙 off below, and it wears clothes: the figure ends there. splat.py can invent the rest"
    new = under(im); return (new, "the picture cuts 奶蛙 off below: it got the lower body of a real one") if new else (im, "the picture cuts 奶蛙 off below: the figure ends there")
