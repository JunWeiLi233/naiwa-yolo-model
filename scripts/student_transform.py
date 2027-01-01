"""Turn whatever is in a picture into 奶蛙 on any computer: a pig, a dog, a cup, a person. The small version of transform.py. Needs only onnxruntime, numpy, pillow and opencv-python.

usage: student_transform.py PICTURE_OR_FOLDER OUT [--what pig] [--fast]

--what  what the picture shows, in English ("pig", "man", "car", "teapot"), if the program guesses wrong
--fast  do not paint the head a second time close up: takes about 60% of the time, but small snouts and mouths get lost

From Python: Transform()("pig.jpg") gives a PIL picture, as large as the upload (at most 2048 pixels wide or high).
"""
import argparse, sys, time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).parent))
import student_core
from student_core import open_picture, pictures, run
from student_cut import SORT, SORTS, THINGS, around, find

YELLOW = np.array([243, 200, 84], np.float32)


def wider(mask, n):
    """The same as PIL's MaxFilter(n), but fast."""
    return Image.fromarray(cv2.dilate(np.asarray(mask), np.ones((n, n), np.uint8)))


# The parts that need no network are the same as in transform.py and transform_data.py, line by line, because the network learned from pictures made by those.

def forms(im, mask, grow=0, nose=None, smooth=.45):
    """The subject in grey with its true forms (legs, ears, snout, folds), but without colour, fur and spots. nose: a box that keeps its small dark parts, the nostrils."""
    if grow: mask = wider(mask, 2 * (grow // 2) + 1)
    x = np.asarray(im.convert("RGB")); m = np.asarray(mask, np.float32) / 255; inside = m > .5
    if inside.sum() < 50: return im, mask
    g = cv2.cvtColor(cv2.edgePreservingFilter(x, flags=1, sigma_s=30, sigma_r=smooth), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255; wide = float(inside.sum() ** .5) * .12; soft = lambda a: cv2.GaussianBlur(a, (0, 0), wide)
    g = np.log(g + .08) - .6 * np.log(soft(g * m) / np.maximum(soft(m), 1e-3) + .08); lo, hi = np.percentile(g[inside], [2, 98]); g = .25 + .6 * np.clip((g - lo) / max(hi - lo, .3), 0, 1)
    if nose is not None:
        x0, y0, x1, y1 = nose; d = x1 - x0; spot = np.zeros(g.shape, np.float32); cv2.ellipse(spot, (round((x0 + x1) / 2), round((y0 + y1) / 2)), (max(1, round(.5 * d)), max(1, round(.5 * (y1 - y0)))), 0, 0, 360, 1., -1); at = (spot > 0) & inside
        if at.sum() > 30: q = cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), max(.5, .02 * d)); lo, mid, hi = np.percentile(q[at], [2, 50, 98]); q = np.where(q < mid, .62 - .5 * (mid - q) / max(mid - lo, 45), .62 + .2 * (q - mid) / max(hi - mid, 45)); k = cv2.GaussianBlur(spot, (0, 0), max(1, .06 * d)); g = g * (1 - k) + np.clip(q, .1, .85) * k
    return Image.fromarray((np.asarray(im, np.float32) * (1 - m[..., None]) + 255 * g[..., None] * m[..., None]).round().astype(np.uint8)), mask


def paint_eyes(im, eyes, k=4, smile=None, shine=False):
    """奶蛙's eyes: black, with a green ring. Drawn large and made smaller, for smooth edges. smile: (x, y, width). shine: with a dark rim and a small light."""
    if not len(eyes): return im
    at = [(x, y, .6 * w) for x, y, w in eyes] + ([(smile[0], smile[1] - .2 * smile[2], .7 * smile[2])] if smile else []); a, b = (max(0, int(min(e[i] - e[2] for e in at)) - 8) for i in (0, 1)); c, low = (min(n, int(max(e[i] + e[2] for e in at)) + 9) for i, n in enumerate(im.size))     # only this part: four times the whole picture is slow
    if c - a < 1 or low - b < 1: return im
    full, im = im.copy(), im.crop((a, b, c, low)); eyes = [(x - a, y - b, w) for x, y, w in eyes]; smile = smile and (smile[0] - a, smile[1] - b, smile[2])
    big = im.resize((im.width * k, im.height * k), Image.BICUBIC); d = ImageDraw.Draw(big); dot = lambda x, y, q, c: d.ellipse([k * (x - q), k * (y - q), k * (x + q), k * (y + q)], fill=c)
    for x, y, w in eyes:
        if shine: dot(x, y, .5 * w, (96, 122, 62)); dot(x, y + .02 * w, .46 * w, (150, 192, 104)); dot(x, y, .34 * w, (70, 96, 48)); dot(x, y, .31 * w, (18, 20, 16)); dot(x - .11 * w, y - .13 * w, .065 * w, (235, 238, 230))
        else: dot(x, y, .5 * w, (142, 190, 98)); dot(x, y, .31 * w, (18, 20, 16))
    if smile: x, y, w = smile; d.arc([k * (x - w / 2), k * (y - .45 * w), k * (x + w / 2), k * y], 35, 145, fill=(60, 46, 26), width=max(k, round(k * .07 * w)))
    full.paste(big.resize(im.size, Image.LANCZOS), (a, b)); return full


def flat(im, mask, m):
    """A face on the largest surface of m with few lines on it: eyes [(x, y, width)] and smile (x, y, width)."""
    d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]; ys, _ = np.where(m); up = 1.25 - .5 * (np.arange(m.shape[0]) - ys.min()) / max(1, np.ptp(ys))
    g = np.asarray(forms(im, mask)[0].convert("L")); lines = (cv2.Canny(g, 40, 110) > 0) & (d > .15 * d.max()); lines = cv2.GaussianBlur(lines.astype(np.float32), (0, 0), .4 * float(d.max())); lines /= max(float(lines.max()), 1e-6)
    y, x = np.unravel_index((d * up[:, None] * (1 - .6 * lines)).argmax(), d.shape); r = float(d[y, x]); return [(x - .42 * r, y - .15 * r, .42 * r), (x + .42 * r, y - .15 * r, .42 * r)], (x, y + .38 * r, .6 * r)


def on_thing(im, mask, glass=None):
    """The face of a thing. glass: where a car has windows and wheels (0..1); no eyes on those."""
    m = (np.asarray(mask) > 127).astype(np.uint8)
    if not m.any(): m[:] = 1
    got = flat(im, mask, m)
    if glass is not None:
        free = m * (glass < .5).astype(np.uint8); lost = lambda x, y, w: 1 - free[int(max(0, y - w / 2)):int(y + w / 2) + 1, int(max(0, x - w / 2)):int(x + w / 2) + 1].mean()
        if any(lost(*e) > .3 for e in got[0]) and free.sum() > .15 * m.sum(): return flat(im, mask, free)
    return got


def person(im, mask, eyes, head):
    """A person becomes 奶蛙 in their own clothes: the picture with a big smooth head, the mask of head and bare skin only, and the face. A human face in yellow looks creepy."""
    x0, y0, x1, y1 = head; w, t = x1 - x0, y1 - y0; m = np.asarray(mask) > 127; lab = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2LAB).astype(np.float32); X, Y = np.meshgrid(np.arange(im.width), np.arange(im.height)); ex, ey = np.mean([e[0] for e in eyes]), np.mean([e[1] for e in eyes])
    cheek = m & (np.abs(X - ex) < .25 * w) & (Y > ey) & (Y < ey + .3 * t); tone = np.median(lab[cheek], 0) if cheek.sum() > 20 else np.median(lab[m], 0)
    skin = (m & (np.hypot(lab[..., 1] - tone[1], lab[..., 2] - tone[2]) < 14) & (np.abs(lab[..., 0] - tone[0]) < 75)).astype(np.uint8); r = max(1, round(.04 * w)); disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); skin = cv2.morphologyEx(cv2.morphologyEx(skin, cv2.MORPH_OPEN, disk), cv2.MORPH_CLOSE, disk)
    n, spots, info, _ = cv2.connectedComponentsWithStats(skin); skin = np.isin(spots, [i for i in range(1, n) if info[i][4] > .04 * w * t])
    cx, cy, a, b = (x0 + x1) / 2, (y0 + y1) / 2 - .02 * t, .74 * w, .62 * t; u, v = (X - cx) / a, (Y - cy) / b; far = u ** 2 + np.where(v < 0, np.abs(v) ** 2, np.abs(v) ** 2.6); dome = far < 1
    old = m & (np.abs(X - cx) < 1.1 * w) & (Y < y1) & (Y > y0 - .3 * t) & ~dome & (Y < cy); skin = (skin | dome | old).astype(np.float32); new = Image.fromarray((255 * cv2.GaussianBlur(skin, (0, 0), 1.2)).astype(np.uint8))
    light = 150 + 70 * np.sqrt(np.clip(1 - far, 0, 1)) - 35 * v - 12 * u; k = cv2.GaussianBlur(dome.astype(np.float32), (0, 0), 1.2)[..., None]; im = Image.fromarray(np.clip(np.asarray(im, np.float32) * (1 - k) + light[..., None] * k, 0, 255).astype(np.uint8))
    fx = cx + np.clip(ex - cx, -.12 * w, .12 * w); return im, new, ([(fx - .3 * w, ey, .3 * w), (fx + .3 * w, ey, .3 * w)], (fx, ey + .34 * t, .36 * w))


def put_nose(start, painted, nose):
    """start with the nose of painted, in the colour that start has there."""
    if nose is None: return start
    x0, y0, x1, y1 = nose; p = .12 * (x1 - x0); spot = Image.new("L", start.size); ImageDraw.Draw(spot).ellipse([x0 - p, y0 - p, x1 + p, y1 + p], fill=255); k = np.asarray(spot, np.float32)[..., None] / 255; s, q = np.asarray(start, np.float32), np.asarray(painted, np.float32)
    q = q + np.median(s[k[..., 0] > .5], 0) - np.median(q[k[..., 0] > .5], 0) if k.any() else q; k = np.asarray(spot.filter(ImageFilter.GaussianBlur(float(max(1, p / 2)))), np.float32)[..., None] / 255
    return Image.fromarray(np.clip(s * (1 - k) + q * k, 0, 255).astype(np.uint8))


def fit(im, area=512 * 512): k = (area / (im.width * im.height)) ** .5; return im.resize([min(2048, max(256, round(v * k / 64) * 64)) for v in im.size], Image.LANCZOS)      # 2048: a strip of 2000 x 1 pixels would become 23,000 wide and fill 26 GB


def prepare(im, mask, at, nose=None, start=None, grow=2):
    """What the painter sees besides im: the picture painted yellow with the eyes in place, the grey forms with marked eyes, and the mask. start: a painted picture to begin with, except for the nose."""
    eyes, smile = at; h, m = forms(im, mask, grow, nose); light = np.asarray(h.convert("L"), np.float32)[..., None] / 255; h = paint_eyes(h, eyes, smile=smile); a = np.asarray(m, np.float32)[..., None] / 255; tone = .62 + .52 * light
    if nose: spot = Image.new("L", im.size); ImageDraw.Draw(spot).ellipse(nose, fill=255); b = np.asarray(spot.filter(ImageFilter.GaussianBlur(float(max(1, .06 * (nose[2] - nose[0]))))), np.float32)[..., None] / 255; tone = tone * (1 - b) + (.3 + 1.03 * light) * b      # dark nostrils
    painted = paint_eyes(Image.fromarray((np.asarray(im, np.float32) * (1 - a) + a * np.clip(YELLOW * tone, 0, 255)).astype(np.uint8)), eyes, smile=smile, shine=True); return painted if start is None else put_nose(start, painted, nose), h, m


def close_up(head, size):
    """The square around a head, or None if the head already fills the picture or is tiny."""
    if not head: return None
    x0, y0, x1, y1 = head; w = 1.25 * max(x1 - x0, y1 - y0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; b = [round(v) for v in (max(0, cx - w / 2), max(0, cy - w / 2), min(size[0], cx + w / 2), min(size[1], cy + w / 2))]
    return None if (b[2] - b[0]) * (b[3] - b[1]) > .6 * size[0] * size[1] or min(b[2] - b[0], b[3] - b[1]) < 24 else b


# ---- the colours after the painting (no network, about .02 s). The painter sometimes puts a pale pinkish patch on a bright body. It is not lighter than the yellow around it, it only has more blue and a little more red
BRIGHT = np.array([.3, .45, .55, .65, .75, .85, .93, 1.], np.float32)
BLUE = np.array([.10, .09, .105, .125, .147, .175, .21, .26], np.float32)      # the painter's usual blue, in parts of red and green, for every brightness
WARM = np.array([.18, .16, .143, .122, .10, .077, .05, .03], np.float32)       # its usual red against green
RED = np.array([.25, .205, .175, .148, .118, .09, .07, .05], np.float32)       # and how much of it is allowed
slope = lambda v, a, b: (lambda q: q * q * (3 - 2 * q))(np.clip((v - a) / (b - a), 0, 1))


def beside(v, inside, n):
    """v as it is around a patch: an opening with a disk of n pixels, at a quarter of the size and only inside the subject."""
    h, w = v.shape; q = (max(1, w // 4), max(1, h // 4)); ok = cv2.resize(inside, q, interpolation=cv2.INTER_AREA) > .85; a = cv2.resize(np.where(inside > .9, v, 0), q, interpolation=cv2.INTER_AREA); disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(n / 4) | 1),) * 2)
    a = cv2.erode(np.where(ok, a, 1).astype(np.float32), disk); a = cv2.dilate(np.where(a > .9, -1, a).astype(np.float32), disk); return cv2.resize(cv2.GaussianBlur(np.where(a < -.9, 0, a).astype(np.float32), (0, 0), 2), (w, h), interpolation=cv2.INTER_LINEAR)


def calm(im, mask, eyes=(), nose=None, most=.035, wide=.30):
    """im, mask: arrays 0..1, h x w x 3 and h x w. eyes: (x, y, width); nose: a box. Both stay as they are. Patches up to `wide` of the subject's size go; larger pale places (a belly) stay, but not paler than `most`."""
    k = mask.astype(np.float32); keep = np.zeros_like(k); f = lambda a, v: np.interp(a.ravel(), BRIGHT, v).reshape(a.shape).astype(np.float32); over = lambda v, soft: (lambda q: q - soft * np.tanh(q / soft))(np.maximum(v, 0))
    for x, y, w in eyes: cv2.circle(keep, (round(x), round(y)), max(1, round(.56 * w)), 1., -1)
    if nose is not None: x0, y0, x1, y1 = nose; cv2.ellipse(keep, (round((x0 + x1) / 2), round((y0 + y1) / 2)), (max(1, round(.6 * (x1 - x0))), max(1, round(.6 * (y1 - y0)))), 0, 0, 360, 1., -1)
    free = k * (1 - cv2.GaussianBlur(keep, (0, 0), 1.5)); r, g, b = cv2.split(cv2.GaussianBlur(im, (0, 0), 1.)); s = r + g + .1; light = .3 * r + .59 * g + .11 * b; e = b / s - f(light, BLUE); n = wide * float((k > .5).sum()) ** .5; at = free > .9; mid = lambda v: v - (max(0, float(np.median(v[at][::7]))) if at.any() else 0)      # what is usual in this picture is no patch: without this all yellow turns a little to lemon
    white = slope(cv2.dilate(e, np.ones((5, 5), np.uint8)), .10, .15); t = over(mid(e - np.clip(beside(e, free, n), -.005, most)) - .002, .005) * s * free * (1 - white)
    q = (r - g) / s; warm = q - f(light, WARM); a = np.maximum(over(q - f(light, RED), .01), over(mid(warm - np.clip(beside(warm, free, n), -.01, .02)) - .002, .005) * slope(light, .56, .68) * (1 - white)) * s / 1.4 * free
    out = np.stack([im[..., 0] - a, im[..., 1] + .51 * a, im[..., 2] - t], -1).clip(0, 1)
    # a thin seam of light stays where the patch ended. It is made soft, but only where there is no real line
    n = round(.012 * n / wide) | 1; ring = lambda v, n: cv2.dilate(v, np.ones((n, n), np.uint8)) - cv2.erode(v, np.ones((n, n), np.uint8)); seam = slope(cv2.GaussianBlur(ring(cv2.GaussianBlur(t + a, (0, 0), 1.), max(5, n)), (0, 0), n / 2), .008, .03)
    y = out @ np.array([.3, .59, .11], np.float32); flat = 1 - slope(cv2.GaussianBlur(ring(cv2.GaussianBlur(y, (0, 0), 1.), max(5, n)), (0, 0), 2), .05, .10); w = (seam * flat * np.where(cv2.erode(free, np.ones((max(5, n),) * 2, np.uint8)) > .95, 1, 0).astype(np.float32)); w = cv2.GaussianBlur(w, (0, 0), 2)[..., None]
    return out + (cv2.GaussianBlur(out, (0, 0), max(2, .9 * n)) - out) * w, t, a


def round_eyes(im, mask, eyes):
    """The painter sometimes gives the green ring of an eye a corner. Where green sticks out, it becomes skin again, and the ring there gets the colours it has elsewhere at the same distance from the middle. im: 0..1, changed in place."""
    for x, y, w in eyes:
        n = .80 * w; a, b, c, d = max(0, int(x - n)), max(0, int(y - n)), min(im.shape[1], int(x + n) + 2), min(im.shape[0], int(y + n) + 2)
        if c - a < 6 or d - b < 6 or w < 8: continue
        p = im[b:d, a:c].copy(); X, Y = np.meshgrid(np.arange(a, c) - x, np.arange(b, d) - y); far = np.hypot(X, Y) / w; r, g, u = np.moveaxis(p, -1, 0); ins = mask[b:d, a:c] > .97; deep = cv2.erode(ins.astype(np.uint8), np.ones((round(.10 * w) | 1,) * 2, np.uint8), borderValue=1) > 0; ring = (far > .515) & (far < .72) & ins; out = ring & ((r - g) / (r + g + .1) < .05) & (g > 1.35 * u) & deep; _, L = cv2.connectedComponents(out.astype(np.uint8)); out = np.isin(L, np.unique(L[out & (far < .54)]))      # only what hangs on the ring
        if out.sum() < .012 * w * w or out.sum() > .4 * max(ring.sum(), 1) or (ring & (u > .75 * g)).sum() > .01 * w * w: continue      # nothing sticks out; everything there is green: a leaf, a frog; or background shows there
        hole = cv2.dilate(out.astype(np.uint8), np.ones((max(3, round(.10 * w) | 1),) * 2, np.uint8)) * (far > .50) * ins; full = cv2.inpaint((255 * p + .5).astype(np.uint8), (hole | (far <= .515) | ~deep).astype(np.uint8), 3, cv2.INPAINT_TELEA).astype(np.float32) / 255      # filled only from skin well inside the subject: the background and the light edge would flow in beside an eye near the outline
        i = np.minimum((far * w).astype(int), int(.56 * w)); same = np.stack([np.median(p[(i == j) & ins], 0) if ((i == j) & ins).any() else np.zeros(3, np.float32) for j in range(i.max() + 1)])[i]; same = cv2.GaussianBlur(same.astype(np.float32), (0, 0), .7)
        side = cv2.GaussianBlur(cv2.dilate(hole, np.ones((round(.22 * w) | 1,) * 2, np.uint8)).astype(np.float32), (0, 0), .06 * w); q = p + (same - p) * (side * np.clip((far - .36) / .03, 0, 1) * np.clip((.545 - far) / .03, 0, 1))[..., None]      # the ring beside the corner
        k = np.maximum(cv2.GaussianBlur(hole.astype(np.float32), (0, 0), .7), side * (far > .5) * (far < .6) * ((r - g) / (r + g + .1) < .08)) * np.clip((far - .485) / .04, 0, 1); im[b:d, a:c] = np.where(ins[..., None], q * (1 - k[..., None]) + full * k[..., None], p)
    return im


def draw(im, mask, at, nose=None, start=None, words=None):
    """The painter: one step. words: how sure the cutter is of each of THINGS. A leopard keeps its spots, a horse does not. Only a painter file from before, with one input, runs without them."""
    painted, hint, m = prepare(im, mask, at, nose, start); x = np.concatenate([np.asarray(p, np.float32) for p in (painted, hint, im)] + [np.asarray(m, np.float32)[..., None]], -1).transpose(2, 0, 1)[None] / 255
    out = np.clip(run("paint", x, *([] if words is None else [words[None].astype(np.float32)]))[0][0].transpose(1, 2, 0), 0, 1); k = np.asarray(mask, np.float32) / 255
    return Image.fromarray((255 * calm(round_eyes(out, k, at[0]), k, at[0], nose)[0] + .5).astype(np.uint8))


class Transform:
    """After a call: sort (one of SORTS), word (what the subject looks like), at (eyes and smile), head, nose and mask belong to small, the part of the upload with the subject."""

    def places(self, seen, box):
        """The eyes, the head and the nose in pixels of self.small. The same rules as the teacher's."""
        kx, ky = self.small.width / (box[2] - box[0]), self.small.height / (box[3] - box[1]); move = lambda p: ((p[0] - box[0]) * kx, (p[1] - box[1]) * ky, p[2] * kx, p[3] * ky, p[4]); m = np.asarray(self.mask) > 127; w, t = self.small.size; eyes = []
        frame = lambda p: (max(0., p[0] - p[2] / 2), max(0., p[1] - p[3] / 2), min(float(w), p[0] + p[2] / 2), min(float(t), p[1] + p[3] / 2)); sure = lambda q: next((frame(move(p)) for p in q if p[4] >= .5), None)
        for p in seen["eyes"]:
            x, y, a, b, s = move(p); size = (a * b) ** .5
            if s < (.35 if not eyes else .5) or not m[min(max(0, int(y)), t - 1), min(max(0, int(x)), w - 1)]: continue
            if eyes and (len(eyes) >= 2 or not 1.1 * min(size, eyes[0][2]) < np.hypot(x - eyes[0][0], y - eyes[0][1]) < 5 * max(size, eyes[0][2])): continue
            eyes.append((x, y, size))
        return eyes, sure(seen["head"]), sure(seen["nose"])

    def begin(self, im, what=None):
        """Everything before the painting: the subject, what it is, and where its face goes."""
        im = open_picture(im) if isinstance(im, (str, Path)) else im.convert("RGB"); im.thumbnail((2048, 2048)); self.im = im; mask, seen = find(im); box = around(mask, im.size)
        if box is None: box, mask = (0, 0, *im.size), np.ones_like(mask)
        self.box, self.full = box, Image.fromarray((255 * mask + .5).astype(np.uint8)); self.small = small = fit(im.crop(box)); self.mask = self.full.crop(box).resize(small.size, Image.LANCZOS); self.word = what or THINGS[int(seen["words"].argmax())]; self.words = seen["words"] if what not in THINGS else np.eye(len(THINGS), dtype=np.float32)[THINGS.index(what)]
        self.sort = SORTS[int(np.bincount(SORT, seen["words"], len(SORTS)).argmax())] if what is None else what if what in SORTS else SORTS[SORT[THINGS.index(what)]] if what in THINGS else "animal"; self.head = self.nose = None
        if self.sort in ("animal", "person"):
            eyes, self.head, self.nose = self.places(seen, box); self.at = eyes, None
            if self.sort == "person" and eyes and self.head:
                self.small, self.mask, self.at = person(small, self.mask, eyes, self.head); self.nose = None; self.full = Image.new("L", im.size); self.full.paste(self.mask.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS), box[:2])
        else:
            glass = None
            if self.sort == "car": g, q = seen["glass"](), seen.get("part", (0, 0, *im.size)); full = np.zeros(im.size[::-1], np.float32); full[q[1]:q[3], q[0]:q[2]] = g; glass = cv2.resize(full[box[1]:box[3], box[0]:box[2]], small.size)
            self.at = on_thing(small, self.mask, glass)
        return self

    def closer(self, g):
        """g with its head painted once more, close up: a small snout or mouth gets lost at the size of the whole subject."""
        b = close_up(self.head, g.size)
        if b is None: return g
        near = fit(self.small.crop(b)); kx, ky = near.width / (b[2] - b[0]), near.height / (b[3] - b[1]); move = lambda e: (kx * (e[0] - b[0]), ky * (e[1] - b[1]), *(kx * v for v in e[2:3])); eyes, smile = self.at
        new = draw(near, self.mask.crop(b).resize(near.size, Image.LANCZOS), ([move(e) for e in eyes], smile and move(smile)), self.nose and (*move(self.nose)[:2], *move(self.nose[2:])[:2]), g.crop(b).resize(near.size, Image.LANCZOS), self.words)
        size = b[2] - b[0], b[3] - b[1]; r = max(2, round(.06 * min(size))); edge = Image.new("L", size); ImageDraw.Draw(edge).rectangle([2 * r * (b[0] > 0), 2 * r * (b[1] > 0), size[0] - 2 * r * (b[2] < g.width), size[1] - 2 * r * (b[3] < g.height)], fill=255)
        out = g.copy(); out.paste(new.resize(size, Image.LANCZOS), b[:2], edge.filter(ImageFilter.GaussianBlur(r))); return out

    def whole(self, g):
        """The painted part back in its place in the upload."""
        size = self.box[2] - self.box[0], self.box[3] - self.box[1]; r = max(1, round(max(size) / 512)); out = self.im.copy(); edge = wider(self.full.crop(self.box), 4 * r + 1).filter(ImageFilter.GaussianBlur(1.5 * r))
        out.paste(g.resize(size, Image.LANCZOS), self.box[:2], edge); return out

    def __call__(self, im, what=None, fast=False):
        self.begin(im, what); self.painted = draw(self.small, self.mask, self.at, self.nose, words=self.words)
        if not fast: self.painted = self.closer(self.painted)
        return self.whole(self.painted)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("input", type=Path); p.add_argument("out", type=Path); p.add_argument("--what"); p.add_argument("--fast", action="store_true"); a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True); t = Transform()
    files = pictures(a.input)
    if not files: raise SystemExit(f"No pictures in {a.input}")
    if len(files) == 1: student_core.STAY = 1       # each network is needed once
    for f in files:
        s = time.time()
        try: im = t(f, a.what, a.fast)
        except (ValueError, OSError, Image.DecompressionBombError) as e: print(f"{f.name}: skipped, {e}", flush=True); continue
        im.save(a.out / (f.stem + ".png")); print(f"{f.name}: {t.word} ({t.sort}), {time.time() - s:.1f} s", flush=True)
