"""Turn a 奶蛙 picture into a 3D figure that people can turn around in the browser: the light version of splat.py, for a plain processor without PyTorch.

usage: student_figure.py PICTURE_OR_FOLDER OUT [--front 384] [--as-it-is] [--ply] [--quick | --best]

For every picture you get OUT/name.splat for a website, and a page OUT/index.html that shows them: open it with a double click. After every 12 figures a new page begins (index2.html ...), with links between them.
It takes seconds instead of minutes: 10 to 19 s for a picture on two slow processor cores and 1 to 3 s on four normal ones. It needs 600 to 750 MB of memory, and up to 1,080 MB for a folder. The front is as sharp as the photo; the sides and the back are simpler than those of splat.py.
A picture that already is see-through around 奶蛙 is used as it is. For all others model/student/cut.onnx and detect.onnx find 奶蛙 and cut it out.

It works best when the picture shows the whole 奶蛙. When the picture cuts off the lower body of a 奶蛙 without clothes, it gets the lower body of a real one (model/splat_body.png).
What it cannot do, and splat.py with its editor can: invent the rest of clothes, of a missing side, or of a hidden half, and turn a drawing into a toy. A drawing becomes a solid figure with a drawing painted on it.

--front     how fine the front is, in splats across the square: 256 to 512, normally 384. More is sharper and makes larger files
--as-it-is  never add a lower body
--ply       also save OUT/name.ply, for SuperSplat, Blender and other 3D programs
--quick     for a very slow computer: 4 to 7 s on the two slow cores and 300 to 620 MB, for a folder up to 960 MB. From the front it is nearly as good, but the outline is frayed, the sides have streaks, and behind, skin and clothes run into each other
--best      real sides and a real back, made by the network of splat.py in 8 bits. About 42 minutes for a picture on the two slow cores, 5 to 12 minutes on the four normal ones, and 1.9 GB of memory. Needs 1.5 GB of extra files in model/student/best; without them the program says what to do. Its other options: --best --help

From Python: f = Figure(); figure = f("naiwa.jpg"); open("naiwa.splat", "wb").write(to_splat(figure)); print(f.remark)
Figure(quick=True) is the same as --quick.
"""
import argparse, base64, io, json, shutil, sys, time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
import student_core
import student_figure_body as body
from student_core import MODELS, net, pictures, run, upright

SIDE, WALL, THIN, WIDE = 256, 5, .35, 10.       # the network's square; as in student_figure_nets.py; the figure is about WIDE large in the files, as in splat.py
NAMES = "front back near far hidden join c_back c_near c_far pitch q".split()
MOST = 130_000  # about so many splats a figure has at most, unless somebody asks for a finer front
ROW = 12        # figures on one page: each has 3 to 4 MB, and a weak computer must be able to open it
LONG, ENOUGH = 2048, 1024     # a longer photo is made smaller, but never so far that the 奶蛙 has fewer pixels than prepare() wants
JUMP = .05      # a change of the depth between two pixels (of 256) that is an end and not a slope


# ---------------------------------------------------------------- the cut-out, as splat.py does it

def spread(h, wide=.6):
    """Softens a table of 16 x 16 x 16 colours."""
    k = np.exp(-.5 * (np.arange(-2, 3) / wide) ** 2); k /= k.sum()
    for a in range(3): p = np.pad(h, [(2, 2) if i == a else (0, 0) for i in range(3)], mode="symmetric"); h = sum(w * np.take(p, np.arange(16) + i, a) for i, w in enumerate(k))
    return h


def fill(im, mask, gap=.04):
    """The cut-out sometimes loses a pale belly on a pale background. A hole or a narrow bay in the mask is filled when its colours are those of the subject and not those of the background."""
    m = np.asarray(mask) > 127
    if not m.any(): return mask
    r = gap * max(m.shape); e = int(r) + 2; wide = np.pad(m, e, mode="edge"); wide = far(far(~wide) <= r) > r; whole = wide[e:-e, e:-e] | m
    out = np.pad(whole, 1).astype(np.uint8); cv2.floodFill(out, None, (0, 0), 2); whole = out[1:-1, 1:-1] != 2; inside = whole & ~m       # holes
    if not inside.any(): return tidy(np.asarray(mask).copy())
    del wide; a = np.asarray(im if im.mode == "RGB" else im.convert("RGB")); code = np.empty(m.shape, np.uint16); rows = range(0, len(m), 256)
    for y in rows: r_, g_, b_ = np.moveaxis(a[y:y + 256] >> 4, -1, 0); code[y:y + 256] = (r_.astype(np.uint16) << 8) + (g_ << 4) + b_        # one of 4096 colours
    del a; often = lambda k: (lambda h: h / max(h.sum(), 1e-9))(spread(sum(np.bincount(code[y:y + 256][k[y:y + 256]], minlength=4096) for y in rows).reshape(16, 16, 16).astype(float)).ravel()) + 1e-5; vote = np.log(often(m) / often(~m & ~inside))
    n, parts = cv2.connectedComponents(inside.astype(np.uint8), connectivity=4); at = parts[inside]; good = (np.bincount(at, vote[code[inside]], n) > 0) | (np.bincount(at, minlength=n) < 3e-4 * m.sum()); good[0] = False
    out = np.asarray(mask).copy(); grown = cv2.dilate(good[parts].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), iterations=max(2, round(r / 8))) > 0; out[grown & whole] = 255; return tidy(out)


def tidy(m): m[far(m > 127) > 4] = 255; return Image.fromarray(m)     # nothing half see-through inside


def see_through(im): return im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info


def clear(im): return see_through(im) and .05 < (np.asarray(im.convert("RGBA").getchannel("A")) < 128).mean() < 1       # already see-through around the subject?


def overhead(im, new, sure=.25):
    """Does this new part above 奶蛙 show an umbrella or balloons, and not somebody who stands behind? The network that cuts things out also says what a thing is. It sees the part alone, on white."""
    from student_cut import THINGS, look
    h, w = new.shape; ys, xs = np.nonzero(new); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1; p = .1 * max(x1 - x0, y1 - y0); a, b, c, d = int(max(0, x0 - p)), int(max(0, y0 - p)), int(min(w, x1 + p)), int(min(h, y1 + p))
    alone = np.where(cv2.dilate(new[b:d, a:c].astype(np.uint8), np.ones((3, 3), np.uint8))[..., None] > 0, np.asarray(im.crop((a, b, c, d))), np.uint8(255)); size = np.array([c - a, d - b] * 2)
    return look(Image.fromarray(alone), None, [float(v) for v in (np.array([x0, y0, x1, y1]) - [a, b, a, b]) / size])["words"][[THINGS.index("umbrella"), THINGS.index("balloon")]].sum() > sure


def held(im, box, cut, more=.5, least=.01):
    """The mask of the 奶蛙 in the box, with all that it holds or wears. cut() looks only a little around the box, so an umbrella or a flag ended there. When 奶蛙, or what is joined to it, goes on at an end of that part, those sides of the box move outward and cut() looks again. When nothing does, it looks once more higher up, where an umbrella or balloons would be. The second look counts only if it shows more that is joined to 奶蛙; the one higher up only if that is mostly above the box, the answer in the box stays the same, and the new part is an umbrella, balloons or thin like a stick. What it shows beside or below the box is not taken. What is not joined, lies mostly outside the box and goes on at an end is somebody else, and goes away."""
    whole = im.size
    if max(whole) > 2048: im = im.copy(); im.thumbnail((2048, 2048), Image.BOX)     # cut() sees no more than that
    size = np.array(im.size * 2); b = np.array(box) * size; u0, v0, u1, v1 = b.round().astype(int); large = max(b[2] - b[0], b[3] - b[1])

    def look(b):        # the mask, its pieces, which of them belong to 奶蛙, and which go on at each of the four sides of the part that cut() saw
        m = np.array(cut(im, [float(v) for v in b / size])); x0, y0, x1, y1 = (b + np.array([-1, -1, 1, 1]) * .2 * max(b[2] - b[0], b[3] - b[1], 8)).clip(0, size).astype(int); n, c, s, _ = cv2.connectedComponentsWithStats((m > 127).astype(np.uint8)); own = np.bincount(c[v0:v1, u0:u1].ravel(), minlength=n); own[0] = 0; mine = 2 * own > s[:, 4]; mine[own.argmax()] = True; mine[0] = False; seen = c[y0:y1, x0:x1]; i, j = (min(2, v - 1) for v in seen.shape)
        return m, c, mine, np.array([(np.bincount(v, minlength=n) > .02 * len(v)) & go for v, go in zip((seen[:, j], seen[i], seen[:, -1 - j], seen[-1 - i]), (x0 > 0, y0 > 0, x1 < size[0], y1 < size[1]))])

    m, c, mine, ends = look(b); gone = ends.any(0); go = ends[:, mine].any(1); up = not go.any()
    if up: go[1] = b[1] > .2 * large
    if go.any():
        again = look((b + np.array([-1, -1, 1, 1]) * go * more * large).clip(0, size)); old, now = m > 127, again[2][again[1]]; new = now & ~old; add = np.where(old, 0, again[1]); add[v0:v1, u0:u1] = 0; add = np.bincount(add.ravel(), minlength=len(again[2])); add[0] = 0; good = add[again[2]].sum() > least * old.sum()
        if good and up:
            k, part = cv2.connectedComponents(new.astype(np.uint8)); most = lambda *v: 2 * sum(np.bincount(p.ravel(), minlength=k) for p in v) > np.bincount(part.ravel(), minlength=k); high = new & most(part[:v0])[part]; beside = new & ~most(part[:v0], part[v0:v1, u0:u1])[part]
            good = high.any() and 2 * new[:v0].sum() > new.sum() and (now != old)[v0:v1, u0:u1].sum() < .15 * old.sum() and (far(high).max() < .025 * large or overhead(im, new) or overhead(im, high))      # a stick, or one of both questions says yes: a painted umbrella is easy to miss
            if good and beside.any(): ys, xs = nearest(now | old); back = beside[ys, xs]; again[0][back] = np.minimum(m, again[0])[back]
        if good: m, c, mine, ends = again; gone = ends.any(0) | (add > 0)
    gone &= ~mine; gone[0] = False
    if gone.any(): ys, xs = nearest(c > 0); m[gone[c[ys, xs]]] = 0      # with the haze around it
    m = Image.fromarray(m); return m if m.size == whole else m.resize(whole, Image.BICUBIC)


def subject(im):
    """The picture as RGBA, see-through where the subject is not. A picture that already is see-through around it stays as it is."""
    if clear(im): return im.convert("RGBA")
    if see_through(im):
        im = im.convert("RGBA"); im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)     # only round corners or the like
    try:
        from student_cut import cut
        from student_detect import Checker
    except ImportError as e: raise SystemExit(f"{e.name} is missing: without it only pictures that are see-through around 奶蛙 work (PNG)")
    for n in ("cut.onnx", "detect.onnx", "detect.json"):
        if not (MODELS / n).exists(): raise SystemExit(f"{MODELS / n} is missing: without it only pictures that are see-through around 奶蛙 work (PNG)")
    im = im if im.mode == "RGB" else im.convert("RGB"); found = [b for b in checker(Checker).check(im)["boxes"] if b[4] >= .25]; size = [b[4] * ((b[2] - b[0]) * (b[3] - b[1])) ** .5 for b in found]; big = [b for b, s in zip(found, size) if s > .6 * max(size)]
    ways = ([[min(b[0] for b in big), min(b[1] for b in big), max(b[2] for b in big), max(b[3] for b in big)]] if big else []) + [None]; long = max(im.size); k = LONG / long
    if ways[0]: k = max(k, ENOUGH / max((ways[0][2] - ways[0][0]) * im.width, (ways[0][3] - ways[0][1]) * im.height, 1))
    if k < 1: im = im.resize((max(1, round(k * im.width)), max(1, round(k * im.height))), Image.LANCZOS, reducing_gap=3.)      # a photo from a phone: the rest needs only the size of the 奶蛙 in the square of prepare()
    for box in ways:     # first only the 奶蛙, then whatever is in front
        m = held(im, box, cut) if box else cut(im)
        if (np.asarray(m) > 127).sum() >= 200: break
    else: raise ValueError("no subject found")
    m = fill(im, m); im = im.copy(); im.putalpha(m); im.info["naiwa"] = bool(big); return im


def checker(make, kept=[]):
    if not kept: kept.append(make())
    return kept[0]


def far(v): return cv2.distanceTransform(np.ascontiguousarray(v).view(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)      # how far every place is from the nearest one where v is not true


def blur(v, s): k = 2 * int(4 * s + .5) + 1; return cv2.GaussianBlur(v.astype(np.float32), (k, k), s, borderType=cv2.BORDER_REFLECT)


def prepare(im, room=1.2, size=1024):
    """The subject in the middle of a black square. Returns the square (RGB) and its mask."""
    b = im.getchannel("A").point(lambda v: 255 * (v > 12)).getbbox()
    if b is None: raise ValueError("no subject found")
    x, y, r = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) / 2 * room; im = edge(im.crop([round(v) for v in (x - r, y - r, x + r, y + r)]).resize((size, size), Image.LANCZOS)); out = Image.new("RGB", im.size); out.paste(im, mask=im.getchannel("A")); return out, im.getchannel("A")


def edge(im, soft=3., thick=3):
    """The subject with a smooth outline, and right at the outline with the colours from just inside."""
    a = np.array(im); full = a[..., 3] > 127; core = far(full) > thick
    if core.any(): gap = far(~core); take = (gap > 0) & (gap <= 2 * thick); ys, xs = nearest(core, take); a[..., :3][take] = a[ys, xs, :3]
    a[..., 3] = (np.clip((blur(full, soft) - .56) / .3 + .5, 0, 1) * 255).round(); return Image.fromarray(a, "RGBA")


# ---------------------------------------------------------------- from surfaces to splats: the same as figures() in student_figure_nets.py, but for two things: here walls always go all the way, and stickers() is only here. This is all of --quick; normally student_figure_sides.py goes on from here

def nearest(on, only=None):
    """For every pixel outside the figure: the place of the nearest one inside. only: just for these pixels."""
    _, label = cv2.distanceTransformWithLabels((~on).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_5, labelType=cv2.DIST_LABEL_PIXEL); ys, xs = np.nonzero(on); at = np.zeros(label.max() + 1, int); at[label[ys, xs]] = np.arange(len(ys)); i = at[label if only is None else label[only]]; return ys[i], xs[i]


def larger(m, n, sharp=None):
    """A map of 256 pixels on n pixels. Where near and far would be mixed (a change of more than `sharp`), the nearest pixel counts."""
    if m.shape[0] == n: return m
    a = cv2.resize(m, (n, n), interpolation=cv2.INTER_LINEAR if n > m.shape[0] else cv2.INTER_AREA)
    if sharp: b = cv2.resize(m, (n, n), interpolation=cv2.INTER_NEAREST); a = np.where(np.abs(a - b) > sharp, b, a)
    return a


def beside(t, on, off):
    p = np.pad(t, 1); k = np.pad(on, 1); get = lambda v: np.stack([v[1:-1, 2:], v[1:-1, :-2], v[2:, 1:-1], v[:-2, 1:-1]]); k = get(k); return np.where(k, get(p), off), k


def settle(t, on, jump, reach=3):
    """At the edge of an arm the depth of single pixels lies between the arm and the body, where nothing is. Such a pixel, one that fits to none of the 2x2 windows around it (those that reach out of the figure do not count) and has something clearly before and behind it, moves to the closer one of the two surfaces beside it."""
    pool = lambda v: np.maximum(np.maximum(v[1:, 1:], v[1:, :-1]), np.maximum(v[:-1, 1:], v[:-1, :-1])); up, down = (np.pad(np.where(on, v, 99), 1, constant_values=99) for v in (t, -t)); lost = on & (-pool(-(pool(up) + pool(down))) > jump); wide = np.ones((2 * reach + 1,) * 2, np.uint8)
    hi, lo = (cv2.dilate(np.where(on & ~lost, v, -99).astype(np.float32), wide, borderType=cv2.BORDER_CONSTANT, borderValue=-99) for v in (t, -t)); return np.where(lost & (hi - t > jump) & (t + lo > jump) & (hi + lo > 4 * jump), np.where(hi - t < t + lo, hi, -lo), t).astype(np.float32)


def cross(a, b): n = np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2], a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1); return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)


def lift(t, x, y, q): f = 1 - q * t; return np.stack([x * f, -y * f, t], -1)


class Parts:
    """Collects splats: place, two half axes on the surface, how thick, colour, how solid."""
    def __init__(self): self.all = []

    def add(self, place, a, b, thick, colour, solid): n = len(place); self.all.append((place, a, b, np.broadcast_to(np.float32(thick), (n,)), colour, np.broadcast_to(np.float32(solid), (n,))))

    def scene(self, turn, size):
        """As splat.py makes it: place, size, turn (quaternion w x y z), colour, solid. turn: a matrix, size: how large half the square is."""
        p, a, b, thick, c, s = (np.concatenate(v) for v in zip(*self.all)); aa, ab, bb = (a * a).sum(1), (a * b).sum(1), (b * b).sum(1); w = .5 * np.arctan2(2 * ab, aa - bb)[:, None]; u, v = np.cos(w) * a + np.sin(w) * b, np.cos(w) * b - np.sin(w) * a       # two half axes that stand upright on each other
        lu, lv = np.maximum(np.linalg.norm(u, axis=1), 1e-6), np.maximum(np.linalg.norm(v, axis=1), 1e-6); u, v = u / lu[:, None] @ turn.T, v / lv[:, None] @ turn.T; n = cross(u, v); v = cross(n, u)
        return dict(place=(p @ turn.T * size).astype(np.float32), size=(np.stack([lu, lv, thick], 1) * size).astype(np.float32), turn=quaternions(np.stack([u, v, n], 2)), colour=c.clip(0, 1).astype(np.float32), solid=s.astype(np.float32))


def quaternions(m):
    """Turns (n, 3, 3) as w x y z."""
    a = lambda i, j: m[:, i, j]; d = np.stack([1 + a(0, 0) + a(1, 1) + a(2, 2), 1 + a(0, 0) - a(1, 1) - a(2, 2), 1 - a(0, 0) + a(1, 1) - a(2, 2), 1 - a(0, 0) - a(1, 1) + a(2, 2)], 1); k = d.argmax(1); x, y, z, X, Y, Z = a(2, 1) - a(1, 2), a(0, 2) - a(2, 0), a(1, 0) - a(0, 1), a(1, 2) + a(2, 1), a(0, 2) + a(2, 0), a(0, 1) + a(1, 0)
    q = np.stack([np.stack([d[:, 0], x, y, z], 1), np.stack([x, d[:, 1], Z, Y], 1), np.stack([y, Z, d[:, 2], X], 1), np.stack([z, Y, X, d[:, 3]], 1)], 1)[np.arange(len(m)), k]; return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def surface(out, t, on, keep, colour, solid, q, wide=.62, firm=.98):
    """One splat for each pixel of a surface."""
    N = len(t); h = 2 / N; g = ((np.arange(N) + .5) * h - 1).astype(np.float32); jump = JUMP * (SIDE / N) ** .7; n, k = beside(t, on, t[None]); d = (n - t) * np.float32([1, -1, 1, -1])[:, None, None]; k = k & (np.abs(d) < jump); d = d * k; gx, gy = (d[i:i + 2].sum(0) / np.maximum(k[i:i + 2].sum(0), 1) for i in (0, 2))
    ys, xs = np.nonzero(keep); x, y, t, gx, gy = g[xs], g[ys], t[ys, xs], gx[ys, xs], gy[ys, xs]; f = h * (1 - q * t); X, Y = x * q, y * q
    out.add(lift(t, x, y, q), wide * np.stack([f - X * gx, Y * gx, gx], 1), wide * np.stack([-X * gy, -f + Y * gy, gy], 1), THIN * h, colour[ys, xs], firm * (solid[ys, xs] if isinstance(solid, np.ndarray) else solid))


def stickers(out, t, on, much, colour, clean, q, wide=.62, most=.015):
    """The photo's own colours along the outline, for whoever looks from the front: small flat discs that face the photo and lie closely before the surface. The surface itself has the cleaned colours there, because it goes round the side; from the side these thin discs can hardly be seen. Without them an eye close to the outline fades in the front view too. Not where the photo is brighter than the cleaned colour: that is a white edge of the cut-out, and from the side it would be a light seam."""
    much = much * (1 - (colour - clean).mean(-1) / .03).clip(0, 1); N = len(t); h = 2 / N; g = ((np.arange(N) + .5) * h - 1).astype(np.float32); ys, xs = np.nonzero(on & (much > .05))
    if not len(ys): return
    n, k = beside(t, on, t[None]); up = np.where(k, n - t, 0).max(0)[ys, xs].clip(0, most) + .3 * h; x, y, d = g[xs], g[ys], t[ys, xs] + up; f, o = wide * h * (1 - q * d), np.zeros(len(ys), np.float32); out.add(lift(d, x, y, q), np.stack([f, o, o], 1), np.stack([o, -f, o], 1), .15 * h, colour[ys, xs], .98 * (much[ys, xs] / .3).clip(0, 1))


def walls(out, sign, t, mid, stop, hidden, on, colour, other, across, q, firm=.98):
    """Where a surface ends, a wall goes down from it to what is behind. across: the colours on the other side of the figure; at the outline both meet halfway. sign -1: for the back, which is a front seen in a mirror."""
    N = len(t); h = 2 / N; g = ((np.arange(N) + .5) * h - 1).astype(np.float32); jump = JUMP * (SIDE / N) ** .7; t, mid, stop, q = sign * t, sign * mid, sign * stop, sign * q; n, k = beside(t, on, mid[None]); deep = np.maximum(t - n, 0) * ((t - n > jump) | ~k); ys, xs = np.nonzero((deep.max(0) > 0) & on)
    if not len(ys): return
    rim = (~k[:, ys, xs]).any(0); deep, n, t0, stop, hid, x, y = deep[:, ys, xs], n[:, ys, xs], t[ys, xs], stop[ys, xs], hidden[ys, xs] > .5, g[xs], g[ys]; low = np.minimum(n, np.where(deep > 0, n, t0)).min(0); low = np.where(hid, np.maximum(low, np.minimum(stop, t0)), low); long = np.maximum(t0 - low, 0)
    e = np.stack([deep[0] - deep[1], deep[2] - deep[3]], 1) + 1e-9; e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12); c0 = colour[ys, xs]; c1 = np.where(hid[:, None], other[ys, xs], np.where(rim[:, None], (c0 + across[ys, xs]) / 2, c0)); o = np.zeros_like(long); turn = np.float32([1, 1, sign]); full = long > .3 * h / WALL
    for j in range(WALL):
        s = full | (j == WALL // 2); u = (j + .55) / (WALL - .5); d = t0 - u * long; f = 1 - q * d       # a wall that is hardly there needs one splat only
        out.add((lift(d, x, y, q) * turn)[s], (.7 * np.stack([-e[:, 1] * h * f, -e[:, 0] * h * f, o], 1))[s], (.6 * np.stack([o, o, long / WALL + .3 * h], 1) * turn)[s], THIN * h, (c0 + u * (c1 - c0))[s], firm)


def splats(maps, square, mask, front=384, room=1.2, most=None):
    """The figure, standing upright. maps: the answers of the network; square, mask: from prepare, any size. If it has more than `most` splats, only their number."""
    m = {k: v[0] for k, v in maps.items()}; q, pitch = float(m["q"]), np.radians(float(m["pitch"])); one = lambda k, i=0: m[k][i].astype(np.float32); many = lambda k: m[k].transpose(1, 2, 0).astype(np.float32); alpha = np.asarray(mask, np.float32) / 255; rgb = np.asarray(square, np.float32) / 255
    on = cv2.resize(alpha, (SIDE, SIDE), interpolation=cv2.INTER_AREA) > .5
    if on.sum() < 50: raise ValueError("no subject found")
    ys, xs = nearest(on); full = {k: one(k)[ys, xs] for k in ("front", "back", "near", "far", "hidden")}; out = Parts(); hid = full["hidden"] * on; full.update({k: settle(full[k], on, 4 * JUMP) for k in ("front", "back")}, **{k: settle(full[k], on & (hid > .1), JUMP) for k in ("near", "far")})
    # the front: finer, with the photo's own colours. The network's answer "join", how far walls go, is not used: where it was too small, one could look into the body through a slit
    N = front; a = cv2.resize(alpha, (N, N), interpolation=cv2.INTER_AREA); fine = {k: larger(v, N, JUMP / 2 if k in ("front", "back", "near") else None) for k, v in full.items()}; big = a > .5; photo = cv2.resize(rgb, (N, N), interpolation=cv2.INTER_AREA) / np.maximum(a, .5)[..., None]
    # along the outline of thick parts the colours come from a little further inside: there they are stretched over the whole side. As inner() in train_student_figure.py
    seen, much = photo, np.zeros((N, N), np.float32); deep = 3 * N / SIDE; core = far(np.pad(big, 1))[1:-1, 1:-1] > deep
    if core.any(): ys, xs = nearest(core); soft = blur(photo * core[..., None], 1.5) / np.maximum(blur(core, 1.5), 1e-3)[..., None]; wide = cv2.dilate((fine["front"] - fine["back"]) * big, np.ones((2 * int(deep) + 1,) * 2, np.uint8)); much = ((wide - .06) / .06).clip(0, 1) * ((far(~core) <= 1.5 * deep) & ~core); f, b = soft[ys, xs], larger(many("c_back"), N); f = f + (b - f) * (((np.abs(f - b).mean(-1) - .07) / .07).clip(0, 1) * ((wide - .16) / .1).clip(0, 1))[..., None]; photo = photo + (f - photo) * much[..., None]
    c_back, c_near, c_far = many("c_back"), many("c_near"), many("c_far"); surface(out, fine["front"], big, big, photo, 1., q); stickers(out, fine["front"], big, much, seen, photo, q); walls(out, 1, fine["front"], (fine["front"] + fine["back"]) / 2, fine["near"], fine["hidden"], big, photo, larger(c_near, N), larger(c_back, N), q)
    surface(out, full["back"], on, on, c_back, 1., q); walls(out, -1, full["back"], (full["front"] + full["back"]) / 2, full["far"], hid, on, c_back, c_far, larger(photo, SIDE), q)
    for k, c in (("near", c_near), ("far", c_far)): surface(out, full[k], on & (hid > .1), on & (hid > .1), c, hid, q)
    count = sum(len(p[0]) for p in out.all)
    if most and count > most: return count
    c, s = np.cos(pitch), np.sin(pitch); return out.scene(np.array([[1, 0, 0], [0, c, s], [0, -s, c]], np.float32), room / 2)     # in splat.py a figure is about 1 large


class Figure:
    def __init__(self, model="figure", quick=False):
        """quick: as the network draws it, without student_figure_sides.py. Takes about a third of the time, and the sides and the back are worse."""
        self.model, self.quick = model, quick
        if not student_core.file_of(model).exists(): raise SystemExit(f"{student_core.file_of(model)} is missing")
        if student_core.STAY > 2: net(model)        # the largest one first, because loading takes three times its memory for a moment

    def look(self, square, mask):
        """The surfaces that the network sees in the prepared square."""
        x = cv2.resize(np.asarray(square), (SIDE, SIDE), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)[None].astype(np.float32) / 255; m = cv2.resize(np.asarray(mask), (SIDE, SIDE), interpolation=cv2.INTER_AREA)[None, None].astype(np.float32) / 255; return dict(zip(NAMES, run(self.model, x, m)))

    def __call__(self, picture, front=None, whole=True):
        """front: how fine it is. Without a number 384, or less when the figure would need more than MOST splats. whole: give a cut-off 奶蛙 its lower body. Afterwards self.remark says what was added or is missing, or nothing."""
        im = [ImageOps.exif_transpose(picture) if isinstance(picture, Image.Image) else upright(picture)]; self.remark = ""; by_hand = clear(im[0]); self.cut = subject(im.pop()); other = self.cut.info.get("naiwa") is False      # the picture is not kept here: a photo from a phone is large
        if whole and not by_hand and not other: self.cut, self.remark = body.complete(self.cut)      # somebody who cut it out by hand often left no room around it: that says nothing
        if other: self.remark = "no 奶蛙 was found, so this is a figure of what stands in front"
        self.square, self.mask = prepare(self.cut); return self.make(front)

    def make(self, front=None):
        """The figure for self.square and self.mask."""
        self.maps = self.look(self.square, self.mask)
        build = lambda front, most=None: splats(self.maps, self.square, self.mask, front, most=most)
        if not self.quick:
            from student_figure_sides import Sides, Thin
            try: build = Sides(self.maps, self.square, self.mask).figure
            except Thin: pass      # no body comes out of a thread, so it stays as the network draws it
        scene = build(front or 384, None if front else MOST)
        if isinstance(scene, int): less = 1 - (scene - .98 * MOST) / ((np.asarray(self.mask) > 127).mean() * 384 ** 2); scene = build(max(256, int(192 * max(less, 0) ** .5) * 2))      # the front loses as many as there are too many
        return scene


# ---------------------------------------------------------------- the files, the same as those of splat.py

def multiply(a, b):
    """First turn b, then turn a (quaternions, w x y z)."""
    aw, ax, ay, az = np.moveaxis(a, -1, 0); bw, bx, by, bz = np.moveaxis(b, -1, 0); return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def in_file(s, least=.02):
    """The scene as files want it: y down, larger, the most visible splats first, without the nearly invisible ones."""
    keep = np.nonzero(s["solid"] > least)[0]; size = np.maximum(s["size"], 1e-9); keep = keep[np.argsort(-s["solid"][keep] * np.exp(np.log(size[keep]).sum(1) * 2 / 3), kind="stable")]; s = {k: v[keep] for k, v in s.items()}
    return dict(place=s["place"] * np.float32([1, -1, -1]) * WIDE, size=s["size"] * WIDE, turn=multiply(np.float32([[0, 1, 0, 0]]), s["turn"] / np.maximum(np.linalg.norm(s["turn"], axis=1, keepdims=True), 1e-12)), colour=s["colour"].clip(0, 1), solid=s["solid"])


def to_splat(scene):
    """The bytes of a .splat file, 32 for each splat."""
    s = in_file(scene); a = np.zeros(len(s["place"]), dtype=[("place", "<f4", 3), ("size", "<f4", 3), ("colour", "u1", 4), ("turn", "u1", 4)]); a["place"], a["size"] = s["place"], s["size"]; a["colour"] = np.round(np.concatenate([s["colour"], s["solid"][:, None]], 1) * 255); a["turn"] = np.round(s["turn"] * 128 + 128).clip(0, 255); return a.tobytes()


def to_ply(scene):
    """The bytes of a standard .ply file of 3D Gaussian splatting."""
    s = in_file(scene); solid = s["solid"].clip(1e-6, 1 - 1e-6); names = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    a = np.concatenate([s["place"], np.zeros_like(s["place"]), (s["colour"] - .5) / .28209479177387814, np.log(solid / (1 - solid))[:, None], np.log(s["size"]), s["turn"]], 1).astype("<f4")
    return ("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(a)}\n" + "".join(f"property float {n}\n" for n in names) + "end_header\n").encode() + a.tobytes()


def small(im): im = im.copy(); im.thumbnail((480, 480)); f = io.BytesIO(); im.save(f, "WEBP", quality=85); return "data:image/webp;base64," + base64.b64encode(f.getvalue()).decode()


def pages(items, folder):
    """The pages with everything in them: folder/index.html, and for more than ROW figures index2.html and so on. items: (name, picture from small). The figures come from folder/name.splat, one at a time: a whole folder of them would need gigabytes of memory."""
    here = Path(__file__).parent; text = (here / "splat_view.html").read_text(encoding="utf-8").replace("/*VIEWER*/", (here / "splat_view.js").read_text(encoding="utf-8"), 1); files = ["index.html"] + [f"index{i}.html" for i in range(2, -(-len(items) // ROW) + 1)]
    for i, file in enumerate(files):
        some = items[i * ROW:(i + 1) * ROW]; start, end = text.replace("/*DATA*/[]", json.dumps([dict(name=n, photo=p) for n, p in some], ensure_ascii=False).replace("<", "\\u003c"), 1).split("<!--FIGURES-->", 1)
        with open(folder / file, "w", encoding="utf-8") as f:
            f.write(start)
            if len(files) > 1: f.write('<nav style="padding:0 16px 10px;background:var(--card)">Page ' + " ".join(f"<b>{k + 1}</b>" if k == i else f'<a href="{v}" style="color:inherit">{k + 1}</a>' for k, v in enumerate(files)) + "</nav>\n")
            for k, (name, _) in enumerate(some): f.write("\n" * (k > 0) + f'<script type="text/plain" id="figure{k}">' + base64.b64encode((folder / (name + ".splat")).read_bytes()).decode() + "</script>")
            f.write(end)


def open_folder(out, need):
    """Makes the folder for the figures. What cannot work says so before the work and not after it."""
    try: out.mkdir(parents=True, exist_ok=True); t = out / ".student_figure.try"; t.write_bytes(b""); t.unlink()
    except OSError as e: raise SystemExit(f"Nothing can be written into {out}: {e.strerror or e}")
    if shutil.disk_usage(out).free < need * 1e6: raise SystemExit(f"The disk is full: a figure in {out} needs about {need} MB")


def main():
    if "--best" in sys.argv[1:]: sys.argv.remove("--best"); import student_figure_best; return student_figure_best.main()      # a program of its own, with its own options
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("input", type=Path); p.add_argument("out", type=Path); p.add_argument("--front", type=int); p.add_argument("--as-it-is", action="store_true"); p.add_argument("--ply", action="store_true"); p.add_argument("--quick", action="store_true"); p.add_argument("--best", action="store_true"); p.add_argument("--model", default="figure", help="another .onnx file"); a = p.parse_args(); a.best and p.error("write --best in full"); a.front = a.front and min(512, max(256, a.front // 2 * 2))
    if not a.input.exists(): raise SystemExit(f"{a.input} does not exist")
    files = pictures(a.input)
    if not files: raise SystemExit(f"No pictures in {a.input}")
    if len(files) == 1: student_core.STAY = 1       # each network is needed once
    f, items, stems = Figure(a.model, a.quick), [], [x.stem.lower() for x in files]; open_folder(a.out, 25 if a.ply else 15)
    try:
        for x in files:
            t = time.time(); name = x.stem if stems.count(x.stem.lower()) == 1 else f"{x.stem}_{x.suffix[1:]}"     # a.jpg and a.png stay apart
            try: scene = f(x, a.front, not a.as_it_is)
            except (ValueError, OSError, Image.DecompressionBombError) as e: print(f"{x.name}: skipped, {e}", flush=True); continue
            b = to_splat(scene); (a.out / (name + ".splat")).write_bytes(b); a.ply and (a.out / (name + ".ply")).write_bytes(to_ply(scene)); items.append((name, small(f.cut))); print(f"{x.name} -> {a.out / (name + '.splat')} ({len(b) // 32:,} splats, {len(b) / 1e6:.1f} MB, {time.time() - t:.1f} s)" + (f". Note: {f.remark}" if f.remark else ""), flush=True)
    finally:    # also when somebody stops it halfway
        if items: pages(items, a.out); print(f"Open {a.out / 'index.html'} to see {'it' if len(items) == 1 else 'them'}")
    if not items: raise SystemExit("Nothing was made")


if __name__ == "__main__": main()
