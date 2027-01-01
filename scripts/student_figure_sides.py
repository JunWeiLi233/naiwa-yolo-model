"""For student_figure.py, its normal way: one closed figure with decided sides and a decided back. Needs no network of its own.

The network behind student_figure.py is unsure of what the photo does not show. So its figure has a frayed outline and streaks at the sides, and behind, skin and clothes run into each other. --quick leaves it like that. Here
  1. the figure is drawn from four sides, seen from far away (Sides)
  2. the four views become one closed body: what any of them has seen as empty is empty (field, nets)
  3. every hidden place chooses one of the photo's own colours instead of a mixture (palette, decide)
  4. the photo lies on the front like a skin, so the front is as sharp as before (Sides.figure)
The shape of the sides is still the one that the network guessed. Places are (x, y up, z towards the photo)."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import student_figure as R       # student_figure.py loads this file only when it makes a figure, so the two do not wait for each other

SIDE, CELLS = R.SIDE, 192        # pixels of the four views, and cells of the body across
BOX = 1.75                       # how much of the views (they go from -1 to 1) the figure fills
YAWS = (0, 90, 180, 270)         # front, left side, back, right side
LIGHT = np.float32([.6, 1, 1])   # shading changes the lightness of a colour: it counts less


class Thin(ValueError): pass     # the figure is as thin as a thread: it falls through the cells


# ---------------------------------------------------------------- draws splats on the processor

def matrix(q):
    """Quaternions (w x y z) as turns."""
    w, x, y, z = np.moveaxis(q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12), -1, 0); return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def facing(yaw): a = np.radians(yaw); c, s = np.cos(a), np.sin(a); return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], np.float32)       # the eye at yaw degrees. 0: in front, 90: the figure's left side


def draw(place, form, colour, solid, turn, N, far=None, reach=2.6, most=40):
    """form: the three half axes of every splat as columns; turn: rows = right, up, towards the eye. far: how far away the eye is (None: from infinitely far). Returns colour * cover, cover, and how near every pixel is."""
    p = place @ turn.T; M = turn @ form; t = p[:, 2]; k = N / 2; x, y = p[:, 0], -p[:, 1]; A, B = M[:, 0], -M[:, 1]
    if far is not None: f = far / np.maximum(far - t, .01); A, B = (A + (x / far * f)[:, None] * M[:, 2]) * f[:, None], (B + (y / far * f)[:, None] * M[:, 2]) * f[:, None]; x, y = x * f, y * f
    x, y, A, B = x * k + N / 2, y * k + N / 2, A * k, B * k; xx, xy, yy = (A * A).sum(1) + .1, (A * B).sum(1), (B * B).sum(1) + .1; det = xx * yy - xy * xy
    rx, ry = (np.ceil(reach * np.sqrt(v)).clip(1, most).astype(np.int32) for v in (xx, yy)); ok = (solid > .01) & (x > -rx) & (x < N + rx) & (y > -ry) & (y < N + ry); order = np.argsort(t, kind="stable")[::-1]; rank = np.empty(len(t), np.int32); rank[order] = np.arange(len(t), dtype=np.int32); who, pix, w = [], [], []; key = rx * 1000 + ry
    a, b, c = yy / det, -xy / det, xx / det; x, y, a, b, c, S = (v.astype(np.float32) for v in (x, y, a, b, c, solid)); ids = np.flatnonzero(ok); ids = ids[np.argsort(key[ids], kind="stable")]
    for i in np.split(ids, np.flatnonzero(np.diff(key[ids])) + 1):      # splats of the same size together
        if not len(i): continue
        kx, ky = rx[i[0]], ry[i[0]]; dy, dx = (g.ravel() for g in np.meshgrid(np.arange(-ky, ky + 1), np.arange(-kx, kx + 1), indexing="ij"))
        for i in np.array_split(i, max(1, len(i) * len(dx) // 2_000_000)):
            fx, fy = np.floor(x[i]), np.floor(y[i]); ex, ey = dx[None] + (fx + .5 - x[i])[:, None], dy[None] + (fy + .5 - y[i])[:, None]; X, Y = fx.astype(np.int32)[:, None] + dx, fy.astype(np.int32)[:, None] + dy; q = a[i][:, None] * ex * ex + 2 * b[i][:, None] * ex * ey + c[i][:, None] * ey * ey
            m = (q < reach * reach) & (X >= 0) & (X < N) & (Y >= 0) & (Y < N); n = np.nonzero(m)[0]; who.append(i[n].astype(np.int32)); pix.append((Y[m] * N + X[m]).astype(np.int32)); w.append((S[i][n] * np.exp(-.5 * q[m])).astype(np.float32))
    if not sum(map(len, who)): return np.zeros((N, N, colour.shape[1]), np.float32), np.zeros((N, N), np.float32), np.zeros((N, N), np.float32)
    who, pix, w = (np.concatenate(v) for v in (who, pix, w)); o = np.argsort(pix.astype(np.int64) * len(t) + rank[who]); who, pix, w = who[o], pix[o], w[o].clip(0, .995)
    clear = np.cumsum(np.log1p(-w), dtype=np.float64); start = np.r_[True, pix[1:] != pix[:-1]]; before = np.r_[0., clear[:-1]]; T = np.exp(before - before[np.flatnonzero(start)][np.cumsum(start) - 1]); v = (w * T).astype(np.float32); cover = np.bincount(pix, v, N * N).astype(np.float32)
    # how near: where half of the light has been stopped, so that no place lies between an arm and the body
    half = (1 - T * (1 - w)) >= .5 * cover[pix]; first = np.flatnonzero(half & np.r_[True, ~half[:-1] | start[1:]]); near = np.zeros(N * N, np.float32); near[pix[first][::-1]] = t[who[first]][::-1]
    return np.stack([np.bincount(pix, v * colour[who, j], N * N).reshape(N, N).astype(np.float32) for j in range(colour.shape[1])], -1), cover.reshape(N, N).clip(0, 1), near.reshape(N, N)


# ---------------------------------------------------------------- four views become one closed body

def field(views, N, width=3.):
    """How far outside each cell is (y down, z, x), from -1 (inside) to 1: what any view has seen as empty is empty. views: (cover, near) with N pixels, in the order of YAWS."""
    h = 2 / N; g = ((np.arange(N) + .5) * h - 1).astype(np.float32); F = np.full((N, N, N), -1, np.float32); c = lambda d: (d / (width * h)).clip(-1, 1)
    for k, (a, t) in enumerate(views):
        t = np.where(a > .5, t, -9).astype(np.float32)
        if k == 0: e = c(g[None, :, None] - t[:, None, :])
        elif k == 1: e = c(g[None, None, :] - t[:, ::-1][:, :, None])
        elif k == 2: e = c(-g[None, :, None] - t[:, ::-1][:, None, :])
        else: e = c(-g[None, None, :] - t[:, :, None])
        np.maximum(F, e, out=F); del e
    return F


def smooth(F, s=1.):
    k = 2 * int(2.5 * s + .5) + 1; w = cv2.getGaussianKernel(k, s).astype(np.float32); N = len(F); G = np.empty_like(F)
    for i in range(N): G[i] = cv2.sepFilter2D(F[i], -1, w, w, borderType=cv2.BORDER_REPLICATE)
    return cv2.sepFilter2D(G.reshape(N, -1), -1, np.ones((1, 1), np.float32), w, borderType=cv2.BORDER_REPLICATE).reshape(F.shape)


def nets(F):
    """The surface F = 0: one point in every cell that it crosses, and which way is outwards there."""
    N = len(F); S = F < 0; cells, points = [], []
    for ax in range(3):
        a, b = (tuple(v if i == ax else slice(None) for i in range(3)) for v in (slice(None, -1), slice(1, None))); i = np.stack(np.nonzero(S[a] != S[b]), 1); j = i.copy(); j[:, ax] += 1; u, v = F[tuple(i.T)], F[tuple(j.T)]; p = i.astype(np.float32); p[:, ax] += u / (u - v); o = [k for k in range(3) if k != ax]
        for d in (0, -1):
            for e in (0, -1): c = i.copy(); c[:, o[0]] += d; c[:, o[1]] += e; cells.append(c); points.append(p)
    c, p = np.concatenate(cells), np.concatenate(points); ok = ((c >= 0) & (c < N - 1)).all(1); c, p = c[ok], p[ok]
    if not len(p): raise Thin("too thin for a body")
    key = c[:, 0].astype(np.int64) * N * N + c[:, 1] * N + c[:, 2]; own, i, n = np.unique(key, return_inverse=True, return_counts=True); p = np.stack([np.bincount(i, p[:, k], len(own)) / n for k in range(3)], 1)
    def at(q):
        q = q.clip(0, N - 1.001); i = q.astype(np.int32); f = (q - i).astype(np.float32); out = 0
        for d in np.ndindex(2, 2, 2): out = out + F[tuple((i + d).T)] * np.prod(np.where(np.array(d) > 0, f, 1 - f), 1)
        return out
    e = np.eye(3); n = np.stack([at(p + e[k]) - at(p - e[k]) for k in range(3)], 1); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6); to = lambda v, s, m: np.stack([v[:, 2] * s + m, -(v[:, 0] * s + m), v[:, 1] * s + m], 1).astype(np.float32); h = 2 / N; return to(p, h, h / 2 - 1), to(n, 1, 0)


def outward(c, a, inside=1):
    """Colours that also go on outside of the figure, so that no ground is mixed in at the outline."""
    on = cv2.erode((a > .6).astype(np.uint8), np.ones((3, 3), np.uint8), iterations=inside)
    if not on.any(): on = (a > .5).astype(np.uint8)
    c = c / np.maximum(a, .5)[..., None]
    if not on.any(): return c.astype(np.float32)
    _, l = cv2.distanceTransformWithLabels(1 - on, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(on); at = np.zeros(l.max() + 1, int); at[l[y, x]] = np.arange(len(y)); i = at[l]; return c[y[i], x[i]].astype(np.float32)


def sample(im, u, v):
    """The values of a picture at the places u, v: (points, channels)."""
    n = len(u); w = 1024; h = -(-n // w); box = lambda q: np.pad(q.astype(np.float32), (0, h * w - n)).reshape(h, w); return cv2.remap(im.astype(np.float32), box(u), box(v), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(h * w, -1)[:n]


def ahead(a, t): return cv2.dilate(np.where(a > .5, t, -9).astype(np.float32), np.ones((3, 3)))     # how near the figure is at most around every pixel, and -9 where it is not


def painted(p, n, views, sharp=4, gap=.02):
    """The colour of every point from the views that see it, mostly from the one that it faces. Points that nobody sees get what is around them."""
    total, much = np.zeros((len(p), 3), np.float32), np.zeros(len(p), np.float32)
    for (c, a, t), y in zip(views, YAWS): N = len(a); T = facing(y); q = p @ T.T; u, v = (q[:, 0] + 1) * N / 2 - .5, (1 - q[:, 1]) * N / 2 - .5; f = (n @ T[2]).clip(0, 1); see = ((q[:, 2] - sample(ahead(a, t), u, v)[:, 0] + 2 * gap) / gap).clip(0, 1); k = f ** sharp * see + 1e-7 * f; total += sample(outward(c, a), u, v) * k[:, None]; much += k
    return around_it(p, total / np.maximum(much, 1e-12)[:, None], (much / .02).clip(0, 1))


def around_it(p, c, sure):
    """Where a point is not sure of its colour: the mean of the sure ones close by, from fine to coarse cells."""
    out, have = c * sure[:, None], sure.copy()
    for n in (128, 64, 32, 16, 8, 4):
        k = ((p + 1) / 2 * n).astype(np.int64).clip(0, n - 1); k = k[:, 0] * n * n + k[:, 1] * n + k[:, 2]; _, i = np.unique(k, return_inverse=True); w = np.bincount(i, sure); m = np.stack([np.bincount(i, sure * c[:, j]) for j in range(c.shape[1])], 1) / np.maximum(w, 1e-6)[:, None]; g = (1 - have) * (w[i] > .5); out += g[:, None] * m[i]; have += g
    return (out / np.maximum(have, 1e-6)[:, None]).clip(0, 1).astype(np.float32)


def discs(n, h, wide=.68):
    """The two half axes of a round flat splat that lies on the surface."""
    o = np.where(np.abs(n[:, :1]) < .7, np.float32([[1, 0, 0]]), np.float32([[0, 1, 0]])); a = np.cross(n, o); a /= np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-6); b = np.cross(n, a); return a * wide * h, b * wide * h


def keep_front(views, thin=.03):
    """What the photo shows stays: from behind the outline is that of the photo too, and no side view may take away what the front has (a hand, a cup)."""
    N = SIDE; (_, a, t), vs = views[0], [list(v) for v in views]; on = a > .5; vs[2][1] = np.where(on[:, ::-1], 1., vs[2][1] * (vs[2][1] < .5)).astype(np.float32); ys, xs = np.nonzero(on); t = t[ys, xs]
    for d in np.arange(0, thin, 1 / N):      # the front as a thin sheet, seen from both sides
        x = (xs + .5) * 2 / N - 1; z = t - d; i = ((z + 1) / 2 * N).astype(int).clip(0, N - 1)
        for k, col, near in ((1, N - 1 - i, x), (3, i, -x)):
            top = np.full((N, N), -9, np.float32); np.maximum.at(top, (ys, col), near.astype(np.float32)); c, a, u = vs[k]; has = top > -9; new = has & (a < .5)
            vs[k] = [c, np.where(new if d else has, np.float32(1), a), np.where(new, top, u) if d else np.where(has, np.maximum(np.where(a < .5, np.float32(-9), u), top), u)]
    return [tuple(v) for v in vs]


def heels(p, views, much=.14, high=.17):
    """How far back each point of the body goes. The network lets nearly every figure stand on its toes: on 467 lessons the lowest part ended .11 too far in front. What the photo shows does not move."""
    (_, a, t), b = views[0], views[2]; N = len(a); ys = np.nonzero((a > .5).sum(1) > 2)[0]
    if not len(ys): return np.zeros(len(p), np.float32)
    low, tall = 1 - (ys[-1] + 1) * 2 / N, (ys[-1] + 1 - ys[0]) * 2 / N; v = (1 - p[:, 1]) * N / 2 - .5; zf = sample(ahead(a, t), (p[:, 0] + 1) * N / 2 - .5, v)[:, 0]; zb = -sample(ahead(b[1], b[2]), (1 - p[:, 0]) * N / 2 - .5, v)[:, 0]
    w = ((zf - p[:, 2]) / np.maximum(zf - zb, .05)).clip(0, 1) * (zf > -5) * (zb < 5); w = ((w - .1) / .9).clip(0, 1); return much * (1 - (p[:, 1] - low) / tall / high).clip(0, 1) * w


# ---------------------------------------------------------------- hidden places choose one of the photo's own colours

def lab(c): return cv2.cvtColor(np.ascontiguousarray(c.reshape(1, -1, 3).clip(0, 1).astype(np.float32)), cv2.COLOR_RGB2LAB)[0]


def parts(x, on, g, wide=2, least=12):
    """Which colours belong to one part: one looks like the other in a stronger or weaker light, or where they meet in the photo, one flows softly into the other. A real edge is a step. Returns the number of the part for every colour."""
    of = np.arange(len(g)); ray = g / LIGHT + [16, 0, 0]; ray /= np.linalg.norm(ray, axis=1, keepdims=True)      # more light makes lightness + 16 and both colour numbers of Lab larger by the same factor
    l = np.linalg.norm(x[:, :, None] - g, axis=-1).argmin(-1); l[~on] = -1
    for i in range(len(g)):
        for j in range(i):
            step, e = [], np.linalg.norm(g[i] - g[j])
            if np.degrees(np.arccos(min(ray[i] @ ray[j], 1))) + e / 2 < 22.4: of[of == of[i]] = of[j]; continue      # a hard edge between them would be a stain on the skin
            for ax in (0, 1): k = np.moveaxis(l, ax, 0); v = np.moveaxis(x, ax, 0); n = len(k); a, b = k[wide:n - wide - 1], k[wide + 1:n - wide]; meet = ((a == i) & (b == j)) | ((a == j) & (b == i)); ok = (k[:n - 2 * wide - 1] >= 0) & (k[2 * wide + 1:] >= 0); step.append(np.linalg.norm(v[2 * wide + 1:] - v[:n - 2 * wide - 1], axis=-1)[meet & ok] / e)
            step = np.concatenate(step)
            if len(step) >= least and np.median(step) < (.9 if e < 22 else .5 if e < 40 else 0): of[of == of[i]] = of[j]
    return np.unique(of, return_inverse=True)[1]


def palette(square, mask, most=8, near=17., least=.006):
    """The clearly different colours of the photo: as Lab with less lightness, as RGB, and the part of each. Only even places count (in a busy picture the evenest 30%), and no colour that is a mixture of two others. None: there is too little to see."""
    N = 192; m, s = (cv2.resize(np.asarray(v), (N, N), interpolation=cv2.INTER_AREA) for v in (mask, square)); s = cv2.medianBlur(s, 3).astype(np.float32) / 255; on = m > 250; x = lab(s).reshape(N, N, 3) * LIGHT; ring = np.ones((3, 3), np.uint8); rough = np.sqrt(sum((cv2.dilate(x[..., i], ring) - cv2.erode(x[..., i], ring)) ** 2 for i in range(3))); even = on & (cv2.erode(on.astype(np.uint8), ring) > 0); even &= rough < max(9, np.quantile(rough[even], .3) if even.any() else 0)
    if even.sum() < 200: even = on
    if even.sum() < 50: return None
    whole = x; c, x = s[even], x[even]; cv2.setRNGSeed(0); _, l, m = cv2.kmeans(x, min(16, len(x)), None, (3, 30, .5), 3, cv2.KMEANS_PP_CENTERS); n = np.bincount(l[:, 0], minlength=len(m)).astype(float); groups = [[i] for i in range(len(m)) if n[i]]; mean = lambda k: (m[k] * n[k, None]).sum(0) / n[k].sum()
    while len(groups) > 1:      # the nearest two become one, as long as they are alike
        g = np.stack([mean(k) for k in groups]); d = np.linalg.norm(g[:, None] - g[None], axis=-1) + 1e9 * np.eye(len(g)); i, j = sorted(np.unravel_index(d.argmin(), d.shape))
        if d[i, j] > near and len(groups) <= most: break
        groups[i] += groups[j]; del groups[j]
    groups = [k for k in groups if n[k].sum() / n.sum() > least]
    for k in sorted(groups, key=lambda k: n[k].sum())[:-2]:
        rest = [mean(j) for j in groups if j is not k]; p = mean(k); big = [n[j].sum() for j in groups if j is not k]
        for i in range(len(rest)):
            for j in range(i):
                e = rest[j] - rest[i]; t = float((p - rest[i]) @ e / max(e @ e, 1e-6))
                if k in groups and .2 < t < .8 and np.linalg.norm(rest[i] + t * e - p) < 14 and n[k].sum() < .25 * min(big[i], big[j]) + .02 * n.sum(): groups.remove(k)
    of = np.full(len(m), -1)
    for i, g in enumerate(groups): of[g] = i
    l = of[l[:, 0]]; r = range(len(groups)); g = np.stack([x[l == i].mean(0) for i in r]); return g, np.stack([np.median(c[l == i], 0) for i in r]).astype(np.float32), parts(whole, on, g)


class Grid:
    """Values of points, spread to what is close by."""
    def __init__(self, p, n=96): self.n = n; q = (p + 1) / 2 * n - .5; i = np.floor(q).astype(np.int64).clip(0, n - 2); f = (q - i).clip(0, 1).astype(np.float32); self.corners = [((i + d) @ [n * n, n, 1], np.prod(np.where(np.array(d) > 0, f, 1 - f), 1)) for d in np.ndindex(2, 2, 2)]

    def blur(self, v, s):
        """The mean of v (points, k) around every point, s cells wide."""
        n, out = self.n, []; k = 2 * int(2.5 * s + .5) + 1; w = cv2.getGaussianKernel(k, s).astype(np.float32)
        for c in v.T:
            g = sum(np.bincount(j, f * c, n ** 3) for j, f in self.corners).astype(np.float32).reshape(n, n, n); g = cv2.sepFilter2D(g.reshape(n, -1), -1, np.ones((1, 1), np.float32), w, borderType=cv2.BORDER_CONSTANT).reshape(n, n, n)
            for z in range(n): g[z] = cv2.sepFilter2D(g[z], -1, w, w, borderType=cv2.BORDER_CONSTANT)
            g = g.ravel(); out.append(sum(g[j] * f for j, f in self.corners))
        return np.stack(out, 1)


def linked(on, start):
    """Which cells of a body hang together with those of start."""
    now = on & start
    while True:
        old = now; now = old.copy()
        for k in range(3): a, b = np.moveaxis(now, k, 0), np.moveaxis(old, k, 0); a[1:] |= b[:-1]; a[:-1] |= b[1:]
        now &= on
        if (now == old).all(): return now


def doubtful(p, mine, known, pure, N=32):
    """Places of one part in pieces that do not hang together with what the photo shows of this part, and whose own colours hardly look like it: a guess that would be a stain. mine: the places of this part, pure: how much each looks like it."""
    at = tuple(((p + 1) / 2 * N).astype(int).clip(0, N - 1).T); cells = lambda k: (np.bincount(at[0][k] * N * N + at[1][k] * N + at[2][k], minlength=N ** 3) > 0).reshape(N, N, N); left = cells(mine); left &= ~linked(left, cells(mine & (known > .5))); out = np.zeros(len(p), bool)
    while left.any():
        one = np.zeros_like(left); one.flat[left.argmax()] = True; one = linked(left, one); left &= ~one; k = mine & one[at]
        if pure[k].mean() < .2: out |= k
    return out


def line(x, a, b): e = b - a; t = ((x - a) @ e / max(e @ e, 1e-6)).clip(0, 1); return t, np.linalg.norm(a + t[:, None] * e - x, axis=1)      # how far along from a to b, and how far beside


def decide(p, c, known, pal, wide=1.6, rounds=4, sharp=9., edge=.6, keep=.75):
    """p, c: points and their colours. known: how much the photo itself shows of them. Returns the colours, and hidden places have decided."""
    m, rgb, of = pal; x = lab(c) * LIGHT; n = of.max() + 1; d = np.linalg.norm(x[:, None] - m[None], axis=-1); near = np.stack([d[:, of == q].min(1) for q in range(n)], 1)
    for i in range(len(m)):      # light and shade of one part: everything between its colours belongs to it
        for j in range(i):
            if of[i] == of[j]: near[:, of[i]] = np.minimum(near[:, of[i]], line(x, m[i], m[j])[1])
    u = np.exp(-(near / sharp) ** 2 / 2)
    for i in range(len(m)):      # a colour between those of two parts is read as their mixture: both may be meant
        for j in range(i):
            if of[i] != of[j]: t, q = line(x, m[i], m[j]); f = np.exp(-(q / (.6 * sharp)) ** 2 / 2); u[:, of[i]] = np.maximum(u[:, of[i]], f * (1 - t)); u[:, of[j]] = np.maximum(u[:, of[j]], f * t)
    u += 1e-4; clear = (u.max(1) / u.sum(1)) * np.exp(-(near.min(1) / 14) ** 2 / 2); w = u / u.sum(1, keepdims=True); g = Grid(p)
    for _ in range(rounds): b = g.blur(w * (clear + .03)[:, None], wide); b /= np.maximum(b.sum(1, keepdims=True), 1e-9); w = u ** .5 * b ** 1.5; w /= np.maximum(w.sum(1, keepdims=True), 1e-9)       # every place listens to those around it
    hot = w.argmax(1)
    for q in range(n): w[doubtful(p, hot == q, known, np.exp(-(near[:, q] / 9) ** 2 / 2)), q] = 0
    hot = np.eye(n, dtype=np.float32)[w.argmax(1)]; h = g.blur(hot, edge); h /= np.maximum(h.sum(1, keepdims=True), 1e-9); h = h ** 3; h /= h.sum(1, keepdims=True); out = np.zeros_like(c)
    for q in range(n):      # every part has the photo's colour, and the soft light and shade of the places that are clearly of this part
        s = (np.exp(-(near[:, q] / 9) ** 2 / 2) * hot[:, q])[:, None]; base = (c * s).sum(0) / s.sum() if (of == q).sum() > 1 and s.sum() > 9 else rgb[of == q].mean(0); a, b = (g.blur(np.concatenate([(c - base) * s, s, hot[:, q, None]], 1), v) for v in (2., 7.)); out += h[:, q, None] * (base + (a[:, :3] + .3 * b[:, :3]) / (a[:, 3:4] + .3 * b[:, 3:4] + .15 * a[:, 4:] + .05 * b[:, 4:] + 1e-4))
    # where the photo beside it shows a colour that the palette does not have (a brown foot), the network's own colour stays
    odd = known * (near.min(1) > 14); s = g.blur(np.stack([odd, known], 1), 4.); stay = ((s[:, 0] / np.maximum(s[:, 1], 1e-6) - keep) / .2).clip(0, 1) * (s[:, 1] > 1e-4) * ((near.min(1) - 8) / 6).clip(0, 1); return c + (out - c) * ((1 - known) * (1 - stay))[:, None]


# ---------------------------------------------------------------- the figure

def inner(photo, a, thick, back, deep=3):
    """As in splats() of student_figure.py: along the outline of thick parts the colours come from a little further inside."""
    on = a > .5; core = R.far(np.pad(on, 1))[1:-1, 1:-1] > deep
    if not core.any(): return photo
    ys, xs = R.nearest(core); f = (R.blur(photo * core[..., None], 1.5) / np.maximum(R.blur(core, 1.5), 1e-3)[..., None])[ys, xs]; w = cv2.dilate((thick * on).astype(np.float32), np.ones((2 * deep + 1,) * 2, np.uint8)); much = ((w - .06) / .06).clip(0, 1) * ~core * (R.far(~core) <= deep + 2); f = f + (back - f) * (((np.abs(f - back).mean(-1) - .07) / .07).clip(0, 1) * ((w - .16) / .1).clip(0, 1))[..., None]; return photo + (f - photo) * much[..., None]


class Sides:
    """maps: the answers of the network; square, mask: from prepare, any size. Everything that does not depend on how fine the front is, is worked out once."""
    def __init__(self, maps, square, mask):
        self.square, self.mask = square, mask; self.views = keep_front(self.look(maps)); grow = lambda v: cv2.resize(v.astype(np.float32), (CELLS, CELLS), interpolation=cv2.INTER_AREA); F = field([(grow(a), grow(np.where(a > .5, t, 0)) / np.maximum(grow(a > .5), 1e-3)) for _, a, t in self.views], CELLS); G = smooth(F, .8)
        thin = (F < -.25) & (G > -.1); G[thin] = F[thin]; self.p, self.n = nets(G); del F, G, thin      # thin parts (a tail, a strap) must not be smoothed away
        self.c = painted(self.p, self.n, self.views); self.pal = palette(square, mask)

    def look(self, maps):
        """The network's figure as splats() of student_figure.py makes it, but plainer, drawn from four sides."""
        m = {k: v[0] for k, v in maps.items()}; q = self.q = float(m["q"]); pitch = np.radians(float(m["pitch"])); c, s = np.cos(pitch), np.sin(pitch); self.upright = np.array([[1, 0, 0], [0, c, s], [0, -s, c]], np.float32); a, rgb = (cv2.resize(np.asarray(v), (SIDE, SIDE), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 for v in (self.mask, self.square)); on = a > .5
        if on.sum() < 50: raise ValueError("no subject found")
        ys, xs = R.nearest(on); full = {k: m[k][0].astype(np.float32)[ys, xs] for k in ("front", "back", "near", "far", "hidden")}; hid = full["hidden"] * on; J = R.JUMP; full.update({k: R.settle(full[k], on, 4 * J) for k in ("front", "back")}, **{k: R.settle(full[k], on & (hid > .1), J) for k in ("near", "far")}); self.front = full["front"]
        back, near, far = (m[k].transpose(1, 2, 0).astype(np.float32) for k in ("c_back", "c_near", "c_far")); photo = inner(rgb / np.maximum(a, .5)[..., None], a, full["front"] - full["back"], back); mid = (full["front"] + full["back"]) / 2; out = R.Parts()
        R.surface(out, full["front"], on, on, photo, 1., q); R.surface(out, full["back"], on, on, back, 1., q); R.walls(out, 1, full["front"], mid, full["near"], full["hidden"], on, photo, near, back, q); R.walls(out, -1, full["back"], mid, full["far"], hid, on, back, far, photo, q)
        for k, v in (("near", near), ("far", far)): R.surface(out, full[k], on & (hid > .1), on & (hid > .1), v, hid, q)
        s = out.scene(self.upright, 1); p = s["place"][s["solid"] > .3]; lo, hi = np.quantile(p, .005, 0), np.quantile(p, .995, 0); self.mid = (lo + hi) / 2; k = self.k = BOX / float((hi - lo).max()); place, form = (s["place"] - self.mid) * k, (matrix(s["turn"]) * s["size"][:, None]).astype(np.float32) * k; return [draw(place, form, s["colour"], s["solid"], facing(y), SIDE) for y in YAWS]

    def to_photo(self, p): return (p / self.k + self.mid) @ self.upright       # from the box of the four views to the space of the photo, as lift() of student_figure.py has it

    def figure(self, front=384, most=None, room=1.2, lift=.004):
        """The finished figure, standing upright. If it has more than `most` splats, only their number."""
        N, p, n, c, q = front, self.p, self.n, self.c, self.q; P, m = self.to_photo(p), n @ self.upright; h = 2 / CELLS / self.k; out = R.Parts(); away = 1 / max(q, 1e-3); small = lambda v: cv2.blur(v, (3, 3)); ring = np.ones((3, 3), np.uint8)
        form = np.stack([*discs(m, h), m * .3 * h], -1).astype(np.float32); cam = lambda v: draw(P, form, v, np.full(len(P), .98, np.float32), np.eye(3, dtype=np.float32), N, away); _, cover, t = cam(c); a, rgb = (cv2.resize(np.asarray(v, np.float32) / 255, (N, N), interpolation=cv2.INTER_AREA) for v in (self.mask, self.square)); on = a > .5
        # how near the front is: as the camera sees the body, and where the body has nothing, as the network said
        old = R.larger(self.front, N, R.JUMP / 2); have = on & (cover > .6); gap = R.far(~have) if have.any() else np.full((N, N), N, np.float32); lost = on & (gap > 6 * N / 384)
        if have.any(): ys, xs = R.nearest(have); old = np.where(lost, old, t[ys, xs])
        t = R.settle(np.where(have, t, old).astype(np.float32), on, 4 * R.JUMP); t = np.where(on, cv2.bilateralFilter(t, 5, .03, 2.), t)
        photo = rgb / np.maximum(a, .5)[..., None]; tidy = inner(photo, a, np.ones_like(a), photo, 7); photo = photo + (tidy - photo) * small(((photo - tidy).mean(-1) / .03).clip(0, 1))[..., None]      # a bright rim is what the cut-out left of the ground
        # the photo's own surface lies on the body where that faces the camera, and where the body has a hole
        gx, gy = (cv2.Sobel(t, cv2.CV_32F, *v, ksize=3) / 8 * N / 2 for v in ((1, 0), (0, 1))); face = 1 / np.sqrt(1 + gx * gx + gy * gy); core = R.far(np.pad(on, 1))[1:-1, 1:-1]; good = ((face - .4) / .25).clip(0, 1) * ((core - 1.5) / 3).clip(0, 1); good = np.where(lost, 1., cv2.erode(good.astype(np.float32), np.ones((3, 3)))); miss = on & (cover < .5) & (gap > 1); take = on & ((good > .5) | (cv2.dilate(miss.astype(np.uint8), ring) > 0))
        # at the outline and on steep sides the body itself takes the photo's colours, as far as the camera sees it
        f = 1 - q * P[:, 2]; u, v = (P[:, 0] / f + 1) * N / 2 - .5, (-P[:, 1] / f + 1) * N / 2 - .5; eye = np.stack([P[:, 0], P[:, 1], P[:, 2] - away], 1); eye /= np.linalg.norm(eye, axis=1, keepdims=True); turned = -(eye * m).sum(1); seen = ((turned - .12) / .2).clip(0, 1) * ((P[:, 2] - sample(ahead(on, t), u, v)[:, 0] + .035) / .015).clip(0, 1); c = c + (sample(outward(tidy * a[..., None], a, 3), u, v) - c) * seen[:, None]
        if self.pal is not None: c = decide(p, c, seen, self.pal)
        # where the front would still look different from the photo (a handle, the frame of glasses, fingers), the photo's surface lies on it too. rim: a bright edge that the cut-out left. many: small differences close together, such as the scales of a fish
        now = cam(c)[0] / np.maximum(cover, .5)[..., None]; off = small(np.abs(now - photo).mean(-1)); rim = (core < 9) & (small((photo - now).mean(-1)) > .025); many = (cv2.GaussianBlur(off * (core > 4), (0, 0), 5) > .02) & (face > .25) & (core > 4); more = on & ((off > .045) & (face > .12) | many) & (core > 1) & ~rim
        take |= (cv2.morphologyEx(more.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0) & on; take = on & (cv2.GaussianBlur(take.astype(np.float32), (0, 0), 1.6) > .5) | miss; R.surface(out, t + lift, on, take, photo, 1., q)
        # a hem right at the outline gets small discs. Not where the body moves back below (heels): there they would hang in the air under it
        back, close = heels(p, self.views), np.abs(sample(t, u, v)[:, 0] - P[:, 2]) < .03; loose = np.zeros((N, N), np.float32); np.maximum.at(loose, tuple(w[close].round().astype(int).clip(0, N - 1) for w in (v, u)), back[close]); loose = cv2.dilate(loose, np.ones((5, 5), np.uint8)) > .01
        R.stickers(out, t + lift, on, (((off - .05) / .05).clip(0, 1) * (on & ~take & ~rim & ~loose & (core <= 6) & (cover > .5))).astype(np.float32), photo, now, q)
        # the closed body. What lies just under the photo's surface goes away
        k = ~((sample(cv2.erode((take & (good > .9)).astype(np.float32), np.ones((5, 5))), u, v)[:, 0] > .9) & close & (m[:, 2] > .2)); out.add(self.to_photo((p - np.float32([[0, 0, 1]]) * back[:, None])[k]), *discs(m[k], h), .3 * h, c[k], .98)
        count = sum(len(v[0]) for v in out.all); return count if most and count > most else out.scene(self.upright, room / 2)
