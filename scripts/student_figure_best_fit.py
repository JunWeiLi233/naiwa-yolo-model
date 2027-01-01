"""For student_figure_best.py: brings a figure of student_figure_best_nets.py to its photo on a plain processor. What splat_fit.py does with a graphics chip and gradients is done here with numpy and OpenCV. The front then gets a skin of small splats with the photo's own pixels, as in student_figure.py."""
import math
import cv2, numpy as np
from PIL import Image


def box(a): y, x = np.where(a); return x.min(), y.min(), x.max() + 1, y.max() + 1


def lab(c):
    """Colours (0..1) as light, green-red and blue-yellow: numbers that differ as much as people see it."""
    c = np.clip(c, 0, 1); x = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92) @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / np.array([.9505, 1, 1.089]); f = np.where(x > .008856, np.cbrt(x), 7.787 * x + 16 / 116); return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def from_lab(c):
    """Back from splat_fit.lab to colours from 0 to 1."""
    y = (c[..., 0] + 16) / 116; f = np.stack([y + c[..., 1] / 500, y, y - c[..., 2] / 200], -1); x = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * [.9505, 1, 1.089]
    r = (x @ np.array([[3.2406, -.9689, .0557], [-1.5372, 1.8758, -.2040], [-.4986, .0415, 1.0570]])).clip(0, 1); return np.where(r > .0031308, 1.055 * r ** (1 / 2.4) - .055, 12.92 * r)


def yellow(p): turn = np.arctan2(p[..., 2], p[..., 1]); return (turn > .8) & (turn < 1.95) & (np.hypot(p[..., 1], p[..., 2]) > 10)


def skin_colour(front):
    """The places of the picture that show its skin, and the colour that most of them have (lab). Best on the head, because clothes can be yellow too."""
    a = np.asarray(front); own = a[..., 3] > 242; p = lab(a[own][:, :3] / 255); y, (y0, y1) = np.where(own)[0], box(own)[1::2]; head = p[y < y0 + round(.32 * (y1 - y0))]; head = head[yellow(head) & (head[:, 0] > 45)]; p = head if len(head) > .02 * len(p) else p[yellow(p)] if yellow(p).mean() > .04 else p; full = np.hypot(p[:, 1], p[:, 2])
    _, i, n = np.unique((p // [8, 6, 6]).astype(int), axis=0, return_inverse=True, return_counts=True); i = i.ravel(); return p, np.median(p[i == (n * np.bincount(i, full + 1) / n).argmax()], 0)


def dressed(front):
    """Somebody in clothes: hardly any skin below the head."""
    a = np.asarray(front); y = np.where((a[..., 3] > 127).any(1))[0]; low = a[int(y[0] + .5 * len(y)):y[-1]]; c = lab(low[low[..., 3] > 242][:, :3] / 255); most = skin_colour(front)[1]; turn = np.abs((np.arctan2(c[:, 2], c[:, 1]) - np.arctan2(most[2], most[1]) + np.pi) % (2 * np.pi) - np.pi); return ((turn < .45) & (np.hypot(c[:, 1], c[:, 2]) > .45 * np.hypot(*most[1:]))).mean() < .3


def matrix(q):
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0); return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).reshape(*q.shape[:-1], 3, 3)


def quaternion(m):
    """Turns (n, 3, 3) as w x y z, always from the largest part."""
    t = np.stack([1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2], 1 + m[:, 0, 0] - m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] + m[:, 1, 1] - m[:, 2, 2], 1 - m[:, 0, 0] - m[:, 1, 1] + m[:, 2, 2]], 1); k = t.argmax(1); a, b, c = m[:, 2, 1] - m[:, 1, 2], m[:, 0, 2] - m[:, 2, 0], m[:, 1, 0] - m[:, 0, 1]; d, e, f = m[:, 1, 0] + m[:, 0, 1], m[:, 0, 2] + m[:, 2, 0], m[:, 2, 1] + m[:, 1, 2]
    q = np.stack([np.stack(v, 1) for v in ((t[:, 0], a, b, c), (a, t[:, 1], d, e), (b, d, t[:, 2], f), (c, e, f, t[:, 3]))], 1)[np.arange(len(m)), k]; return (q / np.linalg.norm(q, axis=1, keepdims=True)).astype(np.float32)


def looking(yaw, pitch, roll, far):
    c, s = math.cos, math.sin; R = np.array([[c(roll), -s(roll), 0], [s(roll), c(roll), 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c(pitch), -s(pitch)], [0, s(pitch), c(pitch)]]) @ np.array([[c(yaw), 0, -s(yaw)], [0, 1, 0], [s(yaw), 0, c(yaw)]]); return R.astype(np.float32), np.array([0, 0, -far], np.float32)


class Drawn:
    """The splats on the pixels of one view, as splat_draw.py draws them: which splat touches which pixel, and how much of it is seen behind those in front of it."""
    def __init__(self, s, R, t, focal, size, off=(0., 0.), most=24, reach=2.5):
        self.size = size; p = s["place"] @ R.T + t; d = -p[:, 2]; ok = (d > .01) & (s["solid"] > .01); M = (matrix(s["turn"]) * s["size"][:, None]).transpose(0, 2, 1) @ R.T; u, v = p[:, 0] / np.maximum(d, .01), -p[:, 1] / np.maximum(d, .01); f = (focal / np.maximum(d, .01))[:, None]; A, B = f * (M[..., 0] + u[:, None] * M[..., 2]), f * (-M[..., 1] + v[:, None] * M[..., 2])
        xx, xy, yy = (A * A).sum(1) + .1, (A * B).sum(1), (B * B).sum(1) + .1; det = xx * yy - xy * xy; x, y = size / 2 + off[0] * size + focal * u, size / 2 + off[1] * size + focal * v; r = np.ceil(reach * np.sqrt(np.maximum(xx, yy))).clip(1, most).astype(int); ok &= (x > -most) & (x < size + most) & (y > -most) & (y < size + most); self.x, self.y, self.d = x, y, d; who, pix, w = [], [], []
        for k in np.unique(r[ok]):
            i = np.flatnonzero(ok & (r == k)); a = np.arange(-k, k + 1); dy, dx = (g.ravel() for g in np.meshgrid(a, a, indexing="ij"))
            for i in np.array_split(i, max(1, len(i) * len(dx) // 4_000_000)):
                X, Y = np.floor(x[i])[:, None] + dx, np.floor(y[i])[:, None] + dy; ex, ey = X + .5 - x[i][:, None], Y + .5 - y[i][:, None]; q = (yy[i][:, None] * ex * ex - 2 * xy[i][:, None] * ex * ey + xx[i][:, None] * ey * ey) / det[i][:, None]; m = (q < reach * reach) & (X >= 0) & (X < size) & (Y >= 0) & (Y < size); a_, b_ = np.nonzero(m); who.append(i[a_]); pix.append((Y[m] * size + X[m]).astype(np.int64)); w.append((s["solid"][i][a_] * np.exp(-.5 * q[m])).astype(np.float32))
        who, pix, w = (np.concatenate(v) if v else np.zeros(0, t) for v, t in ((who, int), (pix, int), (w, np.float32))); at = d[who]; low = at.min() if len(at) else 0.; order = np.argsort(pix * 65536 + ((at - low) / max(float(at.max()) - low if len(at) else 0., 1e-3) * 65535).astype(np.int64)); who, pix, w = who[order], pix[order], w[order].clip(0, .995)      # front to back in every pixel
        clear = np.cumsum(np.log1p(-w), dtype=np.float64); start = np.r_[True, pix[1:] != pix[:-1]] if len(pix) else np.zeros(0, bool); before = np.r_[0., clear[:-1]] if len(pix) else clear; base = before[np.flatnonzero(start)][np.cumsum(start) - 1] if len(pix) else before; T = np.exp(before - base); self.who, self.pix = who, pix; self.all = np.bincount(who, w, len(d)); self.w = w * T; deep = d[who]; self.sum = np.bincount(pix, self.w, size * size); self.alpha = self.sum.reshape(size, size).clip(0, 1); self.deep = (np.bincount(pix, self.w * deep, size * size) / np.maximum(self.sum, 1e-6)).reshape(size, size)

    def colour(self, c): return np.stack([np.bincount(self.pix, self.w * c[self.who, k], self.size ** 2) / np.maximum(self.sum, 1e-6) for k in range(3)], 1).reshape(self.size, self.size, 3)
    def shown(self): return np.bincount(self.who, self.w, len(self.d)) / np.maximum(self.all, 1e-6)       # 1: nothing stands in front of this splat


def calm(deep, on, size, bump=.03):
    """The depth without small bumps. Real edges, where one part stands in front of another, stay."""
    ys, xs = nearest(on); v = cv2.medianBlur(deep[ys, xs].astype(np.float32), 5); s = size / 384; n = int(9 * s) * 2 + 1; o = cv2.morphologyEx(v, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n))); v = np.where(v - o < .1, o, v)      # small holes, such as in a dark eye
    for _ in range(3): v = cv2.bilateralFilter(v, int(6 * s) * 2 + 1, bump, 4 * s)
    return v


def nearest(on): _, l = cv2.distanceTransformWithLabels((~on).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); y, x = np.nonzero(on); at = np.zeros(l.max() + 1, int); at[l[y, x]] = np.arange(len(y)); i = at[l]; return y[i], x[i]
def small(v, n): return cv2.resize(v, (n, n), interpolation=cv2.INTER_AREA)
def blur(v, s): return cv2.GaussianBlur(v.astype(np.float32), (0, 0), s)
def far(v): return cv2.distanceTransform(np.ascontiguousarray(v).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
def sample(v, x, y): h, w = v.shape[:2]; x, y = x.clip(0, w - 1.001), y.clip(0, h - 1.001); i, j = x.astype(int), y.astype(int); a, b = (x - i)[:, None], (y - j)[:, None]; return (v[j, i] * (1 - a) + v[j, i + 1] * a) * (1 - b) + (v[j + 1, i] * (1 - a) + v[j + 1, i + 1] * a) * b
def step(v, a, b): u = ((v - a) / (b - a)).clip(0, 1); return u * u * (3 - 2 * u)


# ---------------------------------------------------------------- what other programs take from scipy, with numpy and OpenCV

def around(data, ask, k=1):
    """The k nearest places of data for every place in ask, the nearest first: how far, and which. Exact: a KD tree of OpenCV. With fewer than k places it returns fewer."""
    f = lambda v: np.ascontiguousarray(v, np.float32); who, far = cv2.flann.Index(f(data), dict(algorithm=4)).knnSearch(f(ask), min(k, len(data)), params=dict(checks=-1)); return np.sqrt(far), who


def joined(n, a, b):
    """Which of n things hang together when a[i] touches b[i]: the number of groups, and the group of each thing."""
    to = np.arange(n)
    while len(a):
        x, y = to[a], to[b]; on = x != y; a, b, x, y = a[on], b[on], x[on], y[on]; np.minimum.at(to, np.maximum(x, y), np.minimum(x, y))
        while (to[to] != to).any(): to = to[to]
    first, group = np.unique(to, return_inverse=True); return len(first), group.ravel()


def grown(v, n):
    """A solid body n cells thicker in all six directions."""
    for _ in range(n):
        w = v.copy()
        for k in range(3): a, b = np.moveaxis(w, k, 0), np.moveaxis(v, k, 0); a[1:] |= b[:-1]; a[:-1] |= b[1:]
        v = w
    return v


def filled(v):
    """A solid body without the holes inside it. In every slice OpenCV finds the empty parts, and parts of neighbouring slices that touch belong together. What does not hang together with the outside is a hole."""
    v = np.pad(v, 1); label = np.zeros(v.shape, np.int32); n = 1
    for s, out in zip(v, label): m, parts = cv2.connectedComponents((~s).astype(np.uint8), connectivity=4); out[:] = np.where(s, 0, parts + n - 1); n += m - 1
    on = ~v[1:] & ~v[:-1]; two = np.unique(label[:-1][on].astype(np.int64) * n + label[1:][on]); group = joined(n, two // n, two % n)[1]; return (v | (group[label] != group[label[0, 0, 0]]))[1:-1, 1:-1, 1:-1]


def outside(v):
    """How many cells every place is away from a solid body: exact in each slice with OpenCV, and then across the slices."""
    d = np.stack([np.rint(far(~s) ** 2) for s in v]); out = d.copy()
    for i in range(1, len(d)):
        if i * i >= out.max(): break
        np.minimum(out[i:], d[:-i] + np.float32(i * i), out=out[i:]); np.minimum(out[:-i], d[i:] + np.float32(i * i), out=out[:-i])
    return np.sqrt(out)


def between(v, p):
    """The values of a solid grid at any places (in cells), mixed from the eight cells around each."""
    last = np.array(v.shape) - 1; p = p.clip(0, last); i = np.minimum(p.astype(int), last - 1); w = p - i; out = 0
    for k in np.ndindex(2, 2, 2): out = out + v[tuple((i + k).T)] * np.where(k, w, 1 - w).prod(1)
    return out


def solved(n, a, b, w, much, to, start, near=1e-4, most=400):
    """Solves much[i] * x[i] - sum of w * x[b] over the pairs with a == i = to[i], for all columns at once, with conjugate gradients."""
    add = lambda v: np.stack([np.bincount(a, w * c[b], n) for c in v.T], 1); times = lambda v: much[:, None] * v - add(v); dot = lambda p, q: (p * q).sum(0); x = start.copy(); r = to - times(x); p = r.copy(); rr = dot(r, r); end = near ** 2 * dot(to, to)
    for _ in range(most):
        if (rr <= end).all(): break
        q = times(p); go = np.where(rr > end, rr / np.maximum(dot(p, q), 1e-30), 0); x += go * p; r -= go * q; new = dot(r, r); p = r + new / np.maximum(rr, 1e-30) * p; rr = new
    return x


class Fit:
    """photo: (H, H, 3) on black, mask: (H, H), both 0..1. cam: from student_figure_best_nets.turned()."""
    def __init__(self, scene, cam, photo, mask): self.s = {k: v.astype(np.float32) for k, v in scene.items()}; self.photo, self.mask = photo.astype(np.float32), mask.astype(np.float32); self.cam = cam; self.par = np.zeros(7)

    def lens(self, par=None): p = (self.par if par is None else par) + np.array([0, math.radians(self.cam["pitch"]), 0, 0, 0, 0, 0]); return *looking(p[0], p[1], p[2], self.cam["far"] * math.exp(p[6])), .5 * math.exp(p[3] + p[6]) / self.cam["half"], (p[4], p[5])
    def drawn(self, size, par=None, s=None, **how): R, t, f, off = self.lens(par); return Drawn(s or self.s, R, t, f * size, size, off, **how)

    def clean(self, cell=.02):
        """Without haze: places where all splats together are still see-through."""
        p = self.s["place"]; _, own = np.unique(np.floor(p / cell).astype(np.int64) @ [1, 1 << 20, 1 << 40], return_inverse=True); n = own.max() + 1; flat = np.sort(self.s["size"], 1)[:, 1:].prod(1) * 2 * math.pi / cell ** 2; thick = np.bincount(own, -np.log(1 - self.s["solid"].clip(0, .999)) * flat, n); keep = thick[own] > .06
        if keep.sum() > 500: self.s = {k: v[keep] for k, v in self.s.items()}
        return self

    def camera(self, size=128, turns=3):
        """The camera of the photo: first the box of the outline, then small changes of all seven numbers as long as the drawing gets closer (Gauss-Newton with differences)."""
        t, m = small(self.photo, size), small(self.mask, size); k = np.random.default_rng(0).permutation(len(self.s["place"]))[:22000]; s = {q: v[k] for q, v in self.s.items()}; s["size"] = s["size"] * (len(self.s["place"]) / len(k)) ** .5
        def box(a): y, x = np.nonzero(a > .4); return (x.min() + x.max() + 1) / 2 / size - .5, (y.min() + y.max() + 1) / 2 / size - .5, (x.max() - x.min() + 1) / size, (y.max() - y.min() + 1) / size
        p = self.par.copy(); p[3] -= .4; a = self.drawn(size, p, s).alpha; x, y, w, h = box(a); X, Y, W, H = box(m); g = (W / w * H / h) ** .5; self.par[3] += math.log(g) - .4; self.par[4], self.par[5] = X - g * x, Y - g * y; soft = lambda v: cv2.GaussianBlur(v.astype(np.float32), (0, 0), 1.5)
        def seen(par): d = self.drawn(size, par, s); return np.concatenate([2 * soft(d.alpha).ravel(), .5 * soft(d.colour(s["colour"]) * d.alpha[..., None]).ravel()])
        goal = np.concatenate([2 * soft(m).ravel(), .5 * soft(t).ravel()]); h = np.array([.02, .02, .02, .01, .005, .005, .04]); hold = np.array([.15, .15, .15, 1, 1, 1, .2]); start = self.par.copy(); now = seen(self.par); cost = lambda r, par: float((r * r).sum()) + .02 * size * size * .01 * (((par - start) / hold) ** 2).sum(); best = cost(now - goal, self.par)
        for i in range(turns):
            J = np.stack([(seen(self.par + e) - now) / e.max() for e in np.diag(h)], 1); r = now - goal; w = 1 / np.sqrt(1 + (r / .15) ** 2); A = (J * w[:, None]).T @ J; b = (J * w[:, None]).T @ r; D = np.diag(np.diag(A)) * .05 + np.diag(.02 * size * size * .01 / hold ** 2); better = False
            for f in (1., .4, .15):
                par = self.par - f * np.linalg.solve(A + D, b); y = seen(par); c = cost(y - goal, par)
                if c < best: self.par, now, better = par, y, c < .995 * best; best = c; break
            if not better: break
        return self

    def shift(self, size=256, most=.05):
        """Moves the splats a little and smoothly sideways, so that eyes and edges lie where the photo has them: the flow from the drawing to the photo, made smooth."""
        for turn in range(2):
            d = self.drawn(size); t, m = small(self.photo, size), small(self.mask, size); c = d.colour(self.s["colour"]) * d.alpha[..., None]; k = (m > .9) & (d.alpha > .9)
            if k.sum() < 100: return self
            g = lambda v: (255 * v.clip(0, 1)).astype(np.uint8); gain = t[k].mean(0) / np.maximum(c[k].mean(0), .02); a, b = (cv2.cvtColor(g(v), cv2.COLOR_RGB2GRAY) for v in (c * gain, t)); flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(a, b, None) / size      # where a place of the drawing is in the photo
            on = ((d.alpha > .5) * (np.abs(flow).max(-1) < most)).astype(np.float32); n = blur(on, 5); soft = np.stack([blur(flow[..., i] * on, 5) / np.maximum(n, 1e-3) for i in (0, 1)], -1) * (n > .05)[..., None]; go = sample(soft, d.x - .5, d.y - .5); R, _, f, _ = self.lens(); self.s["place"] = self.s["place"] + ((go * (d.d / f)[:, None] * [1, -1]) @ R[:2]).astype(np.float32)
        return self

    def tone(self, size=256):
        """One change of colour for the whole figure, so that its back fits to the photo as well."""
        d = self.drawn(size); t, m = small(self.photo, size), small(self.mask, size); c = d.colour(self.s["colour"]); k = (cv2.erode(m, np.ones((5, 5))) > .95) & (d.alpha > .95)
        if k.sum() < 200: return self
        X = np.concatenate([c[k], np.ones((k.sum(), 1))], 1).astype(np.float64); w = .02 * len(X); A = np.linalg.solve(X.T @ X + w * np.eye(4), X.T @ t[k].astype(np.float64) + w * np.eye(3, 4).T); self.s["colour"] = (np.concatenate([self.s["colour"], np.ones((len(self.s["colour"]), 1))], 1) @ A).clip(0, 1).astype(np.float32); return self

    def trim(self, fine=110, pad=14):
        """Splats that reach through the skin into the air become smaller: from the side they look like smoke. Solid ones strictly, faint ones gently, because hair and leaves can consist of those."""
        p, size, solid = (self.s[k] for k in ("place", "size", "solid")); size = size.copy(); turn = matrix(self.s["turn"]); low, high = np.quantile(p, .001, 0), np.quantile(p, .999, 0); wide = (high - low).max(); cell = wide / fine
        at = np.floor((p - low) / cell).astype(int) + pad; n = np.ceil((high - low) / cell).astype(int) + 2 * pad; at = at[((at >= 0) & (at < n)).all(1)]; full = np.zeros(n, bool); full[tuple(at.T)] = True
        body = ~grown(~filled(grown(full, 2)), 2) | full; air = outside(body) * cell
        for i in range(3):
            big = np.where((size.max(1) > .005 * wide) & ((solid > .6) | (i == 0)))[0]
            if not len(big): break
            firm = (solid[big] > .6)[:, None]; reach = np.where(firm, 2, 1.5) * size[big]; most = np.where(firm, .025, .03) * wide
            far = np.stack([np.maximum(*(between(air, (p[big] + sign * reach[:, k:k + 1] * turn[big][:, :, k] - low) / cell + pad - .5) for sign in (1, -1))) for k in range(3)], 1); size[big] *= np.where(far > most, np.clip((reach - far + most) / np.maximum(reach, 1e-9), .25, 1), 1)
        self.s["size"] = size.astype(np.float32); return self

    def facing(self, d, size):
        """1 where the surface looks at the camera, 0 where it turns away or one part ends in front of another."""
        r = max(1, size // 256); deep = calm(d.deep, d.alpha > .8, size); f = self.lens()[2] * size; gx, gy = cv2.Sobel(deep, cv2.CV_32F, 1, 0, ksize=1) / 2, cv2.Sobel(deep, cv2.CV_32F, 0, 1, ksize=1) / 2; c = 1 / np.sqrt(1 + (gx ** 2 + gy ** 2) * (f / np.maximum(deep, .01)) ** 2); c = ((c - .35) / .4).clip(0, 1) * (d.alpha > .8); c = cv2.erode(c.astype(np.float32), np.ones((2 * r + 1,) * 2)); return cv2.blur(c * c * (3 - 2 * c), (4 * r + 1,) * 2)

    def skin(self, size=384, lift=.0015, least=.35, soft=12, broad=21):
        """The photo itself as a skin of small splats on the front. Splats that would stand in front of it go away. soft: over so many pixels its edge goes over into the colours below, so that no line shows."""
        d = self.drawn(size); m = small(self.mask, size); ok = self.facing(d, size) * (far(m > .5) > 1.5); a = (d.alpha > .8).astype(np.float32); deep = calm(d.deep, a > 0, size); R, t, f, off = self.lens(); f = f * size; y, x = np.mgrid[:size, :size].astype(np.float32); X, Y = (x + .5 - size / 2 - off[0] * size) / f, (y + .5 - size / 2 - off[1] * size) / f; P = np.stack([X * (deep - lift), -Y * (deep - lift), -(deep - lift)], -1)
        du, dv = (np.gradient(P, axis=i) for i in (1, 0)); n = np.cross(du, -dv); n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); even = (np.linalg.norm(du, axis=-1) < 3 * deep / f) & (np.linalg.norm(dv, axis=-1) < 3 * deep / f); k = (ok > least) & (a > 0) & even
        k = (cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((13, 13))) > 0) & (a > 0) & even & (far(m > .5) > 1.5)      # no small holes: the network's own splats, less sharp, would show there
        k = cv2.morphologyEx(k.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (broad, broad))) > 0      # and no small islands on the sides
        if k.sum() < 100: return self
        e1 = du[k] / np.linalg.norm(du[k], axis=-1, keepdims=True); e3 = n[k]; e2 = np.cross(e3, e1); a = step(far(k), 1, soft)[..., None]; c = small(self.photo, size) / np.maximum(m, .5)[..., None] * a + d.colour(self.s["colour"]) * (1 - a); wide = np.stack([np.linalg.norm(du[k], axis=-1) * .62, np.linalg.norm(dv[k], axis=-1) * .62, np.full(k.sum(), .15) * deep[k] / f], 1); W = np.stack([e1 @ R, e2 @ R, e3 @ R], -1); add = dict(place=(P[k] - t) @ R, size=wide, turn=quaternion(W), colour=c[k].clip(0, 1), solid=np.full(k.sum(), .98))
        grown = cv2.erode(k.astype(np.uint8), np.ones((3, 3))); inside = (d.x > 0) & (d.x < size) & (d.y > 0) & (d.y < size); i = d.y.clip(0, size - 1).astype(int), d.x.clip(0, size - 1).astype(int); gone = inside & (grown[i] > 0) & ((d.d < deep[i] - .001) | (d.d < deep[i] + .015) & (d.shown() > .03))      # not what lies hidden behind a thin sheet: it is its other side
        self.s = {q: np.concatenate([v[~gone], add[q].astype(np.float32)]) for q, v in self.s.items()}; return self

    def ease(self, size=256, soft=5, wide=.05, least=.4):
        """The sides and the back stay as the network made them. Only where the photo ends they go over into it: how far the drawing is from the colours of the photo, without small details, is taken over by everything close by, less and less with the distance. A large difference is a detail that lies somewhere else, such as an eye: it does not count."""
        d = self.drawn(size); t, m = small(self.photo, size), small(self.mask, size); k = ((far(m > .9) > 4) & (self.facing(d, size) > least) & (d.alpha > .9)).astype(np.float32); miss = t / np.maximum(m, .5)[..., None] - d.colour(self.s["colour"]); k *= np.exp(-(miss ** 2).sum(-1) / .15 ** 2); miss = miss * k[..., None]; n = blur(k, soft); miss = np.stack([blur(miss[..., i], soft) for i in range(3)], -1) / np.maximum(n, 1e-3)[..., None]
        x, y = d.x - .5, d.y - .5; on = (sample(k[..., None], x, y)[:, 0] > .3) & (np.abs(sample(d.deep[..., None], x, y)[:, 0] - d.d) < .03) & (d.x > 0) & (d.x < size) & (d.y > 0) & (d.y < size)
        if on.sum() < 100: return self
        cell, own = np.unique(np.floor(self.s["place"][on] / .012).astype(np.int64), axis=0, return_inverse=True); own = own.ravel(); n = np.bincount(own); mean = lambda v: np.stack([np.bincount(own, v[:, i]) for i in range(3)], 1) / n[:, None]; at, off = mean(self.s["place"][on]), mean(sample(miss, x, y)[on]); near, who = around(at, self.s["place"], 24); w = np.where(near < 3 * wide, np.exp(-.5 * (near / wide) ** 2), 0); full = w.sum(1, keepdims=True)
        self.s["colour"] = (self.s["colour"] + (w[..., None] * off[who]).sum(1) / np.maximum(full, 1e-6) * np.exp(-.5 * (near[:, :1].clip(0, 1) / wide) ** 2)).clip(0, 1).astype(np.float32); return self

    def even(self, cell=.016, size=256, wide=.1):
        """Skin on the hidden sides that came out pale or grey gets the colour of the skin beside it. A belly that goes on round the side stays: it is close to what the photo shows of it. So is the other side of an umbrella. Clothes stay as they are."""
        front = Image.fromarray((cv2.resize(np.dstack([self.photo / np.maximum(self.mask[..., None], .02), self.mask]).clip(0, 1), (512, 512), interpolation=cv2.INTER_AREA) * 255).round().astype(np.uint8), "RGBA"); a = np.asarray(front); q = lab(a[a[..., 3] > 242][:, :3] / 255); q = q[yellow(q) & (q[:, 0] > 45)]
        if dressed(front) or len(q) < 500: return self
        strong = np.hypot(q[:, 1], q[:, 2]); skin = np.median(q[strong > .7 * np.quantile(strong, .8)], 0)      # the strong yellow: an umbrella is yellow too, but paler
        if np.hypot(*skin[1:]) < 25: return self
        d = self.drawn(size); shown = d.shown() * (sample(small(self.mask, size)[..., None], d.x - .5, d.y - .5)[:, 0] > .5); place, now = self.s["place"], self.s["colour"]; much = self.s["solid"] * np.exp(2 * np.log(np.maximum(self.s["size"], 1e-9)).mean(1)) + 1e-12; _, own = np.unique(np.floor(place / cell).astype(np.int64), axis=0, return_inverse=True); own = own.ravel(); n = own.max() + 1; total = np.bincount(own, much, n); mean = lambda v: np.stack([np.bincount(own, much * c, n) for c in v.reshape(len(own), -1).T], 1) / total[:, None]
        at, seen, c = mean(place), np.zeros(n), lab(mean(now)); np.maximum.at(seen, own, (2 * shown).clip(0, 1)); near, who = around(at, at, 24); seen = np.where(near < 2.5 * cell, seen[who], 0).max(1)      # what lies just below a visible place counts as visible
        strong = np.hypot(*skin[1:])
        def weak(c): full = np.hypot(c[:, 1], c[:, 2]); turn = np.abs((np.arctan2(c[:, 2], c[:, 1]) - np.arctan2(skin[2], skin[1]) + np.pi) % (2 * np.pi) - np.pi); return (full / np.maximum(c[:, 0], 20) < .8 * strong / skin[0]) & (c[:, 0] > skin[0] - 9) & ((turn < .45) | (full < .62 * strong)), (full > .75 * strong) & (turn < .45) & (c[:, 0] > skin[0] - 30)      # too little colour for its light; surely skin
        t, m = small(self.photo, size), small(self.mask, size); true = sample(t / np.maximum(m, .5)[..., None], d.x - .5, d.y - .5); w = shown * much + 1e-15; true = lab(np.stack([np.bincount(own, w * true[:, i], n) for i in range(3)], 1) / np.bincount(own, w, n)[:, None]); faint, bare = weak(c); pale = faint & weak(true)[0] & (np.bincount(own, w, n) / total > .2); doubt = faint & ((seen < .5) | ~weak(true)[0]); dark = (c[:, 0] < 33) & (at[:, 1] > np.quantile(at[:, 1], .55))
        if dark.any(): doubt &= around(at[dark], at)[0][:, 0] > .05      # the white of a hidden eye
        if doubt.sum() < 20 or bare.sum() < 50: return self
        k = np.flatnonzero(doubt); near, who = around(at[k], at[k], 90); two = np.nonzero((near / (2.5 * cell)) ** 2 + (((c[k][:, None] - c[k][who]) / 12) ** 2).sum(-1) < 1); m, part = joined(len(k), two[0], who[two]); by = around(np.c_[at[pale] / .1, c[pale] / 15], np.c_[at[k] / .1, c[k] / 15])[0][:, 0] < 1 if pale.any() else np.zeros(len(k), bool); doubt[k[(np.bincount(part, total[k] * by, m) > .3 * np.bincount(part, total[k], m))[part]]] = False      # the other side of something pale that the photo shows
        if doubt.sum() < 20: return self
        near, who = around(at[bare], at, 32); w = np.exp(-(near - near[:, :1]) / wide); new = (w[..., None] * c[bare][who]).sum(1) / w.sum(1, keepdims=True)
        k = np.flatnonzero(doubt | bare); near, who = around(at[k], at[k], 13); w = np.exp(-(near[:, 1:] / cell / 2) ** 2).ravel() + 1e-4; a, b = np.repeat(np.arange(len(k)), 12), who[:, 1:].ravel(); a, b, w = np.r_[a, b], np.r_[b, a], np.r_[w, w]; i = np.flatnonzero(doubt[k]); at_i = np.full(len(k), -1); at_i[i] = np.arange(len(i)); on = at_i[a] >= 0; a, b, w = at_i[a[on]], b[on], w[on]; free = at_i[b] >= 0; pull = np.bincount(a, w, len(i)) + 1e-3; hold = ~free; to = np.stack([np.bincount(a[hold], w[hold] * c[k[b[hold]], q], len(i)) for q in range(3)], 1) + 1e-3 * new[k[i]]; new[k[i]] = solved(len(i), a[free], at_i[b[free]], w[free], pull, to, new[k[i]])      # every place the mean of those around it: no borders
        new[:, 0] = (new[:, 0] + c[:, 0]) / 2; off = (from_lab(new) - mean(now)) * doubt[:, None]; on = doubt | bare | faint; near, who = around(at[on], at, 48); w = np.exp(-.5 * (near / .05) ** 2) + 1e-9; off = np.where(on[:, None], (w[..., None] * off[on][who]).sum(1) / w.sum(1, keepdims=True), 0); near, who = around(at, place, 12); w = np.exp(-(near / cell / 1.3) ** 2) + 1e-9; self.s["colour"] = (now + (w[..., None] * off[who]).sum(1) / w.sum(1, keepdims=True)).clip(0, 1).astype(np.float32); return self

    def alone(self, gap=.02, small_=.03, size=256):
        """Without loose pieces in the air that the photo does not show: splats hang together when they nearly touch."""
        p = self.s["place"]; d = self.drawn(size); shown = d.shown() * (sample(small(self.mask, size)[..., None], d.x - .5, d.y - .5)[:, 0] > .5); firm = self.s["solid"] > .1; q, wide = p[firm], np.median(self.s["size"][firm], 1); near, who = around(q, q, 40); on = np.nonzero(near < gap + wide[:, None] + wide[who]); part = joined(len(q), on[0], who[on])[1]; n = np.bincount(part); bad = (n < small_ * n.sum()) & (np.bincount(part, shown[firm]) / n < .15)
        if not bad.any(): return self
        keep = ~bad[part[around(q, p)[1][:, 0]]]; self.s = {k: v[keep] for k, v in self.s.items()}; return self

    def all(self): return self.clean().camera().tone().shift().alone().trim().tone().ease().even().skin()
