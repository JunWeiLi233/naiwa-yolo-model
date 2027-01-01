"""Lessons of train_student_figure.py that no teacher has to make. Most figures of the teacher are plain and yellow, few carry an umbrella or wear a hat or a coat. So the drawn photos (never the real ones) get more variety, and the photo and all hidden sides always fit together:
  dressed  clothes and hair painted on the figure, by the place in space: what is white in front is white behind
  given    simple things: umbrella, hat, bow, ears, cup, ball, box, board, stick, scarf, ring, cape, bag, a stand below. Thin things are really thin here, and stand apart from the body
  joined   a second figure beside the first one
Every function gets a figure for drawing (place, form, colour, solid), some of its points, and returns the new figure and points. y is up, z is the side of the photo. Needs PyTorch: only for training."""
import math

import cv2
import numpy as np
import torch


def tone(r):
    """The colour of a cloth or a toy: a third nearly white, a quarter nearly black, the others anything."""
    k = r.random(); hsv = (r.uniform(0, 360), r.uniform(0, .12), r.uniform(.8, 1)) if k < .33 else (r.uniform(0, 360), r.uniform(0, .4), r.uniform(.06, .25)) if k < .58 else (r.uniform(0, 360), r.uniform(.3, .95), r.uniform(.25, .95)); return cv2.cvtColor(np.float32([[hsv]]), cv2.COLOR_HSV2RGB)[0, 0]


def body(points):
    """Where the figure is: lowest and highest place, half its width, and its middle line."""
    y = points[:, 1]; lo, hi = np.quantile(y, .005), np.quantile(y, .995); x = points[:, 0]; a, b = np.quantile(x, .01), np.quantile(x, .99); return float(lo), float(hi), float(b - a) / 2, float(a + b) / 2, float(np.median(points[:, 2]))


def dressed(f, points, r):
    """Trousers, a coat or shirt (often open in front) and hair."""
    lo, hi, wide, cx, cz = body(points); H = hi - lo; p, c = f["place"], f["colour"]; x, y, z = p[:, 0] - cx, p[:, 1], p[:, 2] - cz; hem, neck = lo + H * r.uniform(.12, .45), lo + H * r.uniform(.48, .72); a, b = r.uniform(-.12, .12), r.uniform(-.12, .12); do = [r.random() < v for v in (.6, .75, .35)]
    if not any(do): do = [True, True, False]
    light = c.mean(-1, keepdim=True); light = (light / light.median().clamp(min=.05)).clamp(.5, 1.25); soft = lambda v: torch.sigmoid(v / (.005 * H))[:, None]; put = lambda k, t: c * (1 - k) + k * (torch.from_numpy(t).to(c) * light).clamp(0, 1); h = y + a * x + b * z + .01 * H * torch.sin(x / wide * 9)
    if do[0]: c = put(soft(hem - h) * soft(h - (lo + H * r.uniform(-.05, .12))), tone(r))
    if do[1]:
        k = soft(h - hem) * soft(neck - h); t = tone(r)
        if r.random() < .5: k = k * (1 - soft(r.uniform(.08, .35) * wide - x.abs()) * (z > 0)[:, None])
        c = put(k, t)
        if r.random() < .3: c = put(k * soft(torch.sin(h / H * r.uniform(30, 90)) * .02 * H), tone(r))       # stripes all round
        if r.random() < .3: c = put(soft(h - hem) * soft(hem + .04 * H - h), tone(r))      # a belt
    if do[2]: c = put(soft(h - r.uniform(.3, 1.2) * z - (lo + H * r.uniform(.78, .93))), tone(r))
    return dict(f, colour=c.clamp(0, 1))


# ---------------------------------------------------------------- simple things. A surface is a grid of places (n, m, 3); every cell becomes one flat splat

def turned(line, n=64):
    """A line of (radius, height), turned round the y axis."""
    line = np.float32(line); d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1) + 1e-6)]; k = np.linspace(0, d[-1], 40); R, Y = np.interp(k, d, line[:, 0]), np.interp(k, d, line[:, 1]); a = np.linspace(0, 2 * math.pi, n + 1); return np.stack([R[:, None] * np.sin(a), np.repeat(Y[:, None], n + 1, 1), R[:, None] * np.cos(a)], -1)


def block(x, y, z, hard=6., pinch=0.):
    """Something between a ball (hard 2) and a box (hard 10), x, y, z: half the sides. pinch: narrow in the middle, like a bow."""
    b, a = np.meshgrid(np.linspace(0, 2 * math.pi, 65), np.linspace(1e-3, math.pi - 1e-3, 41)); v = np.stack([np.sin(a) * np.sin(b), np.cos(a), np.sin(a) * np.cos(b)], -1); w = v / (np.abs(v) ** hard).sum(-1, keepdims=True) ** (1 / hard); w = w * [x, y, z]
    if pinch: k = 1 - pinch * (1 - np.minimum(1, np.abs(w[..., :1]) / x) ** .8); w[..., 1:] *= k
    return w


def tilt(x, z, y=0.):
    """A turn round the x, z and y axis, in degrees."""
    a, b, c = (math.radians(v) for v in (x, z, y)); X = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]]); Z = np.array([[math.cos(b), -math.sin(b), 0], [math.sin(b), math.cos(b), 0], [0, 0, 1]]); Y = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]]); return Z @ X @ Y


def skin(P, r, size, way=None):
    """Colours for the cells of a surface: one tone, or stripes along or across, spots, or two halves; with soft light from one side."""
    n, m = P.shape[0] - 1, P.shape[1] - 1; u, v = np.meshgrid((np.arange(m) + .5) / m, (np.arange(n) + .5) / n); a, b = tone(r), tone(r); k = r.random() if way is None else way; f = r.randint(2, 9)
    mix = np.zeros_like(u) if k < .5 else (np.sin(u * 2 * math.pi * f) > r.uniform(-.3, .9)) if k < .65 else (np.sin(v * math.pi * f) > 0) if k < .78 else (np.sin(u * 2 * math.pi * f) * np.sin(v * math.pi * f) > .4) if k < .9 else (v > r.uniform(.2, .8)); return a + (b - a) * mix[..., None].astype(float)


def splats(P, colour, r, size, turn, move, way):
    """A surface as splats, at its place in the figure."""
    P = P @ turn.T + np.asarray(move); a, b = P[1:] - P[:-1], P[:, 1:] - P[:, :-1]; a, b = (a[:, 1:] + a[:, :-1]) / 2, (b[1:] + b[:-1]) / 2; c = (P[1:, 1:] + P[:-1, 1:] + P[1:, :-1] + P[:-1, :-1]) / 4; n = np.cross(a, b); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9; light = np.clip(.82 + .22 * np.abs(n @ way) * np.sign(n @ way), .55, 1.1); near = lambda v: v + 1e-4 * size * np.sign(v + 1e-12)
    return dict(place=c.reshape(-1, 3), form=np.stack([near(.62 * a), near(.62 * b), .0022 * size * n], -1).reshape(-1, 3, 3), colour=(colour * light[..., None]).clip(0, 1).reshape(-1, 3), solid=np.full(c[..., 0].size, .985))


def given(f, points, r, only=None):
    """One or two things more."""
    lo, hi, wide, cx, cz = body(points); H = hi - lo; size = max(H, 2 * wide); X, Y, Z = points.T; parts = []; way = np.array([r.gauss(0, 1), abs(r.gauss(0, 1)), abs(r.gauss(0, 1))]); way /= np.linalg.norm(way); U = r.uniform
    def add(P, turn=np.eye(3), move=(0, 0, 0), look=None): parts.append(splats(P, skin(P, r, size, look) if not isinstance(look, np.ndarray) else np.broadcast_to(look, (P.shape[0] - 1, P.shape[1] - 1, 3)), r, size, turn, move, way))
    def at(x, y, front=True):      # the surface of the figure there
        for w in (.05, .1, .2, 9):
            k = (np.abs(X - x) < w * size) & (np.abs(Y - y) < w * size)
            if k.sum() > 5: return float(np.quantile(Z[k], .97 if front else .03))
    top = Y > hi - .16 * H; hx, hz, hr = float(np.median(X[top])), float(np.median(Z[top])), min(.26 * size, max(.06 * size, float(np.quantile(np.abs(X[top] - np.median(X[top])), .9))))
    kinds = dict(umbrella=1.6, hat=1.6, bow=1.3, ears=.7, held=1.8, board=.9, stick=.8, ring=.9, cape=.8, bag=.6, stand=.8); names = [only] if only else r.choices(list(kinds), list(kinds.values()), k=1 if r.random() < .65 else 2)
    for name in names:
        if name == "umbrella":
            R = U(.32, .7) * size; deep = R * U(.12, .55); long = R * U(.9, 1.6); T = tilt(U(-40, 25), U(-40, 40)); hand = np.array([cx + r.choice((-1, 1)) * U(.15, .9) * wide, lo + H * U(.3, .6), 0]); hand[2] = at(hand[0], hand[1]) + U(-.02, .05) * size; a = np.linspace(0, 1, 12); dome = np.stack([R * a, -deep * a ** U(1.4, 2.2)], 1); tip = hand + T @ [0, long, 0]
            add(turned(dome, 96), T, tip, r.choice((.1, .6, .6, .72))); add(turned([(0, .1 * long), (.012 * size, .1 * long), (.012 * size, -long * 1.1), (0, -long * 1.1)], 16), T, tip, .1)
        elif name == "hat":
            b = hr * U(1.05, 1.5); T = tilt(U(-20, 15), U(-18, 18)); y = hi - U(.02, .12) * H; h = b * U(.5, 1.5); w = U(.5, 1.); line = [(0, h), (b * w * .8, h), (b * w, h * .85), (b, 0)] if r.random() < .5 else [(b * math.sin(v), h * math.cos(v)) for v in np.linspace(0, math.pi / 2, 9)]; c = tone(r); add(turned(line), T, (hx, y, hz), r.choice((.1, .1, .75, .6)))
            if r.random() < .75: e = b * U(1.25, 2.3); s = U(-.15, .25) * e; add(turned([(b * .9, .01 * size), (e, .01 * size - s), (e, -s), (b * .9, 0)], 80), T, (hx, y, hz), .1)
        elif name == "bow":
            w = U(.1, .28) * size; T = tilt(U(-15, 15), U(-25, 25), U(-20, 20)); m = (hx + U(-.6, .6) * hr, hi - U(-.05, .05) * size, hz + U(-.3, .6) * hr); c = tone(r); add(block(w, w * U(.45, .8), w * U(.1, .3), U(2.2, 4), U(.6, .8)), T, m, c); add(block(w * .16, w * .2, w * .22, 3), T, m, c)
        elif name == "ears":
            w, h, t = U(.03, .1) * size, U(.08, .28) * size, U(.012, .04) * size; lean = U(-10, 45); d = hr * U(.4, .95); c = tone(r)
            for s in (-1, 1): T = tilt(U(-15, 15), -s * lean); add(block(w, h, t, U(2, 3)), T, np.array([hx + s * d, hi - .05 * H, hz]) + T @ [0, .8 * h, 0], c)
        elif name == "held":
            x, y = cx + U(-.7, .7) * wide, lo + H * U(.22, .65); s = U(.06, .18) * size; k = r.random(); T = tilt(U(-25, 25), U(-30, 30), U(-50, 50))
            if k < .2: P, d = block(s, s, s, U(2, 2.3)), s
            elif k < .45: h = s * U(.8, 1.8); w = U(.75, 1.4); P, d = turned([(0, -h), (s * .8, -h), (s * .8 * w, h), (0, h)]), s
            elif k < .6: P, d = turned([(0, -s * 1.6), (s * .7, s * .3), (s * .75, s * .6), (s * .5, s), (0, s * 1.2)]), s * .8
            elif k < .8: P, d = block(s * U(.7, 1.6), s * U(.7, 1.6), s * U(.5, 1.2), U(5, 10)), s
            else: P, d = block(s * U(1., 2.4), s * U(1., 2.), s * U(.05, .12), 8), .2 * s
            add(P, T, (x, y, at(x, y) + d * U(.2, 1.1)))
        elif name == "board": P = block(U(.2, .6) * size, U(.2, .6) * size, U(.008, .03) * size, 10); front = r.random() < .35; add(P, tilt(U(-20, 20), U(-12, 12), U(-25, 25)), (cx + U(-.6, .6) * wide, lo + H * U(.3, .8), (float(np.quantile(Z, .97)) + U(.03, .1) * size) if front else float(np.quantile(Z, .03)) - U(.03, .2) * size))
        elif name == "stick":
            long, w = U(.35, .8) * size, U(.007, .03) * size; T = tilt(U(-50, 50), U(-90, 90)); x, y = cx + U(-1, 1) * wide, lo + H * U(.3, .7); m = np.array([x, y, at(x, y) + U(0, .05) * size]) + T @ [0, U(-.6, .6) * long, 0]; add(turned([(0, long), (w, long), (w, -long), (0, -long)], 20), T, m, r.choice((.1, .7)))
            if r.random() < .5: add(block(*(U(.03, .1) * size for _ in range(3)), U(2, 8)), T, m + T @ [0, long, 0])
        elif name == "ring":
            k = r.random(); y = lo + H * (U(.55, .75) if k < .5 else U(.25, .5) if k < .8 else U(1.02, 1.12)); near = np.abs(Y - y) < .05 * H; X_, Z_ = (X[near], Z[near]) if near.sum() > 20 and k < .8 else (X[top], Z[top]); mx, mz = float(np.mean([X_.min(), X_.max()])), float(np.mean([Z_.min(), Z_.max()])); sx, sz = (float(np.quantile(np.abs(v - m), .9)) for v, m in ((X_, mx), (Z_, mz))); t = U(.015, .07) * size; b, a = np.meshgrid(np.linspace(0, 2 * math.pi, 81), np.linspace(0, 2 * math.pi, 25)); g = U(.95, 1.1); P = np.stack([(sx * g + t * np.cos(a)) * np.sin(b), t * U(.7, 1.6) * np.sin(a), (sz * g + t * np.cos(a)) * np.cos(b)], -1); add(P, tilt(U(-8, 8), U(-8, 8)), (mx, y, mz))
        elif name == "cape":
            y1, y0 = lo + H * U(.6, .75), lo + H * U(.02, .3); b, v = np.meshgrid(np.linspace(-1, 1, 81) * math.radians(U(60, 125)), np.linspace(0, 1, 49)); g = 1.03 + (U(.05, .5)) * v + .03 * np.sin(b * r.randint(4, 12)) * v; back = max(.1 * size, float(cz - np.quantile(Z, .03))); add(np.stack([wide * .95 * g * np.sin(b), y1 + (y0 - y1) * v, -back * g * np.cos(b)], -1), np.eye(3), (cx, 0, cz), r.choice((.1, .1, .6, .95)))
        elif name == "bag": add(block(wide * U(.4, .9), H * U(.12, .28), U(.05, .15) * size, U(3, 8)), tilt(U(-8, 8), U(-8, 8)), (cx, lo + H * U(.4, .62), float(np.quantile(Z, .05)) - .03 * size))
        elif name == "stand": h = U(.01, .12) * size; w = max(wide, .3 * size) * U(.8, 1.5); d = w * U(.6, 1); P = turned([(0, h), (w, h), (w, -h), (0, -h)], 80) if r.random() < .5 else block(w, h, d, U(4, 10)); add(P, np.eye(3), (cx, lo - h * U(.4, 1), cz))
    new = {k: torch.from_numpy(np.concatenate([q[k] for q in parts]).astype(np.float32)).to(f["place"]) for k in f}; more = np.concatenate([q["place"][:: max(1, len(q["place"]) // 500)] for q in parts]).astype(np.float32); return {k: torch.cat([f[k], new[k]]) for k in f}, np.concatenate([points, more])


def joined(f, points, g, others, r):
    """A second figure g beside the first one, on the same ground, somewhat turned, often smaller."""
    lo, hi, wide, cx, cz = body(points); lo2, hi2, wide2, cx2, cz2 = body(others); s = (hi - lo) / (hi2 - lo2) * r.choice((r.uniform(.45, .8), r.uniform(.8, 1.1))); T = tilt(0, 0, r.uniform(-45, 45)).astype(np.float32); side = r.choice((-1, 1)); m0 = np.float32([cx2, lo2, cz2]); m1 = np.float32([cx + side * (wide + s * wide2) * r.uniform(.75, 1.05), lo, cz + r.uniform(-.3, .3) * (hi - lo)]); T_, a, b = (torch.from_numpy(v).to(f["place"]) for v in (T, m0, m1))
    g = dict(g, place=(g["place"] - a) @ T_.T * s + b, form=T_ @ g["form"] * s); return {k: torch.cat([f[k], g[k]]) for k in f}, np.concatenate([points, (others - m0) @ T.T * s + m1])


def extent(points):
    """Middle and size of a figure, as the lessons need them."""
    lo, hi = np.quantile(points, .002, 0), np.quantile(points, .998, 0); return torch.from_numpy((lo + hi) / 2).float(), float((hi - lo).max())


def varied(f, points, r, other, much=(.55, .3, .06)):
    """For a drawn lesson. other: gives a second figure and its points. much: how often clothes, things, a second figure. Returns figure, points, and whether anything was changed."""
    a, b, c = (r.random() < m for m in much)
    if a: f = dressed(f, points, r)
    if b: f, points = given(f, points, r)
    if c: g, p = other(); f, points = joined(f, points, dressed(g, p, r) if r.random() < .3 else g, p, r)
    return f, points, a or b or c
