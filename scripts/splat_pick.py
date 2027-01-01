"""Chooses the best of several attempts at the same figure. Looks at each from all sides, not only from the front, where nearly all of them are good."""
import copy, math

import numpy as np
import torch
import torch.nn.functional as F

from splat_draw import camera, draw
from splat_fit import CLOSE, Fit, lab


def same(a, b, m, wide=12, near=7):
    """How well eyes, mouth and other marks lie on each other, from 0 to 1, also when they are a little apart. Without this, an egg fits as well from behind as from the front."""
    blur = lambda x, k: F.avg_pool2d(x, 2 * k + 1, 1, k); inner = -F.max_pool2d(-(m[None, None] > .9).float(), 7, 1, 3); weight = blur(inner, wide) + 1e-4
    def marks(x): v = x.permute(2, 0, 1)[None]; v = (v - blur(v * inner, wide) / weight) * inner; return blur(blur(torch.cat([(v - .04).clamp(min=0), (-v - .04).clamp(min=0)], 1), near), near // 2)
    a, b = marks(a), marks(b); return float((a * b).sum() / ((a * a).sum() * (b * b).sum()).sqrt().clamp(min=1e-6))


def meet(scene, cam, photo, mask, size=128):
    """The attempt, turned so that its front is the front of the photo, in the colours of the photo. An unfinished attempt does not know yet from where the photo was taken, so all directions are tried."""
    fit = Fit(scene, cam, photo, mask).clean(); best = []; _, m = fit.small(size)
    if len(fit.scene["place"]) < 100 or m.sum() < 20: return None
    for yaw in range(0, 360, 24):
        fit.par = torch.zeros(7, device=fit.dev); fit.par[0] = math.radians(yaw); fit.aim(size); t, m = fit.small(size)
        with torch.no_grad(): rgb, a, _ = fit.seen(fit.scene, size)
        best.append((float(((a - m) ** 2).mean() * 4 + (rgb - t).abs().mean()) - .2 * same(rgb, t, a * m), yaw, fit.par))
    def go(par):
        fit.par = par; fit.camera(45, size); t, m = fit.small(size)
        with torch.no_grad(): rgb, a, _ = fit.seen(fit.scene, size)
        return fit.score(size)[0] + fit.score(size)[1] / 100 + .2 * same(rgb, t, a * m), fit.par
    fit.par = max((go(par) for _, _, par in sorted(best, key=lambda b: b[0])[:2]), key=lambda b: b[0])[1]; return fit.join(size=size, near=2).tone(size)


@torch.no_grad()
def sides(fit, size=96, yaws=range(0, 360, 45)):
    """Pictures from all sides, the first from where the photo was taken, all attempts equally large: (sides, size, size, 4)."""
    p = fit.scene["place"]; low, high = (torch.quantile(p[::4], q, dim=0) for q in (.01, .99)); wide = float((high - low).max()); s = {**fit.scene, "place": (p - (low + high) / 2) / wide, "size": fit.scene["size"] / wide}; yaw = math.degrees(float(fit.par[0]))
    return torch.stack([torch.cat([rgb, a[..., None]], -1) for rgb, a, _ in (draw(s, camera(yaw + y, 8, 4), size * 2.6, (size, size)) for y in yaws)])


def flat(fit):
    """How deep the figure is where it is thinnest, compared with its width or height. A flat card has about 0.1."""
    p = fit.scene["place"][::4]; far = lambda v: float(torch.quantile(v, .99) - torch.quantile(v, .01)); wide = [far(p[:, 0] * math.cos(w) + p[:, 2] * math.sin(w)) for w in (k * math.pi / 12 for k in range(12))]; return min(wide) / max(min(max(wide), far(p[:, 1])), 1e-6)


def loose(fit, cells=40):
    """Which part of the figure floats in the air without touching the rest, more than in the photo."""
    from scipy.ndimage import label
    def rest(a, n): many = np.sort(np.bincount(label(a, np.ones((3,) * n))[0].ravel())[1:]); return many[many < .3 * many[-1]].sum() / many.sum() if len(many) else 0.  # a part that is nearly as large is another figure
    p = fit.scene["place"][fit.scene["solid"] > .3].cpu().numpy(); low, high = np.quantile(p, .001, 0), np.quantile(p, .999, 0); at = np.floor((p - low) / (high - low).max() * cells).astype(int); at = at[((at >= 0) & (at <= cells)).all(1)]
    count = np.zeros((cells + 1,) * 3, int); np.add.at(count, tuple(at.T), 1); return max(0., rest(count > 0, 3) - rest((fit.small(128)[1] > .5).cpu().numpy(), 2))


def legs(fit, cell=.02):
    """How many legs it stands on: the pieces that one sees when it is cut through at the ankles. When one leg is in front of the other, the model sometimes makes a second pair behind."""
    from scipy.ndimage import label
    p = fit.scene["place"][fit.scene["solid"] > .4].cpu().numpy(); low, high = np.quantile(p[:, 1], [.002, .998]); tall, most = max(high - low, 1e-6), 0
    for at in (.07, .09, .11, .13, .15):
        q = p[np.abs(p[:, 1] - low - at * tall) < .015 * tall][:, [0, 2]]
        if len(q) < 30: continue
        a = np.floor((q - q.min(0)) / (cell * tall)).astype(int); g = np.zeros(a.max(0) + 1, int); np.add.at(g, tuple(a.T), 1); parts, _ = label(g, np.ones((3, 3))); much = np.bincount(parts.ravel(), g.ravel())[1:]; most = max(most, int((much > .05 * much.sum()).sum()))
    return most


def strange(views, wide=18.):
    """Which part of the sides has a colour that is much rarer in the front view: white or dark spots, holes."""
    v = views.cpu().numpy(); look = lambda a: lab(a[..., :3][a[..., 3] > .9] / a[..., 3:][a[..., 3] > .9]) * CLOSE; front = look(v[[0]]); out = []
    if len(front) < 50: return 1.
    near = lambda x, y: np.concatenate([(np.exp(-((b[:, None] - y[None]) ** 2).sum(-1) / 2 / (wide / 2) ** 2)).mean(1) for b in np.array_split(x, len(x) // 2000 + 1)])
    for a in v[2:7]:  # what is seen only from the side and from behind
        x = look(a)[::2]
        if len(x) < 25: continue
        here, there = near(x, x), near(x, front[::2]); out.append(float((there < .15 * here).mean()))
    return max(out, default=1.)


def hazy(views):
    """Which part of the figure is neither solid nor empty, beyond its thin edge: parts that did not find their shape."""
    a = views[..., 3]; soft = ((a > .15) & (a < .85)).float(); inner = -torch.nn.functional.max_pool2d(-soft[:, None], 3, 1, 1)[:, 0]; return float((inner.sum((1, 2)) / (a > .15).float().sum((1, 2)).clamp(min=1)).max())


def apart(a, b):
    """How different two attempts look, from all sides: outlines and colours."""
    x, y = a[..., 3], b[..., 3]; line = 1 - torch.minimum(x, y).sum((1, 2)) / torch.maximum(x, y).sum((1, 2)).clamp(min=1); both = x * y; colour = ((a[..., :3] - b[..., :3]).abs().mean(-1) * both).sum((1, 2)) / both.sum((1, 2)).clamp(min=1); return float((line + 2 * colour).mean())


@torch.no_grad()
def through(fit, size=96, far=12):
    """How thick the figure is where one looks through it, from four directions, and where it is: [(thickness, mask)]."""
    p = fit.scene["place"]; low, high = (torch.quantile(p[::4], q, dim=0) for q in (.01, .99)); wide = float((high - low).max()); s = {**fit.scene, "place": (p - (low + high) / 2) / wide, "size": fit.scene["size"] / wide}; yaw = math.degrees(float(fit.par[0])); out = []
    for y in (0, 45, 90, 135): (_, a, one), (_, b, two) = (draw(s, camera(yaw + v, 0, far), size * far / 1.6, (size, size)) for v in (y, y + 180)); out.append((2 * far - one - two.flip(1), ((a > .8) & (b.flip(1) > .8)).float()))
    return out


def well_inside(m, much): k = round(much * len(m) / 1.6) * 2 + 1; return -F.max_pool2d(-m[None, None], k, 1, k // 2)[0, 0] > 0


def hollow(fit, thin=.07, inside=.09):
    """Which part of the figure is an empty shell: well inside its outline, the front and the back should be apart. From behind, one would look into it and see the face from within."""
    return max(float(((deep < thin) & inner).sum() / m.sum()) if inner.sum() > .02 * m.sum() else 0. for deep, m in through(fit) for inner in [well_inside(m, inside)])


def sheet(fit, thin=.075, inside=.03):
    """Which part of the figure is as thin as paper: a cape or a wing, or a rag that the network hung on the back."""
    return max(float(((deep < thin) & well_inside(m, inside)).sum() / m.sum().clamp(min=1)) for deep, m in through(fit))


def torn(fit, cell=.03, reach=.12, wide=18.):
    """Which part of the surface just beyond the edge of the photo has a colour that the photo does not show close by: a brown cap on a yellow head, or a white back of the head."""
    from scipy.spatial import cKDTree
    f = copy.copy(fit); f.scene = dict(fit.scene); f.paint(12, 128); s = {k: v.float().detach().cpu().numpy() for k, v in dict(place=f.scene["place"], old=f.before, now=f.scene["colour"], sure=f.sure, much=f.scene["solid"] * (f.scene["size"].log().mean(1) * 2).exp()).items()}
    _, own = np.unique(np.floor(s["place"] / cell).astype(np.int64), axis=0, return_inverse=True); own = own.ravel(); N = own.max() + 1; total = np.bincount(own, s["much"], N) + 1e-12; mean = lambda v: np.stack([np.bincount(own, s["much"] * c, N) for c in v.reshape(len(own), -1).T], 1) / total[:, None]
    at, now, old, sure = mean(s["place"]), lab(mean(s["now"])), lab(mean(s["old"])), mean(s["sure"])[:, 0]; seen, big = sure > .5, np.minimum(total / total.mean(), 4)
    if seen.sum() < 30 or (sure < .1).sum() < 30: return 0.
    tree = cKDTree(at[seen]); d, who = tree.query(at, 24, distance_upper_bound=reach); ok = np.isfinite(d); near = (sure < .1) & ok[:, 0]; col = np.concatenate([now[seen], [[1e3] * 3]])[who]; far = (np.linalg.norm((col - old[:, None]) * [.6, 1, 1], axis=-1) + 1e3 * ~ok).min(1); return float((big * (far > wide))[near].sum() / max(big[near].sum(), 1e-6))


def judge(attempts, photo, mask):
    """attempts: [(scene, cam)]. Returns for each what is wrong with it, 0 is best, and the single measures."""
    fits = [meet(*a, photo, mask) for a in attempts]; ok = [k for k, f in enumerate(fits) if f]; views = {k: sides(fits[k]) for k in ok}; out = [(9., {})] * len(attempts); deep = {k: flat(fits[k]) for k in ok}; least = max(.5, .8 * float(np.median(list(deep.values()) or [0])))  # much thinner than the others is wrong too
    rags = {k: sheet(fits[k]) for k in ok}  # a cape that the photo shows is in all of them, a rag is not
    for k in ok:
        others = sorted(apart(views[k], views[o]) for o in ok if o != k); m = dict(front=1 - fits[k].score(128)[0], odd=others[len(others) // 2] if others else 0., strange=strange(views[k]), hazy=hazy(views[k]), loose=loose(fits[k]), torn=torn(fits[k]), hollow=hollow(fits[k]), depth=deep[k], legs=max(0, legs(fits[k]) - 2), sheet=rags[k] - min(rags.values())); out[k] = (4 * m["front"] + m["odd"] + 2 * m["strange"] + 6 * m["hazy"] + 20 * m["loose"] + 2 * m["torn"] + 4 * m["hollow"] + 2 * max(0, least - m["depth"]) + .3 * min(m["legs"], 2) + 6 * min(m["sheet"], .08), m)
    return out, views
