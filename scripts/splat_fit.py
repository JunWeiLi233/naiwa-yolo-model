"""Brings the front of a splat scene back to the photo it was made from: first the camera, then small shifts, then the colours. What the photo does not show stays as the model made it."""
import copy, math

import numpy as np
import torch
import torch.nn.functional as F

from splat_draw import camera, draw, turn_to_matrix


CLOSE = np.array([.55, 1, 1])  # how much light, green-red and blue-yellow count when two colours are compared


def lab(c):
    """Colours (0..1) as light, green-red and blue-yellow: numbers that differ as much as people see it."""
    c = np.clip(c, 0, 1); x = np.where(c > .04045, ((c + .055) / 1.055) ** 2.4, c / 12.92) @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / np.array([.9505, 1, 1.089]); f = np.where(x > .008856, np.cbrt(x), 7.787 * x + 16 / 116); return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], 1)


def looking(yaw, pitch, roll, far):
    """splat_draw.camera, but it can learn. Angles in radians."""
    c, s = torch.cos, torch.sin; o, i = torch.zeros_like(yaw), torch.ones_like(yaw); m = lambda *v: torch.stack(v).view(3, 3)
    R = m(c(roll), -s(roll), o, s(roll), c(roll), o, o, o, i) @ m(i, o, o, o, c(pitch), -s(pitch), o, s(pitch), c(pitch)) @ m(c(yaw), o, -s(yaw), o, i, o, s(yaw), o, c(yaw))
    return torch.cat([torch.cat([R, torch.stack([o, o, -far])[:, None]], 1), torch.tensor([[0., 0, 0, 1]], device=yaw.device)])


def water(land):
    """How high water would stand on this land if it rained: every place as high as the lowest way out to the edge."""
    import heapq
    H, W = land.shape; out = land.copy(); done = np.zeros((H, W), bool); done[[0, -1]] = done[:, [0, -1]] = True; q = [(float(land[y, x]), y, x) for y, x in zip(*np.nonzero(done))]; heapq.heapify(q)
    while q:
        v, y, x = heapq.heappop(q)
        for a, b in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if 0 <= a < H and 0 <= b < W and not done[a, b]: done[a, b] = True; out[a, b] = max(v, land[a, b]); heapq.heappush(q, (float(out[a, b]), a, b))
    return out


def doubtful(at, now, raw, shown, seen, total, skin, black):
    """Where the figure is pale (the belly), and the pale or grey places that nobody has seen. The network likes to put such a patch on the side. black: how much of each place is very dark. Not doubtful are the ring of a hidden eye, the teeth and the tongue, and white like something that the photo does show: a wing, a robe. Third: where there is nothing but skin, away from the mouth and the hands."""
    from scipy import sparse, spatial
    strong = np.hypot(*skin[1:]); full = lambda c: np.hypot(c[:, 1], c[:, 2]); weak = [(full(c) < .62 * strong) & ((c[:, 0] > skin[0] - 15) | (c[:, 0] > max(42, skin[0] - 35)) & (c[:, 2] < .12 * strong)) for c in (now, raw)]; doubt = (weak[0] | weak[1] & (seen < .5)) & (shown < .5)
    low, high = np.quantile(at, [.002, .998], 0); wide = (high - low).max(); k = np.flatnonzero((black > .2) & (at[:, 1] > high[1] - .45 * (high[1] - low[1])))  # dark spots on the head
    if len(k): two = spatial.cKDTree(at[k]).query_pairs(.035 * wide, output_type="ndarray"); n, c = sparse.csgraph.connected_components(sparse.coo_matrix((np.ones(len(two)), two.T), (len(k),) * 2)); much = np.bincount(c, total[k], n) / total.sum(); k = k[(much[c] > 2e-4) & (much[c] < .1)]
    if len(k): doubt &= spatial.cKDTree(at[k]).query(at)[0] > .05 * wide
    white = (shown > .5) & (full(now) < .25 * strong) & (now[:, 0] > 30)
    if white.sum() > 4 and total[white].sum() > .015 * total[shown > .5].sum(): doubt &= spatial.cKDTree(now[white] * [.5, 1, 1]).query(now * [.5, 1, 1], 5)[0][:, -1] > 7
    turn = lambda c: np.abs((np.arctan2(c[:, 2], c[:, 1]) - np.arctan2(skin[2], skin[1]) + np.pi) % (2 * np.pi) - np.pi); bare = np.all([(turn(c) < .45) & (full(c) > .6 * strong) & (c[:, 0] > skin[0] - 30) for c in (now, raw)], 0) & (black < .03); other = ~bare & ~doubt
    if other.any(): bare &= spatial.cKDTree(at[other]).query(at)[0] > .045 * wide
    return weak[0] & (shown > .5), doubt, bare


class Fit:
    """photo: (H, H, 3) on black and mask: (H, H), both 0..1 on the device of the scene. cam: from Splat.build."""

    def __init__(self, scene, cam, photo, mask):
        self.dev = scene["place"].device; self.scene = {k: v.detach().clone() for k, v in scene.items()}; self.photo, self.mask = photo, mask; self.far = torch.tensor(float(cam["far"]), device=self.dev); self.half = float(cam["half"])
        self.par = torch.zeros(7, device=self.dev); self.start = torch.tensor([0, math.radians(cam["pitch"]), 0, 0, 0, 0, 0], device=self.dev)  # yaw, pitch, roll, how large, x, y, how far

    def seen(self, scene, size, par=None, **how):
        """The scene through the camera of the photo."""
        p, view, zoom = self.lens(par); return draw(scene, view, size / 2 * zoom, (size, size), (p[4] * size, p[5] * size), **how)

    def lens(self, par=None): p = self.start + (self.par if par is None else par); return p, looking(p[0], p[1], p[2], self.far * p[6].exp()), (p[3] + p[6]).exp() / self.half  # farther away also zooms in: the size stays

    def small(self, size): f = lambda x: F.interpolate(x[None], (size, size), mode="area")[0]; return f(self.photo.permute(2, 0, 1)).permute(1, 2, 0), f(self.mask[None])[0]

    @torch.no_grad()
    def clean(self, cell=.02):
        """Takes away haze, and the shadow on the ground that the model sometimes adds: places where all splats together are still see-through, or see-through and black."""
        from scipy.spatial import cKDTree
        s = {k: v.float().cpu().numpy() for k, v in self.scene.items()}; _, own = np.unique(np.floor(s["place"] / cell).astype(np.int64), axis=0, return_inverse=True); own = own.ravel(); flat = np.sort(s["size"], 1)[:, 1:].prod(1) * 2 * math.pi / cell ** 2; total = lambda v: np.bincount(own, v)
        w = s["solid"] * flat + 1e-9; thick = total(-np.log(1 - s["solid"].clip(0, .999)) * flat); light = total(w * s["colour"].mean(1)) / total(w); at = np.stack([total(w * c) / total(w) for c in s["place"].T], 1); shade = (thick < 2.5) & (light < .01)
        lit = (light > .08) & (thick > .25)
        if lit.any(): shade |= (light < .01) & (at[:, 1] < np.quantile(at[lit, 1], .05))  # quite black and at the very bottom
        firm = (thick > .25) & ~shade
        if firm.sum() > 200: keep = torch.from_numpy((cKDTree(at[firm]).query(s["place"], distance_upper_bound=1.5 * cell)[0] < 1.5 * cell) & ~shade[own]).to(self.dev); self.scene = {k: v[keep] for k, v in self.scene.items()}
        return self

    @torch.no_grad()
    def aim(self, size=256, out=1.2):
        """A first guess: as large as in the photo, and in the same place."""
        def box(a): y, x = (a > .4).nonzero().T; return [(int(v.min()) + int(v.max()) + 1) / 2 / size - .5 for v in (x, y)] + [(int(v.max()) - int(v.min()) + 1) / size for v in (x, y)]
        par = self.par.clone(); par[3] -= out; a = self.seen(self.scene, size, par)[1]; m = self.small(size)[1]
        if (a > .4).sum() < 20 or (m > .4).sum() < 20: return self
        (x, y, w, h), (X, Y, W, H) = box(a), box(m); k = (W / w * H / h) ** .5; p = self.par.clone(); p[3] += math.log(k) - out; p[4], p[5] = X - k * (x - float(self.par[4])), Y - k * (y - float(self.par[5])); self.par = p; return self

    def camera(self, steps=120, size=256):
        t, m = self.small(size); first = self.par.clone(); par = first.clone().requires_grad_(); o = torch.optim.Adam([par], .01); best, top = self.par, 9e9
        for i in range(steps):
            rgb, a, _ = self.seen(self.scene, size, par); loss = 4 * ((a - m) ** 2).mean() + (rgb - t).abs().mean() + .01 * ((par - first) ** 2).sum()
            if loss.item() < top: best, top = par.detach().clone(), loss.item()
            o.zero_grad(); loss.backward(); o.step(); o.param_groups[0]["lr"] = .01 * (1 - i / steps) + 1e-4
        self.par = best; return self

    @torch.no_grad()
    def join(self, cells=48, size=256, near=3, least=.002):
        """A part that touches the rest in the photo but floats in front of it or behind it slides along the line of sight until it touches. From the front nothing changes."""
        from scipy.ndimage import label
        for _ in range(4):  # the largest loose part first, then what is left
            p = self.scene["place"]; firm = self.scene["solid"] > .3; low, high = (torch.quantile(p[firm][::4], q, dim=0) for q in (.001, .999)); at = ((p - low) / (high - low).max() * cells).floor().long().clamp(-1, cells + 1) + 1
            full = np.zeros((cells + 3,) * 3, bool); full[tuple(at[firm].T.cpu().numpy())] = True; parts, n = label(full, np.ones((3, 3, 3))); many = np.bincount(parts.ravel(), minlength=n + 1); many[0] = 0; main = many.argmax(); own = torch.from_numpy(parts[tuple(at.T.cpu().numpy())]).to(self.dev); moved = False
            for k in many.argsort()[::-1][1:6]:
                if many[k] < least * many.sum(): break
                if many[k] > .3 * many[main]: continue  # another figure that stands farther back
                it, rest = own == k, own == main; only = lambda w: self.seen({q: v[w] for q, v in self.scene.items()}, size)[1:]; (a, deep), (b, back) = only(it), only(rest); a, b = (v > .5 for v in (a, b))
                wide = F.max_pool2d((a[None, None]).float(), 2 * near + 1, 1, near)[0, 0] > 0; total = F.avg_pool2d((deep * a)[None, None], 2 * near + 1, 1, near) / F.avg_pool2d(a[None, None].float(), 2 * near + 1, 1, near).clamp(min=1e-6); touch = wide & b & (self.small(size)[1] > .5)
                if touch.sum() < 5: continue  # apart in the photo too
                gap = (back - total[0, 0])[touch]; go = gap[gap.abs().argsort()[max(0, len(gap) // 10)]]; step = float((high - low).max()) / cells
                if abs(go) < step: continue
                _, v, _ = self.lens(); eye = -v[:3, :3].T @ v[:3, 3]; d = float(deep[a].median()); s = (d + float(go)) / d; self.scene["place"][it] = eye + (p[it] - eye) * s; self.scene["size"][it] *= s; moved = True; break
            if not moved: break
        return self

    def spots(self):
        """Where every splat is in the photo, from -1 to 1."""
        p, v, f = self.lens(); q = self.scene["place"] @ v[:3, :3].T + v[:3, 3]; return torch.stack([f * q[:, 0] / -q[:, 2] + 2 * p[4], -f * q[:, 1] / -q[:, 2] + 2 * p[5]], -1), v[:3, :3]

    def shift(self, steps=150, size=512, cells=14, most=.05):
        """Moves the splats a little, smoothly, sideways to the camera, so that eyes and edges lie where the photo has them."""
        t, m = self.small(size); at, R = self.spots(); grid = torch.zeros(1, 2, cells, cells, device=self.dev, requires_grad=True); o = torch.optim.Adam([grid], .003); place = self.scene["place"]
        def moved(): d = F.grid_sample(grid, at[None, None], mode="bilinear", padding_mode="border", align_corners=True)[0, :, 0].T; return place + most * torch.tanh(d / most) @ R[:2]
        for i in range(steps):
            rgb, a, _ = self.seen({**self.scene, "place": moved()}, size); bend = sum(((g[..., 2:] - 2 * g[..., 1:-1] + g[..., :-2]) ** 2).mean() for g in (grid, grid.transpose(2, 3)))
            loss = 2 * ((a - m) ** 2).mean() + ((rgb - t).abs() * m[..., None]).mean() + 60 * bend + .5 * (grid ** 2).mean(); o.zero_grad(); loss.backward(); o.step(); o.param_groups[0]["lr"] = .003 * (1 - i / steps) + 1e-5
        self.scene["place"] = moved().detach(); return self

    @torch.no_grad()
    def trim(self, fine=110, pad=14):
        """Splats that reach through the skin into the air become smaller: from the side they look like smoke. Solid ones strictly, faint ones gently, because hair and leaves can consist of those."""
        from scipy.ndimage import binary_dilation, binary_erosion, binary_fill_holes, distance_transform_edt, map_coordinates
        p, size, solid = (self.scene[k].float().cpu().numpy() for k in ("place", "size", "solid")); size = size.copy(); turn = turn_to_matrix(self.scene["turn"].float()).cpu().numpy(); low, high = np.quantile(p, .001, 0), np.quantile(p, .999, 0); wide = (high - low).max(); cell = wide / fine
        at = np.floor((p - low) / cell).astype(int) + pad; n = np.ceil((high - low) / cell).astype(int) + 2 * pad; at = at[((at >= 0) & (at < n)).all(1)]; full = np.zeros(n, bool); full[tuple(at.T)] = True
        body = binary_erosion(binary_fill_holes(binary_dilation(full, iterations=2)), iterations=2) | full; air = distance_transform_edt(~body) * cell
        for i in range(3):
            big = np.where((size.max(1) > .005 * wide) & ((solid > .6) | (i == 0)))[0]
            if not len(big): break
            firm = (solid[big] > .6)[:, None]; reach = np.where(firm, 2, 1.5) * size[big]; most = np.where(firm, .007, .014) * wide
            far = np.stack([np.maximum(*(map_coordinates(air, ((p[big] + sign * reach[:, k:k + 1] * turn[big][:, :, k] - low) / cell + pad - .5).T, order=1, mode="nearest") for sign in (1, -1))) for k in range(3)], 1); size[big] *= np.where(far > most, np.clip((reach - far + most) / np.maximum(reach, 1e-9), .25, 1), 1)
        self.scene["size"] = torch.from_numpy(size).to(self.dev); return self

    @torch.no_grad()
    def close(self, size=96, far=12, deep=.08, least=.004, fine=176):
        """Closes openings through which one looks into an empty body, such as where the picture cuts it off. Seen from above such an opening, water would stay in it: the surface of that water becomes the missing skin."""
        from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label
        from scipy.spatial.transform import Rotation
        p = self.scene["place"]; low, high = (torch.quantile(p[::4], q, dim=0) for q in (.01, .99)); wide, mid = float((high - low).max()), (low + high) / 2; ways = [(y, 0) for y in range(0, 360, 45)] + [(y, t) for t in (45, -45) for y in range(0, 360, 90)] + [(0, 89.9), (0, -89.9)]
        def look(way, size):
            s = self.scene; rgb, a, d = draw({**s, "place": (s["place"] - mid) / wide, "size": s["size"] / wide}, camera(*way, far), size * far / 1.6, (size, size)); a, d = a.cpu().numpy(), d.cpu().numpy(); land = np.where(a > .6, far - d, -9.); top = water(land); return rgb.cpu().numpy(), a, land, top, np.where((land > -5) & (top > -5), top - land, 0)
        self.cap = torch.zeros(len(p), device=self.dev)
        def lakes(depth, size): parts, n = label(depth > deep); return [(float(depth[parts == k].sum()), parts == k) for k in range(1, n + 1) if (parts == k).sum() * (1.6 / size) ** 2 > least]
        for _ in range(4):
            found = max(((sum(v for v, _ in lakes(look(w, size)[4], size)), w) for w in ways), default=(0, None))
            if not found[0]: break
            for step in (22, 11): found = max([found] + [((sum(v for v, _ in lakes(look(w, size)[4], size)), w)) for w in ((found[1][0] + y, max(-89.9, min(89.9, found[1][1] + t))) for y, t in ((step, 0), (-step, 0), (0, step), (0, -step)))])  # straight into the opening
            rgb, a, land, top, depth = look(found[1], fine); new = np.zeros(land.shape, bool)
            for _, m in lakes(depth, fine): parts, _ = label(depth > .01); new |= parts == np.bincount(parts[m]).argmax()
            if not new.any(): break
            new = binary_dilation(new, iterations=2) & (a > .6); rim = binary_dilation(new, iterations=5) & ~new & (a > .9); rim = rim if rim.any() else ~new & (a > .9); near = distance_transform_edt(~rim, return_distances=False, return_indices=True); s = .02 * fine; c = np.stack([gaussian_filter(rgb[..., k][tuple(near)], s) for k in range(3)], -1)[new].clip(0, 1); y, x = np.nonzero(new); one = 1.6 / fine
            view = camera(*found[1], far).numpy(); R, t = view[:3, :3], view[:3, 3]; q = Rotation.from_matrix(R.T).as_quat()[[3, 0, 1, 2]]
            for layer in range(3): d = far - top[new] + layer * .6 * one; at = np.stack([(x + .5 - fine / 2) * d, -(y + .5 - fine / 2) * d, -d * fine * far / 1.6], 1) / (fine * far / 1.6); at = (at - t) @ R; n = len(at); add = dict(place=torch.from_numpy(at).float() * wide + mid.cpu(), size=torch.tensor([.75, .75, .3]).expand(n, 3) * one * wide, turn=torch.from_numpy(q).float().expand(n, 4), colour=torch.from_numpy(c).float(), solid=torch.full((n,), .95)); self.scene = {k: torch.cat([v, add[k].reshape(n, *v.shape[1:]).to(v)]) for k, v in self.scene.items()}; self.cap = torch.cat([self.cap, torch.ones(n, device=self.dev)])
        return self

    def tone(self, size=256):
        """One change of colour for the whole object, so that its back fits to the photo as well."""
        t, m = self.small(size); rgb, a, _ = self.seen(self.scene, size); k = (m > .95) & (a > .95)
        if k.sum() < 200: return self
        x, y = rgb[k], t[k]; X = torch.cat([x, torch.ones_like(x[:, :1])], 1).cpu().double(); I = torch.eye(3, 4).double(); w = .02 * len(x); A = X.T @ X + w * torch.eye(4).double(); B = X.T @ y.cpu().double() + w * I.T
        self.scene["colour"] = (torch.cat([self.scene["colour"], torch.ones_like(self.scene["colour"][:, :1])], 1) @ torch.linalg.solve(A, B).float().to(self.dev)).clamp(0, 1); return self

    @torch.no_grad()
    def facing(self, size, low=.35, high=.75):
        """1 where the surface looks at the camera, 0 where it turns away or where one part ends in front of another."""
        _, a, d = self.seen(self.scene, size); blur = lambda x, r: F.avg_pool2d(x, 2 * r + 1, 1, r, count_include_pad=False); r = max(1, size // 256); w = blur((a > .5).float()[None, None], r).clamp(min=1e-3); d = blur(torch.where(a > .5, d, 0.)[None, None], r) / w; zoom = size / 2 * float(self.lens()[2])
        x, y = (F.pad(g, p, mode="replicate") for g, p in ((d[..., 2:] - d[..., :-2], (1, 1, 0, 0)), (d[..., 2:, :] - d[..., :-2, :], (0, 0, 1, 1)))); steep = (x ** 2 + y ** 2) ** .5 / 2 * zoom / d.clamp(min=1e-3); c = 1 / (1 + steep ** 2) ** .5
        c = ((c - low) / (high - low)).clamp(0, 1) * (a > .9); c = -F.max_pool2d(-c, 2 * r + 1, 1, r); return blur(c * c * (3 - 2 * c), 2 * r)[0, 0]

    @torch.no_grad()
    def others(self, rgb, t, m, depth, thick, size=128, reach=8):
        """1 where the photo shows a part that the figure has a little beside it: a hand must not be painted on the leg behind it. There the photo has another colour than the figure, and just the colour that it has on a nearer part close by."""
        small = lambda x: F.interpolate(x[None], (size, size), mode="area")[0]; c, p, d, m = small(rgb.permute(2, 0, 1)), small(t.permute(2, 0, 1)), small(depth[None])[0], small(m[None])[0]; own = (c - p).norm(dim=0); found = torch.zeros_like(own)
        for y in range(-reach, reach + 1):
            for x in range(-reach, reach + 1): a, b = (torch.roll(v, (y, x), (-2, -1)) for v in (p, torch.where(m > .9, d, 99.))); found = torch.maximum(found, ((d - b > thick) & ((a - p).norm(dim=0) < .5 * own)).float())
        return F.interpolate(F.max_pool2d((found * (own > .25) * (m > .5))[None, None], 3, 1, 1), rgb.shape[:2], mode="bilinear")[0, 0]

    def paint(self, steps=40, size=None, soft=.6, edge=10, thick=.03):
        """The colours of the photo for every splat that it shows. A splat that hardly shows hardly changes."""
        size = size or self.photo.shape[0]; t, m = self.small(size); r = max(1, round(edge * size / 1024)); inner = 1 - F.max_pool2d(1 - m[None], 2 * r + 1, 1, r)[0]; inner = F.avg_pool2d(inner[None], 2 * r + 1, 1, r, count_include_pad=False)[0] * (m > .9) * self.facing(size)
        colour = self.scene["colour"].clone().requires_grad_(); rgb, _, depth = self.seen({**self.scene, "colour": colour}, size)
        inner = inner * (1 - self.others(rgb.detach(), t, m, depth.detach(), thick))
        weight, = torch.autograd.grad((rgb * inner[..., None]).sum(), colour); at, _ = self.spots(); deep = F.grid_sample(depth.detach()[None, None], at[None, None], align_corners=False)[0, 0, 0]; _, v, _ = self.lens(); own = -(self.scene["place"] @ v[2, :3] + v[2, 3]); front = ((deep + thick - own) / thick).clamp(0, 1)[:, None]  # not what shines through a gap in the front
        for _ in range(steps):
            colour.requires_grad_(); rgb, _, _ = self.seen({**self.scene, "colour": colour}, size); g, = torch.autograd.grad(.5 * ((rgb - t) ** 2 * inner[..., None]).sum(), colour); colour = (colour - 1.5 * front * g / (weight + soft)).detach().clamp(0, 1)
        self.before, self.sure = self.scene["colour"], front[:, 0] * weight.mean(1) / (weight.mean(1) + soft); self.scene["colour"] = colour; return self

    def behind(self, tones):
        """The colours for what the photo does not show."""
        from scipy import spatial
        b, back = self.rear(); back = tones(back); b.photo, b.mask = back[..., :3] * back[..., 3:], back[..., 3]; self.made = self.before; b.paint()
        place = self.scene["place"].float().cpu().numpy(); front, back = self.sure.float().cpu().numpy(), b.sure.float().cpu().numpy(); step = lambda x, low, high: (lambda u: u * u * (3 - 2 * u))(np.clip((x - low) / (high - low), 0, 1)); mine, its = front > .5, (back > .5) & (front < .3)
        if mine.sum() < 50 or its.sum() < 50: return self
        far = lambda who: spatial.cKDTree(place[who]).query(place, distance_upper_bound=.1)[0]; own = front * step(far(its), .004, .03); new = back * (1 - step(front, .1, .5)) * step(far(mine), .012, .05)  # between the two there is a strip that nobody paints, so that no line is left where they meet
        to = lambda v: torch.from_numpy(v.astype("f4")).to(self.dev); w = to(np.where(new > own, step(new, .05, .5), 0))[:, None];
        raw = self.made.float().cpu().numpy(); change = (b.scene["colour"] - self.made).float().cpu().numpy(); have = new > .6; near, who = spatial.cKDTree(np.concatenate([place[have] / .06, raw[have] / .1], 1)).query(np.concatenate([place, raw / .1], 1) / np.array([.06] * 3 + [1] * 3), 6, distance_upper_bound=2.5); part = np.where(np.isfinite(near), np.exp(-near ** 2), 0); more = (part[..., None] * change[have][np.minimum(who, have.sum() - 1)]).sum(1) / np.maximum(part.sum(1), 1e-6)[:, None]; more = to(more * (step(part.sum(1), 0, .3) * (1 - step(np.maximum(own, new), .05, .5)))[:, None])  # what lies beside it and had the same colour changes in the same way
        self.made = self.made + more; self.scene["colour"] = self.scene["colour"] + more
        self.before = self.before + (b.scene["colour"] - self.before) * w; self.scene["colour"] = self.scene["colour"] + (b.scene["colour"] - self.scene["colour"]) * w; self.sure = to(np.maximum(own, new)); return self

    @torch.no_grad()
    def fill(self, skin=None, cell=.016):
        """What neither the front nor the back shows gets its colour from around it, along the surface. A clear step that the network made there stays, such as an eyebrow or the edge of the mouth. Its weak spots and patches do not.
        skin: the colour of its skin (lab), when it has a strong one and is not dressed. Then nothing pale or grey on a hidden side is believed, unless the photo shows it close by: that is where the belly goes on."""
        from scipy import sparse, spatial
        from scipy.sparse.linalg import spsolve
        place, now, sure, shown, raw, cap = (v.float().cpu().numpy() for v in (self.scene["place"], self.scene["colour"], self.sure, self.shown, self.made, self.cap)); sure = np.clip((sure - .15) / .4, 0, 1); sure = sure * sure * (3 - 2 * sure); much = (self.scene["solid"] * self.scene["size"].log().mean(1).mul(2).exp()).float().cpu().numpy() + 1e-12; _, own, n = np.unique(np.floor(place / cell).astype(np.int64), axis=0, return_inverse=True, return_counts=True); own = own.ravel(); N = len(n); clear = np.clip(shown.ravel() / .5, 0, 1)  # what the photo itself shows stays as it is
        mean = lambda v, w: np.stack([np.bincount(own, w * c, N) for c in v.reshape(len(own), -1).T], 1) / np.maximum(np.bincount(own, w, N), 1e-20)[:, None]; at, seen, shown, cap = mean(place, much), *(mean(v, much)[:, 0] for v in (sure, shown, cap)); colour, old, was = mean(now, much * (sure ** 2 + 1e-4)), mean(raw, much), mean(now, much); total = np.bincount(own, much, N); big = np.minimum(total / total.mean(), 4); tree = spatial.cKDTree(at); i, j = tree.query_pairs(2.2 * cell, output_type="ndarray").T
        close = np.exp(-(np.linalg.norm(at[i] - at[j], axis=1) / cell / 1.5) ** 2) * (np.minimum(big[i], big[j]) + 1e-4); like = np.exp(-(np.linalg.norm(old[i] - old[j], axis=1) / .25) ** 2) + .02; step = old[i] - old[j]; u = np.clip((np.linalg.norm(step, axis=1) - .1) / .12, 0, 1) * (np.minimum(big[i], big[j]) > .25); web = lambda w: (lambda W: (W + W.T).tocsr())(sparse.coo_matrix((w, (i, j)), (N, N)))
        pale, doubt, plain = doubtful(at, lab(was), lab(old), shown, seen, total, skin, mean(np.minimum(lab(now)[:, 0], lab(raw)[:, 0]) < 33., much)[:, 0]) if skin is not None else (np.zeros(N, bool),) * 3; doubt = doubt | (cap > .5); calm = plain[i] & plain[j] & (np.minimum(seen[i], seen[j]) < .5); like = np.where(calm, 1, like); u = np.where(calm, 0, u)  # skin beside skin: no steps in its light and shadow
        if doubt.any():  # first where the pale part ends: in the middle between what is surely pale and what surely is not. Then the colours flow, but not across that edge, and not out of the mouth, the eyes and the brows
            W = web(close); size = np.asarray(W.sum(1)).ravel() + 1e-6; hold = np.where(doubt, 1e-6, np.where(shown > .5, 10, .05)) * size; part = spsolve((sparse.diags(size + hold) - W).tocsc(), hold * pale); kind = np.where(doubt, part > .4, pale); doubt = doubt & ~(kind & (seen > .5) & (cap < .5)); new = doubt[i] | doubt[j]; dark = (lab(was)[:, 0] < 30) & ~doubt; like = np.where(new, np.where((kind[i] != kind[j]) | dark[i] | dark[j], .02, 1), like); u = np.where(new, 0, u); seen = np.where(doubt, 0, seen)
        W = web(close * like); size = np.asarray(W.sum(1)).ravel() + 1e-6; hold = np.where(doubt, 1e-7, 10 * seen ** 2 + 1e-5) * size; step = step * (close * like * u * u * (3 - 2 * u))[:, None]; busy = np.zeros(N); np.maximum.at(busy, i, u); np.maximum.at(busy, j, u); pull = hold[:, None] * colour; np.add.at(pull, i, step); np.add.at(pull, j, -step); new = spsolve((sparse.diags(size + hold) - W).tocsc(), pull)
        d, who = tree.query(place, 8); part = np.exp(-(d / cell) ** 2) + 1e-9; near = lambda v, w=part: (v[who] * w[..., None]).sum(1) / w.sum(1, keepdims=True); alike = part * (np.exp(-(np.linalg.norm(now[:, None] - was[who], axis=2) / .15) ** 2) + .003)
        gone = np.maximum(near(doubt[:, None] * 1.), near((plain & (shown < .1))[:, None] * 1.)) * (1 - clear[:, None]); own = now - near(was); u = np.clip((np.linalg.norm(own, axis=1, keepdims=True) - .12) / .15, 0, 1); u = u * u * (3 - 2 * u) * near(busy[:, None]) * (1 - gone); sure = sure[:, None] * (1 - gone)
        flat = near(new, alike) * (1 - gone) + near(new) * gone; self.scene["colour"] = torch.from_numpy((sure * now + (1 - sure) * (flat + u * (near(new) + own - flat))).astype("f4")).to(self.dev).clamp(0, 1); return self  # a small dark thing keeps its distance to what is around it. Anything else follows the places of its own colour: skin beside the mouth does not get darker

    def rear(self):
        """The camera on the other side, and what it sees: the back as the model made it, see-through around it."""
        b = copy.copy(self); b.par = torch.zeros_like(self.par); b.start = (self.start + self.par) * torch.tensor([1., -1, -1, 1, -1, 1, 1], device=self.dev) + torch.tensor([math.pi, 0, 0, 0, 0, 0, 0], device=self.dev); b.others = lambda *_: 0; b.scene = dict(self.scene); size = self.photo.shape[0]
        with torch.no_grad(): rgb, a, _ = b.seen(b.scene, size)
        a = a.clamp(0, 1); return b, torch.cat([(rgb / a.clamp(min=1e-3)[..., None]).clamp(0, 1), a[..., None]], -1)

    def all(self, tones, skin=None):
        """tones: a function that gives a picture of the back the colours of the front. skin: see fill()."""
        self.clean().aim().camera().join().tone().shift().trim().close().tone().paint(); self.shown = self.sure; return self.behind(tones).fill(skin).scene

    @torch.no_grad()
    def score(self, size=512):
        """How well the front fits: overlap of the outlines (0..1) and closeness of the picture inside (dB)."""
        t, m = self.small(size); rgb, a, _ = self.seen(self.scene, size); both = (torch.minimum(a, m)).sum() / torch.maximum(a, m).sum(); k = m > .5; return float(both), float(-10 * ((rgb - t)[k] ** 2).mean().log10())
