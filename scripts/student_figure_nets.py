"""The small network behind student_figure.py, how its answers become splats, and a quick way to draw many figures at once with gradients. Needs PyTorch: this file is only for training.

A photo is a square from -1 to 1. Along the ray of every pixel the network says where four surfaces are: the front, the back, and two between them for what is hidden (the other side of an arm, and the belly behind it).
t is how near a surface is, in halves of the square: t = 0 is the middle of the figure, larger is nearer. q says how strongly the photo narrows with the distance (0: not at all). A point at x, y is at ((x - ox)(1 - qt), -(y - oy)(1 - qt), t).
A figure for drawing is a dict: place (N, 3), form (N, 3, 3) whose columns are the half axes, colour (N, 3), solid (N,)."""
import functools, math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TILE, REACH, SIDE = 16, 9., 256     # tiles of 16 pixels; a splat ends at 3 sigma; the network sees 256 x 256 pixels
WALL, PALETTE, THIN = 5, 12, .35    # splats from the edge of a part to its other side; colours taken from the photo; how thick a splat is, in pixels

METAL = """
#include <metal_stdlib>
using namespace metal;
// Pixels are drawn front to back. spots: x y in pixels, a b c of the inverse form, opacity. paint: colour and depth. step -1 goes through the list from its end: the same splats seen from behind, along the same rays.
static inline float4 weigh(device const float* s, float2 p) { float2 d = p - float2(s[0], s[1]); return float4(d, s[2] * d.x * d.x + 2 * s[3] * d.x * d.y + s[4] * d.y * d.y, s[5]); }
kernel void draw(device float* out [[buffer(0)]], device const float* spots [[buffer(1)]], device const float4* paint [[buffer(2)]], device const int* first [[buffer(3)]], device const int* list [[buffer(4)]],
                 constant int& W [[buffer(5)]], constant int& step [[buffer(6)]], uint at [[thread_position_in_grid]]) {
  int x = at % W, y = at / W, across = (W + 15) / 16, t = (y / 16) * across + x / 16, n = first[t + 1] - first[t], k = step > 0 ? first[t] : first[t + 1] - 1; float2 p = float2(x + .5, y + .5); float4 c = 0; float T = 1;
  for (int j = 0; j < n; j++, k += step) {
    int i = list[k]; float4 w = weigh(spots + 6 * i, p); if (w.z > 9) continue;
    float a = min(w.w * exp(-.5f * w.z), .999f); c += T * a * paint[i]; T *= 1 - a; if (T < 1e-4) break;
  }
  for (int j = 0; j < 4; j++) out[5 * at + j] = c[j];
  out[5 * at + 4] = T;
}
kernel void learn(device const float* back [[buffer(0)]], device const float* spots [[buffer(1)]], device const float4* paint [[buffer(2)]], device const int* first [[buffer(3)]], device const int* list [[buffer(4)]],
                  constant int& W [[buffer(5)]], device atomic_float* gs [[buffer(6)]], device atomic_float* gp [[buffer(7)]], uint at [[thread_position_in_grid]]) {
  int x = at % W, y = at / W, across = (W + 15) / 16, t = (y / 16) * across + x / 16; float2 p = float2(x + .5, y + .5); float T = 1; int k = first[t];
  float4 g = float4(back[5 * at], back[5 * at + 1], back[5 * at + 2], back[5 * at + 3]); float S = back[5 * at + 4]; if (all(g == 0) && S == 0) return;
  for (; k < first[t + 1]; k++) { float4 w = weigh(spots + 6 * list[k], p); if (w.z > 9) continue; T *= 1 - min(w.w * exp(-.5f * w.z), .999f); if (T < 1e-4) { k++; break; } }
  for (k--; k >= first[t]; k--) {  // back to front: S is what a change of the light that is left would do
    int i = list[k]; float4 w = weigh(spots + 6 * i, p); if (w.z > 9) continue;
    float e = exp(-.5f * w.z), a = min(w.w * e, .999f); T /= 1 - a; float gc = dot(g, paint[i]), ga = T * (gc - S); device const float* s = spots + 6 * i;
    for (int j = 0; j < 4; j++) atomic_fetch_add_explicit(&gp[4 * i + j], T * a * g[j], memory_order_relaxed);
    S = a * gc + (1 - a) * S; if (w.w * e >= .999f) continue;
    float q = -.5f * a * ga, v[6] = {-2 * q * (s[2] * w.x + s[3] * w.y), -2 * q * (s[3] * w.x + s[4] * w.y), q * w.x * w.x, 2 * q * w.x * w.y, q * w.y * w.y, ga * e};
    for (int j = 0; j < 6; j++) atomic_fetch_add_explicit(&gs[6 * i + j], v[j], memory_order_relaxed);
  }
}
"""     # follows scripts/splat_draw.py


@functools.lru_cache(1)
def metal(): return torch.mps.compile_shader(METAL)


class Draw(torch.autograd.Function):
    @staticmethod
    def forward(ctx, spots, paint, first, pairs, W, H, step):
        out = torch.empty(H * W, 5, device=spots.device); metal().draw(out, spots.contiguous(), paint.contiguous(), first, pairs, W, step, threads=H * W); ctx.save_for_backward(spots, paint, first, pairs); ctx.W = W; return out.view(H, W, 5)

    @staticmethod
    def backward(ctx, g):
        spots, paint, first, pairs = ctx.saved_tensors; a, b = torch.zeros_like(spots), torch.zeros_like(paint)
        metal().learn(g.contiguous().view(-1, 5), spots.contiguous(), paint.contiguous(), first, pairs, ctx.W, a, b, threads=g.shape[0] * g.shape[1]); return a, b, None, None, None, None, None


def draw_plain(spots, paint, first, pairs, W, H, step):
    """The same without Metal: one tile after the other. Slow, for the CPU and for checking."""
    across = W // TILE; out = torch.zeros(H, W, 5, device=spots.device); out[..., 4] = 1; Y, X = torch.meshgrid(torch.arange(TILE) + .5, torch.arange(TILE) + .5, indexing="ij"); cells = {}
    for t in range(len(first) - 1):
        i = pairs[first[t]:first[t + 1]].long()
        if not len(i): continue
        i = i if step > 0 else i.flip(0); y, x = t // across * TILE, t % across * TILE; got = []
        for part in i.split(1500):
            s = spots[part]; dx, dy = X[..., None] + x - s[:, 0], Y[..., None] + y - s[:, 1]; q = s[:, 2] * dx * dx + 2 * s[:, 3] * dx * dy + s[:, 4] * dy * dy; a = torch.where(q > REACH, 0., (s[:, 5] * torch.exp(-.5 * q)).clamp(max=.999))
            T = torch.cumprod(1 - a, -1); before = torch.cat([torch.ones_like(T[..., :1]), T[..., :-1]], -1); got.append(((before * a) @ paint[part], T[..., -1:]))
            if len(got) == 1: c, left = got[0]
            else: c, left = c + left * got[-1][0], left * got[-1][1]
            if float(left.detach().max()) < 1e-4: break
        cells[t] = torch.cat([c, left], -1)
    empty = out[:TILE, :TILE]; return torch.cat([torch.cat([cells.get(t * across + k, empty) for k in range(across)], 1) for t in range(H // TILE)])


def camera(yaw=0., pitch=0., far=4., middle=(0, 0, 0)):
    """World to camera, 4 x 4, in degrees. yaw 0 looks at the front, 90 at the side that is on the right of the picture. The camera looks along its own -z."""
    a, b = math.radians(yaw), math.radians(pitch); ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    R = np.array([[ca, 0, -sa], [-sa * sb, cb, -ca * sb], [sa * cb, sb, ca * cb]]); m = np.eye(4); m[:3, :3] = R; m[:3, 3] = -R @ np.asarray(middle, float); m[2, 3] -= far; return torch.tensor(m, dtype=torch.float32)


def turn_to_matrix(q):
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def draw(jobs, size, both=False):
    """Draws several figures at once, each in its own square of size x size pixels (a multiple of 16). jobs: (figure, view, zoom, ox, oy): zoom and the middle ox, oy in halves of the square.
    Returns (n, size, size, 5): colour times solidity, depth times solidity, and how much light comes through. both: also the same from behind, along the same rays."""
    dev = jobs[0][0]["place"].device; H, half = size, size / 2; n = size // TILE; S, P, B = [], [], []
    for k, (s, view, zoom, ox, oy) in enumerate(jobs):
        view = view.to(dev); R = view[:3, :3]; p = s["place"] @ R.T + view[:3, 3]; d = -p[:, 2]; good = d > 1e-2; z = torch.where(good, d, 1.); f = zoom * half; u, v = p[:, 0] / z, -p[:, 1] / z; M = R @ s["form"]; o = torch.zeros_like(z)
        K = torch.stack([f / z, o, f * u / z, o, -f / z, f * v / z], -1).view(-1, 2, 3) @ M; xx, xy, yy = (K[:, 0] ** 2).sum(-1) + .1, (K[:, 0] * K[:, 1]).sum(-1), (K[:, 1] ** 2).sum(-1) + .1; det = (xx * yy - xy * xy).clamp(min=1e-8)
        mx, my = half * (1 + ox) + f * u, half * (1 + oy) + f * v; S.append(torch.stack([mx, my + k * H, yy / det, -xy / det, xx / det, s["solid"]], -1)); P.append(torch.cat([s["colour"], d[:, None]], -1))
        with torch.no_grad():
            rx, ry = (REACH * xx) ** .5, (REACH * yy) ** .5; seen = good & (mx + rx > 0) & (mx - rx < H) & (my + ry > 0) & (my - ry < H) & (s["solid"] > 1e-3); tile = lambda m: (m / TILE).floor().clamp(0, n - 1).long()
            B.append(torch.stack([seen.long(), tile(mx - rx), tile(mx + rx), tile(my - ry) + k * n, tile(my + ry) + k * n], -1))
    spots, paint, B = torch.cat(S), torch.cat(P), torch.cat(B)
    with torch.no_grad():
        i = B[:, 0].nonzero()[:, 0]; i = i[paint[i, 3].argsort()]; x0, x1, y0, y1 = B[i, 1:].unbind(-1); w = x1 - x0 + 1; m = w * (y1 - y0 + 1); who = torch.repeat_interleave(torch.arange(len(i), device=dev), m); k = torch.arange(len(who), device=dev) - (m.cumsum(0) - m)[who]
        tile = (y0[who] + k // w[who]) * n + x0[who] + k % w[who]; put = (tile * max(1, len(i)) + who).argsort(); pairs = i[who[put]].int(); first = torch.zeros(n * n * len(jobs) + 1, dtype=torch.long, device=dev); first[1:] = torch.bincount(tile, minlength=n * n * len(jobs)).cumsum(0); first = first.int()
    if not len(pairs): out = torch.zeros(len(jobs), H, H, 5, device=dev); out[..., 4] = 1; return (out, out) if both else out
    go = Draw.apply if dev.type == "mps" else draw_plain; out = [go(spots, paint, first, pairs, H, H * len(jobs), step).view(len(jobs), H, H, 5) for step in ((1, -1) if both else (1,))]; return out if both else out[0]


def teacher_figure(scene, dev="cpu"):
    """A figure of splat.py (place, size, turn, colour, solid) for drawing."""
    s = {k: v.to(dev).float() for k, v in scene.items()}; return dict(place=s["place"], form=turn_to_matrix(s["turn"]) * s["size"][:, None], colour=s["colour"], solid=s["solid"])


def beside(t, on, off):
    """What the four neighbours of every pixel have: right, left, below, above (B, 4, H, W), and which of them are in the figure. off: what counts where there is no figure."""
    k = F.pad(on, (1, 1, 1, 1)); t = F.pad(t, (1, 1, 1, 1)); get = lambda v: torch.cat([v[..., 1:-1, 2:], v[..., 1:-1, :-2], v[..., 2:, 1:-1], v[..., :-2, 1:-1]], 1); k = get(k) > .5; return torch.where(k, get(t), off), k


def settle(t, on, jump, reach=3):
    """At the edge of an arm the depth of single pixels lies between the arm and the body, where nothing is. Such a pixel, one that fits to none of the 2x2 windows around it (those that reach out of the figure do not count) and has something clearly before and behind it, moves to the closer one of the two surfaces beside it."""
    k = on > .5; pool = lambda v, n, p=0: F.max_pool2d(v, n, 1, p); most, least = (pool(F.pad(v.masked_fill(~k, 99.), (1, 1, 1, 1), value=99.), 2) for v in (t, -t)); lost = k & (-pool(-(most + least), 2) > jump); n = 2 * reach + 1
    hi, lo = pool(t.masked_fill(~k | lost, -99.), n, reach), -pool((-t).masked_fill(~k | lost, -99.), n, reach); return torch.where(lost & (hi - t > jump) & (t - lo > jump) & (hi - lo > 4 * jump), torch.where(hi - t < t - lo, hi, lo), t)


def slopes(t, on, jump):
    """How fast t changes from pixel to pixel, across and down: the middle of both sides, but not over a jump, where a near part ends in front of a far one. t, on: (B, 1, H, W)"""
    n, k = beside(t, on, t); d = (n - t) * t.new_tensor([1, -1, 1, -1]).view(1, 4, 1, 1); k = (k & (d.abs() < jump)).float(); d = d * k; return [d[:, i:i + 2].sum(1) / k[:, i:i + 2].sum(1).clamp(min=1) for i in (0, 2)]


def lift(t, x, y, q, ox, oy): f = 1 - q * t; return torch.stack([(x - ox) * f, -(y - oy) * f, t], -1)


def sheet(t, on, jump, x, y, q, ox, oy, wide):
    """Places and forms of one splat per pixel on a surface. t, on: (B, 1, N, N). Returns (B, N, N, 3) and (B, N, N, 3, 3)."""
    h = 2 / t.shape[-1]; gx, gy = slopes(t, on, jump); t = t[:, 0]; f, X, Y = h * (1 - q * t), (x - ox) * q, (y - oy) * q
    a, b = torch.stack([f - X * gx, Y * gx, gx], -1), torch.stack([-X * gy, -f + Y * gy, gy], -1); n = F.normalize(torch.linalg.cross(a, b), dim=-1); return lift(t, x, y, q, ox, oy), torch.stack([wide * a, wide * b, THIN * h * n], -1)


def edge(t, end, stop, stops, on, jump):
    """Where a surface ends (at the outline, or in front of something farther away): how far it falls there to each neighbour, and how deep a wall could go: to end, or to what lies behind it there, or to stop, the other side of an arm, where stops is 1."""
    n, k = beside(t, on, end); deep = (t - n).clamp(min=0) * ((t - n > jump) | ~k); low = torch.minimum(n, torch.where(deep > 0, n, t)).amin(1, True); return deep, torch.where(stops > .5, torch.maximum(low, torch.minimum(stop, t)), low)


def wall(t, end, stop, stops, deep_, on, jump, x, y, q, ox, oy):
    """A wall goes down from every edge of a surface. deep_ (0 to 1): how much of the possible way it really goes. Returns which pixels have one, and for each of WALL splats its place, form and how far down it is. A wall goes a little too far, so that it overlaps with the one it meets and leaves no gap."""
    h = 2 / t.shape[-1]; deep, low = edge(t, end, stop, stops, on, jump); low = t - deep_ * (t - low); has = deep.amax(1) > 0
    e = F.normalize(torch.stack([deep[:, 0] - deep[:, 1], deep[:, 2] - deep[:, 3]], -1) + 1e-9, dim=-1).detach(); long = (t - low)[:, 0].clamp(min=0); o = torch.zeros_like(long); out = []
    for j in range(WALL):
        u = (j + .55) / (WALL - .5); d = t[:, 0] - u * long; f = 1 - q * d; a = torch.stack([-e[..., 1] * h * f, -e[..., 0] * h * f, o], -1); m = torch.stack([e[..., 0], -e[..., 1], o], -1); b = torch.stack([o, o, long / WALL + .3 * h], -1); out.append((lift(d, x, y, q, ox, oy), torch.stack([.7 * a, .6 * b, THIN * h * m], -1), u))
    return has, out


def ends(t, at, cells, gap=.08):
    """How far the matter goes on behind the first surface, for every cell of a picture: t (N,) and the cell at (N,) of all splats of a figure. NaN where nothing is."""
    order = (at.double() * 64 - t.double() if t.device.type == "cpu" else at.float() * 64 - t).argsort(); t, at = t[order], at[order]; last = torch.ones_like(at, dtype=torch.bool); last[:-1] = (at[1:] != at[:-1]) | (t[:-1] - t[1:] > gap); i = last.nonzero()[:, 0]; c = at[i]; new = torch.ones_like(c, dtype=torch.bool); new[1:] = c[1:] != c[:-1]; out = torch.full((cells,), float("nan"), device=t.device); out[c[new]] = t[i[new]]; return out


def true_join(m, t, at, on, N, cells=128, jump=.05):
    """How far the walls of the front and of the back should go, from the true surfaces m and the splats of the teacher's figure (their nearness t and place at, -1 to 1 in the photo). Returns (2, N, N), and where it counts."""
    ix = ((at + 1) / 2 * cells).long(); ok = ((ix >= 0) & (ix < cells)).all(1); t, ix = t[ok], ix[ok]; c = ix[:, 1] * cells + ix[:, 0]; mid = (m["front"] + m["back"]) / 2; out, where = [], []
    for sign, a, b in ((1, "front", "near"), (-1, "back", "far")):
        s = sign * m[a]; deep, low = edge(s, sign * mid, sign * m[b], m["hidden"], on, jump * (256 / N) ** .7); far = F.interpolate(ends(sign * t, c, cells * cells).view(1, 1, cells, cells), (N, N), mode="nearest"); k = (deep.amax(1, True) > 0) & (on > .5) & ~far.isnan() & (s - low > .02); out.append(((s - far.nan_to_num(0.)) / (s - low).clamp(min=.02)).clamp(0, 1)); where.append(k.float())
    return torch.cat(out, 1)[0], torch.cat(where, 1)[0]


def calm(join, where, r=4):
    """True joins without gaps and single wrong pixels: everywhere the middle value of the counted ones close by, or 1. join, where: (B, 2, N, N). Slow, only for looking at true surfaces."""
    B, C, H, W = join.shape; w = 2 * r + 1; v = torch.where(where > .5, join, torch.nan).cpu(); v = F.unfold(torch.nan_to_num(v, nan=9.).view(B * C, 1, H, W), w, padding=r).view(B * C, w * w, H, W); v = torch.where(v == 9, torch.nan, v); return v.nanmedian(1).values.nan_to_num(1.).view(B, C, H, W).to(join.device)


def figures(m, on, q, ox, oy, start=.5, step=1, wide=.62, solid=.98, jump=.05):
    """The answers of the network (or true maps) as one figure for each picture, in the space of the photo.
    m: front, back, near, far (B, 1, N, N): the four surfaces, near and far are the hidden ones. hidden (B, 1, N, N): is there something hidden? join (B, 2, N, N): how far walls go (only here: in student_figure.py they always go all the way). photo, c_back, c_near, c_far (B, 3, N, N): their colours. free: (B, K, 13), splats without a fixed place.
    on: the mask, 0 or 1. q, ox, oy: (B,). The maps can be every second pixel (step 2) of larger ones, beginning at start - .5. jump: a change of t between neighbours of a map of 256 pixels that is an end and not a slope"""
    N = on.shape[-1]; g = (torch.arange(N, device=on.device) * step + start) * 2 / (N * step) - 1; y, x = torch.meshgrid(g, g, indexing="ij"); q, ox, oy = (v.view(-1, 1, 1) for v in (q, ox, oy)); at = (x, y, q, ox, oy); jump = jump * (256 / N) ** .7
    yes, hid = on[:, 0] > .5, m["hidden"] * on; some = hid[:, 0] > .1; place, form, colour, firm, keep = [], [], [], [], []
    def add(p, f, c, s, k): place.append(p.flatten(1, 2)); form.append(f.flatten(1, 2)); colour.append(c.flatten(2).transpose(1, 2)); firm.append((solid * s).expand(len(on), N, N).flatten(1)); keep.append(k.flatten(1))
    m = dict(m, **{k: settle(m[k], on, 4 * jump) for k in ("front", "back")}, **{k: settle(m[k], on * (hid > .1), jump) for k in ("near", "far")})      # front and back have true steep places, so only the clear cases
    one = on.new_ones(1, 1, 1); mid = (m["front"] + m["back"]) / 2; meet = torch.where((~beside(on, on, on)[1]).any(1, True), (m["photo"] + m["c_back"]) / 2, -1.)     # at the outline, front and back meet in one colour
    for t, c, k, s in ((m["front"], m["photo"], yes, one), (m["back"], m["c_back"], yes, one), (m["near"], m["c_near"], some, hid[:, 0]), (m["far"], m["c_far"], some, hid[:, 0])): add(*sheet(t, on if s is one else on * (hid > .1), jump, *at, wide), c, s, k)
    for i, (sign, t, c, stop, other) in enumerate(((1, m["front"], m["photo"], m["near"], m["c_near"]), (-1, m["back"], m["c_back"], m["far"], m["c_far"]))):  # the back is a front seen in a mirror
        other = torch.where(hid > .5, other, torch.where(meet < 0, c, meet)); has, parts = wall(sign * t, sign * mid, sign * stop, hid, m["join"][:, i:i + 1], on, jump, x, y, sign * q, ox, oy); z = q.new_tensor([1, 1, sign])
        for p, f, u in parts: add(p * z, f * z[:, None], c + u * (other - c), one, has & yes)
    if "free" in m: p, a, b, c, s = m["free"].split([3, 3, 3, 3, 1], -1); n = F.normalize(torch.linalg.cross(a, b) + 1e-9, dim=-1); place.append(lift(p[..., 2], p[..., 0], p[..., 1], q[:, 0], ox[:, 0], oy[:, 0])); form.append(torch.stack([a, b, .004 * n], -1)); colour.append(c); firm.append(s[..., 0]); keep.append(s[..., 0] > .02)
    place, form, colour, firm, keep = (torch.cat(v, 1) for v in (place, form, colour, firm, keep)); return [dict(place=p[k], form=f[k], colour=c[k], solid=s[k]) for p, f, c, s, k in zip(place, form, colour, firm, keep)]


def to_world(figure, lens):
    """From the space of the photo to the space of the teacher's figure. lens: view (the camera of the photo), zoom, ox, oy, unit (how long half the square is there)."""
    p = figure["place"] * lens["unit"]; view = lens["view"].to(p.device); R, move = view[:3, :3], view[:3, 3] + p.new_tensor([0, 0, lens["zoom"] * lens["unit"]]); return dict(figure, place=(p - move) @ R, form=R.T @ figure["form"] * lens["unit"])


class Block(nn.Module):
    """One layer of the vision transformer DINOv2."""
    def __init__(self, dim=384, heads=6): super().__init__(); self.heads = heads; self.norm1, self.norm2 = nn.LayerNorm(dim, 1e-6), nn.LayerNorm(dim, 1e-6); self.qkv, self.out, self.fc1, self.fc2 = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim), nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim); self.scale1, self.scale2 = nn.Parameter(torch.ones(dim)), nn.Parameter(torch.ones(dim))

    def forward(self, x):
        B, N, D = x.shape; q, k, v = self.qkv(self.norm1(x)).view(B, N, 3, self.heads, D // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.scale1 * self.out(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D)); return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class Look(nn.Module):
    """DINOv2: it already knows what bodies, arms and faces look like. Gives four stages of what it sees. Nothing new is added inside it and it learns slowly: otherwise it forgets all that in the first few hundred steps."""
    def __init__(self, blocks=12, grid=24, dim=384):
        super().__init__(); self.grid, self.dim = grid, dim; self.patch = nn.Conv2d(3, dim, 14, 14); self.first, self.place = nn.Parameter(torch.zeros(1, 1, dim)), nn.Parameter(torch.zeros(1, grid * grid + 1, dim)); self.blocks = nn.ModuleList(Block(dim, dim // 64) for _ in range(blocks))
        self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)); self.register_buffer("wide", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def start(self, file):
        """The trained weights of facebook/dinov2-small or -base."""
        from safetensors.torch import load_file
        w = load_file(file); p = w["embeddings.position_embeddings"]; q = F.interpolate(p[:, 1:].view(1, 37, 37, self.dim).permute(0, 3, 1, 2), (self.grid,) * 2, mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)
        with torch.no_grad():
            self.place.copy_(torch.cat([p[:, :1], q], 1)); self.first.copy_(w["embeddings.cls_token"]); self.patch.weight.copy_(w["embeddings.patch_embeddings.projection.weight"]); self.patch.bias.copy_(w["embeddings.patch_embeddings.projection.bias"])
            for i, b in enumerate(self.blocks):
                k = f"encoder.layer.{i}."; b.scale1.copy_(w[k + "layer_scale1.lambda1"]); b.scale2.copy_(w[k + "layer_scale2.lambda1"])
                for part in ("weight", "bias"):
                    b.qkv.get_parameter(part).copy_(torch.cat([w[f"{k}attention.attention.{n}.{part}"] for n in ("query", "key", "value")]))
                    for mine, theirs in (("out", "attention.output.dense"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2"), ("norm1", "norm1"), ("norm2", "norm2")): b.get_submodule(mine).get_parameter(part).copy_(w[f"{k}{theirs}.{part}"])
        return self

    def forward(self, x, m):
        """x: the photo on black, m: the mask. The ground becomes grey, which says nothing to DINOv2."""
        s = self.grid * 14; x = F.interpolate((x - self.mean * m) / self.wide, (s, s), mode="bilinear", align_corners=False); x = self.patch(x).flatten(2).transpose(1, 2); x = torch.cat([self.first.expand(len(x), -1, -1), x], 1) + self.place; out = []; n = len(self.blocks)
        for i, b in enumerate(self.blocks):
            x = b(x)
            if (i + 1) * 4 % n < 4: out.append(x)
        return out


class Res(nn.Module):
    def __init__(self, dim, drop=0.): super().__init__(); self.a, self.b = nn.Conv2d(dim, dim, 3, 1, 1), nn.Conv2d(dim, dim, 3, 1, 1); self.n, self.k, self.drop = nn.GroupNorm(8, dim), nn.GroupNorm(8, dim), nn.Dropout2d(drop); nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, x): return x + self.b(self.drop(F.silu(self.k(self.a(F.silu(self.n(x)))))))


def balloon(m, turns=(12, 16, 24, 32)):
    """Half the thickness of a balloon with this outline (B, 1, 64, 64), in halves of the square: a disc becomes a ball. The root of u, where u bends by -4 everywhere and is 0 at the outline. Coarse to fine, because on a small grid it settles quickly."""
    u = None; k = m.new_tensor([[0, .25, 0], [.25, 0, .25], [0, .25, 0]])[None, None]; n = m.shape[-1]
    for i, t in enumerate(turns):
        s = 2 ** (len(turns) - 1 - i); a = F.avg_pool2d(m, s) if s > 1 else m; a = ((a - .25) * 2).clamp(0, 1); u = torch.zeros_like(a) if u is None else F.interpolate(u, scale_factor=2., mode="bilinear", align_corners=False)
        for _ in range(t): u = a * (F.conv2d(u, k, padding=1) + (2 * s / n) ** 2)
    return (u + 1e-6).sqrt() * (m > .02)


def sides(like, z, m, h, near=7., rim=14.):
    """The colour of the outline at the same height, for every place: what a coat has at its left and right edge, it will have behind too. The nearer edge counts more. like (B, K, H, W): what the network says about each place of the photo, z: the photo, m: the mask, h: how thick a balloon is there (0 at the outline; what counts most is a little further inside, because the outline itself is often dark). Returns (B, K, 3, H, W)."""
    x = torch.arange(z.shape[-1], device=z.device, dtype=z.dtype); w = ((like - rim * (h - .18).abs() + (m + 1e-6).log())[..., None, :] - (x[:, None] - x[None]).abs() / near).softmax(-1); return torch.einsum("bkyxo,bcyo->bkcyx", w, z)


def plain(z, mask):
    """The photo on 64 x 64 places, only from pixels that the figure covers fully: those at the outline have something of the black ground."""
    w = ((mask - .7) / .25).clamp(0, 1); a, b = F.avg_pool2d(z * w, 4), F.avg_pool2d(w, 4); c, d = F.avg_pool2d(z, 4), F.avg_pool2d(mask, 4); wide = lambda v: F.avg_pool2d(v, 5, 1, 2); return (a + .02 * wide(a) + 1e-4 * c) / (b + .02 * wide(b) + 1e-4 * d + 1e-7)


def even(c, m, reach=3., wide=4., same=.05, turns=2):
    """The same colours (B, K, 3, H, W) as they would go round a back. First a narrow band is overruled when the places above and below agree on another colour: hands beside a coat do not make a yellow belt behind. Then small jumps from one row to the next go, which would be stripes. Where the colour really changes, at a hem or a collar, it stays sharp."""
    y = torch.arange(c.shape[-2], device=c.device, dtype=c.dtype); off = (y[:, None] - y[None]).square(); there = ((m[:, 0].amax(-1) > .3).to(c) + 1e-6).log()[:, None, None, None]; near = lambda r: there - off / (2 * r ** 2); c = c.permute(0, 1, 4, 2, 3); apart = lambda v: (v[..., :, None] - v[..., None, :]).abs().mean(3)      # c: (B, K, W, 3, H)
    c = c @ (near(wide) - near(wide).softmax(-1) @ apart(c) / .006).softmax(-1).transpose(-1, -2)
    for _ in range(turns): c = c @ (near(reach) - apart(c) / same).softmax(-1).transpose(-1, -2)
    return c.permute(0, 1, 3, 4, 2)


class Net(nn.Module):
    """photo (B, 3, 256, 256) on black and mask (B, 1, 256, 256), both 0 to 1 -> the maps for figures(), pitch in degrees and q.
    Shape: a balloon with the outline of the photo is the first guess. The network says how much thicker or thinner each place is, and how near it is. All this on 64 x 64 places, which is enough.
    Colour of what the photo does not show: each place chooses one of a few colours that are in the photo: PALETTE colours of its parts, the colour of the front at the same place, and three of the outline at the same height, see sides(). A choice and no mixture: a mixture would be fog."""
    ROWS, MORE = 2, 3; CHOICES = PALETTE + 2 + ROWS; SHAPE = dict(mid=1, thick=1, extra=1, near=1, far=1, hidden=1, join=2)

    def __init__(self, blocks=12, grid=24, dim=384, wide=(32, 128, 192), drop=.1, sharp=3.):
        super().__init__(); a, c, d = wide; self.sharp = sharp; self.look = Look(blocks, grid, dim); self.norm = nn.ModuleList(nn.LayerNorm(dim) for _ in range(4)); self.take = nn.ModuleList(nn.Conv2d(dim, d, 1) for _ in range(4)); self.miss = nn.Dropout2d(drop)
        self.s64 = nn.Sequential(nn.Conv2d(6, a, 4, 2, 1), nn.SiLU(), nn.Conv2d(a, c, 4, 2, 1), Res(c)); self.hint = nn.Conv2d(3 + 1 + 2 + 2 + 3 + 6, c, 1); self.s32 = nn.Conv2d(c, d, 3, 2, 1); self.all = nn.Sequential(nn.LayerNorm(2 * dim), nn.Linear(2 * dim, d), nn.SiLU(), nn.Dropout(drop), nn.Linear(d, d))
        self.d32 = nn.Sequential(Res(d, drop), Res(d, drop), Res(d, drop)); self.up = nn.Conv2d(d, c, 1); self.shape, self.paint = (nn.Sequential(Res(c, drop), Res(c, drop), nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, n, 1)) for n in (sum(self.SHAPE.values()), self.MORE * (self.CHOICES + 1))); self.rough = nn.Conv2d(d, 2, 1)
        self.pick = nn.Conv2d(c, PALETTE + self.ROWS, 1); self.cam = nn.Linear(d, 3)
        for m in (self.shape[-1], self.paint[-1], self.rough, self.cam): nn.init.normal_(m.weight, std=.005); nn.init.zeros_(m.bias)
        g = (torch.arange(64) + .5) / 32 - 1; self.register_buffer("cells", torch.stack(torch.meshgrid(g, g, indexing="ij")[::-1])[None]); g = (torch.arange(SIDE) + .5) * 2 / SIDE - 1; self.register_buffer("grid", torch.stack(torch.meshgrid(g, g, indexing="ij")[::-1])[None])

    lean, trust = 1., 3.      # how much more the colours of the outline are trusted: in training, and afterwards. The longer it learns, the more wrong patches of the teacher's backs it knows by heart and paints on new figures. 3 takes them away. Chosen by eye on val, where a white coat stays white (dB +.05, likeness from behind +.003). On 30 other new figures it looks a little calmer and measures the same (dB +.01, likeness from behind -.005)
    twice = False       # look at the photo and at its mirror image, and take the middle of both answers

    def think(self, z, mask, z64, m64, h, B, mean, rim):
        """The raw answers: shape, camera, the rough shape, which colours to pick and which one each place gets."""
        seen = [n(s) for n, s in zip(self.norm, self.look(z, mask))]; every = self.all(torch.cat([seen[-1][:, 0], seen[-1][:, 1:].mean(1)], 1)); G = self.look.grid
        c = self.s64(torch.cat([z * 2 - 1, mask, self.grid.expand(B, -1, -1, -1)], 1)) + self.hint(torch.cat([z64 * 2 - 1, m64, self.cells.expand(B, -1, -1, -1), h, h.square(), (z64 - mean(z64)) * m64, rim * m64, (z64 - rim) * m64], 1)); d = self.s32(c) + every[..., None, None]
        for t, s in zip(self.take, seen): d = d + F.interpolate(t(self.miss(s[:, 1:].transpose(1, 2).reshape(B, -1, G, G))), (32, 32), mode="bilinear", align_corners=False)
        d = self.d32(d); up2 = lambda v: F.interpolate(v, scale_factor=2., mode="bilinear", align_corners=False); c = c + self.up(up2(d)); w = F.avg_pool2d(m64, 2)
        return self.shape(c).float(), self.cam(every + (d * w).sum((2, 3)) / w.sum((2, 3)).clamp(min=1e-3)).float(), up2(self.rough(d).float()), self.pick(c).float(), self.paint(c).float()

    def forward(self, photo, mask):
        B = len(photo); light = (photo.mean(1, True) * mask).sum((1, 2, 3), True) / mask.sum((1, 2, 3), True).clamp(min=1) + 1e-4; power = (math.log(.5) / light.clamp(.01, .99).log()).clamp(.5, 1.); z = photo.clamp(min=1e-4) ** power  # a dark photo is made brighter first
        m64 = F.avg_pool2d(mask, 4); z64 = plain(z, mask); h = balloon(m64); mean = lambda v, w=m64: (v * w).sum((2, 3), True) / w.sum((2, 3), True).clamp(min=1e-3)
        rim = even(sides(h * 0, z64, m64, h), m64)[:, 0]; got = self.think(z, mask, z64, m64, h, B, mean, rim)      # rim: what the outline says about the colour behind
        if self.twice: f = lambda v: v.flip(-1); got = [(a + (f(b) if a.ndim == 4 else b)) / 2 for a, b in zip(got, self.think(f(z), f(mask), f(z64), f(m64), f(h), B, mean, f(rim)))]
        y, cam, rough, p, q = got; y = dict(zip(self.SHAPE, y.split(list(self.SHAPE.values()), 1))); up2 = lambda v: F.interpolate(v, scale_factor=2., mode="bilinear", align_corners=False)
        w = (m64 + 1e-4); big = lambda v: F.interpolate(v * w, (SIDE, SIDE), mode="bilinear", align_corners=False) / F.interpolate(w, (SIDE, SIDE), mode="bilinear", align_corners=False)      # outside of the figure nothing is known, so it does not count
        mid = .5 * (y["mid"] + rough[:, :1]); zero = .3 * cam[:, 2].view(-1, 1, 1, 1); mid = mid - mean(mid) + zero; thick = 1.5 * h * (y["thick"] + rough[:, 1:]).clamp(-4, 2).exp() + .5 * F.softplus(y["extra"] - 4)
        front, back, near, far = mid + thick / 2, mid - thick / 2, mid + thick / 2 - thick * torch.sigmoid(y["near"] - 1), mid - thick / 2 + thick * torch.sigmoid(y["far"])
        # the colours that a place can choose from
        w0 = (p[:, :PALETTE] + (m64 + 1e-6).log() * 2).flatten(2).softmax(-1); parts = w0 @ z64.flatten(2).transpose(1, 2); rows = even(sides(p[:, PALETTE:], z64, m64, h), m64); here = F.avg_pool2d(z64 * m64, 5, 1, 2) / F.avg_pool2d(m64, 5, 1, 2).clamp(min=1e-3)
        choice = torch.cat([parts[..., None, None].expand(-1, -1, -1, 64, 64), here[:, None], rim[:, None], rows], 1); q = q.view(B, self.MORE, self.CHOICES + 1, 64, 64); log = q[:, :, :-1] + q.new_tensor([0.] * (PALETTE + 1) + [self.lean if self.training else self.trust] * (self.ROWS + 1)).view(1, 1, -1, 1, 1); shade = (.5 * torch.tanh(q[:, :, -1:]))
        m128 = F.avg_pool2d(mask, 2); w2 = F.interpolate(w, (128, 128), mode="bilinear", align_corners=False); at128 = lambda v: F.interpolate(v * w, (128, 128), mode="bilinear", align_corners=False) / w2; fine = at128(choice.flatten(1, 2)).view(B, self.CHOICES, 3, 128, 128)
        def dye(i): s = (at128(log[:, i]) * self.sharp).softmax(1); return (torch.einsum("bkyx,bkcyx->bcyx", s, fine) * at128(shade[:, i]).exp()).clamp(1e-4, 1) ** (1 / power)
        c3 = [F.interpolate(dye(i), (SIDE, SIDE), mode="bilinear", align_corners=False) for i in range(self.MORE)]
        out = dict(front=big(front), back=big(back), near=big(near), far=big(far), hidden=big(torch.sigmoid(y["hidden"] - 1)), join=big(torch.sigmoid(y["join"] + 1)), c_back=c3[0], c_near=c3[1], c_far=c3[2], pitch=45 * torch.tanh(cam[:, 0] / 3), q=.45 * torch.sigmoid(cam[:, 1] - 1))
        if self.training or getattr(self, "tell", False): out.update(log=log, shade=shade, choice=choice, power=power, zero=zero, w=m64, balloon=h)
        return out
