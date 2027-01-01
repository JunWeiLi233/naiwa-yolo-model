"""Draws Gaussian splats with PyTorch, and can learn from the picture: gradients go back into every splat. On a Mac it runs on the GPU, elsewhere slowly on the CPU.

A splat scene is a dict of tensors: place (N, 3), size (N, 3), turn (N, 4) as w x y z, colour (N, 3) from 0 to 1, solid (N,) from 0 to 1. y points up, and the front looks at +z."""
import functools, math

import numpy as np
import torch

TILE, REACH = 16, 9.  # tiles of 16 pixels; a splat ends at 3 sigma

METAL = """
#include <metal_stdlib>
using namespace metal;
// Pixels are drawn front to back. spots: x y in pixels, a b c of the inverse form, opacity. paint: colour and depth.
static inline float4 weigh(device const float* s, float2 p) { float2 d = p - float2(s[0], s[1]); return float4(d, s[2] * d.x * d.x + 2 * s[3] * d.x * d.y + s[4] * d.y * d.y, s[5]); }
kernel void draw(device float* out [[buffer(0)]], device const float* spots [[buffer(1)]], device const float4* paint [[buffer(2)]], device const int* first [[buffer(3)]], device const int* list [[buffer(4)]],
                 constant int& W [[buffer(5)]], uint at [[thread_position_in_grid]]) {
  int x = at % W, y = at / W, across = (W + 15) / 16, t = (y / 16) * across + x / 16; float2 p = float2(x + .5, y + .5); float4 c = 0; float T = 1;
  for (int k = first[t]; k < first[t + 1]; k++) {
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
"""


@functools.lru_cache(1)
def metal(): return torch.mps.compile_shader(METAL)


class Draw(torch.autograd.Function):
    @staticmethod
    def forward(ctx, spots, paint, first, pairs, W, H):
        out = torch.empty(H * W, 5, device=spots.device); metal().draw(out, spots.contiguous(), paint.contiguous(), first, pairs, W, threads=H * W); ctx.save_for_backward(spots, paint, first, pairs); ctx.W = W; return out.view(H, W, 5)

    @staticmethod
    def backward(ctx, g):
        spots, paint, first, pairs = ctx.saved_tensors; a, b = torch.zeros_like(spots), torch.zeros_like(paint)
        metal().learn(g.contiguous().view(-1, 5), spots.contiguous(), paint.contiguous(), first, pairs, ctx.W, a, b, threads=g.shape[0] * g.shape[1]); return a, b, None, None, None, None


def draw_plain(spots, paint, first, pairs, W, H):
    """The same without Metal: one tile after the other. Slow, for the CPU and for checking."""
    across = (W + TILE - 1) // TILE; out = torch.zeros(H, W, 5, device=spots.device, dtype=spots.dtype); out[..., 4] = 1; rows = []
    for y in range(0, H, TILE):
        cells = []
        for x in range(0, W, TILE):
            h, w = min(TILE, H - y), min(TILE, W - x); t = y // TILE * across + x // TILE; i = pairs[first[t]:first[t + 1]].long()
            if not len(i): cells.append(out[y:y + h, x:x + w]); continue
            Y, X = torch.meshgrid(torch.arange(y, y + h, device=spots.device) + .5, torch.arange(x, x + w, device=spots.device) + .5, indexing="ij"); s = spots[i]; dx, dy = X[..., None] - s[:, 0], Y[..., None] - s[:, 1]
            q = s[:, 2] * dx * dx + 2 * s[:, 3] * dx * dy + s[:, 4] * dy * dy; a = torch.where(q > REACH, 0., (s[:, 5] * torch.exp(-.5 * q)).clamp(max=.999)); T = torch.cumprod(1 - a, -1); before = torch.cat([torch.ones_like(T[..., :1]), T[..., :-1]], -1)
            cells.append(torch.cat([(before * a) @ paint[i], T[..., -1:]], -1))
        rows.append(torch.cat(cells, 1))
    return torch.cat(rows)


def turn_to_matrix(q):
    w, x, y, z = torch.nn.functional.normalize(q, dim=-1).unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(*q.shape[:-1], 3, 3)


def camera(yaw=0., pitch=0., far=4., middle=(0, 0, 0)):
    """World to camera, 4 x 4. yaw 0 looks at the front, 90 at the side that is on the right of the picture. The camera looks along its own -z."""
    a, b = math.radians(yaw), math.radians(pitch); ca, sa, cb, sb = math.cos(a), math.sin(a), math.cos(b), math.sin(b)
    R = np.array([[ca, 0, -sa], [-sa * sb, cb, -ca * sb], [sa * cb, sb, ca * cb]]); m = np.eye(4); m[:3, :3] = R; m[:3, 3] = -R @ np.asarray(middle, float); m[2, 3] -= far; return torch.tensor(m, dtype=torch.float32)


def draw(scene, view, focal, size, offset=(0., 0.), back=None, plain=None):
    """Returns the picture (H, W, 3), how solid it is (H, W) and the depth (H, W). focal in pixels, size (W, H), offset: how far the middle is moved, in pixels. back: a colour behind it."""
    W, H = size; dev = scene["place"].device; view = view.to(dev); R = view[:3, :3]; p = scene["place"] @ R.T + view[:3, 3]; d = -p[:, 2]; good = d > 1e-2; z = torch.where(good, d, 1.)
    M = R @ (turn_to_matrix(scene["turn"]) * scene["size"][:, None]); u, v = p[:, 0] / z, -p[:, 1] / z  # v points down, as in pictures
    J = torch.stack([focal / z, torch.zeros_like(z), focal * u / z, torch.zeros_like(z), -focal / z, focal * v / z], -1).view(-1, 2, 3); K = J @ M
    xx, xy, yy = (K[:, 0] ** 2).sum(-1) + .1, (K[:, 0] * K[:, 1]).sum(-1), (K[:, 1] ** 2).sum(-1) + .1; det = (xx * yy - xy * xy).clamp(min=1e-8)
    mx, my = W / 2 + offset[0] + focal * u, H / 2 + offset[1] + focal * v; spots = torch.stack([mx, my, yy / det, -xy / det, xx / det, scene["solid"]], -1); paint = torch.cat([scene["colour"], d[:, None]], -1)
    with torch.no_grad():
        rx, ry = (REACH * xx) ** .5, (REACH * yy) ** .5; across, down = (W + TILE - 1) // TILE, (H + TILE - 1) // TILE
        seen = good & (mx + rx > 0) & (mx - rx < W) & (my + ry > 0) & (my - ry < H) & (scene["solid"] > 1e-3); i = seen.nonzero()[:, 0]; i = i[d[i].argsort()]
        lo = lambda m, r, n: ((m - r)[i] / TILE).floor().clamp(0, n - 1).long(); hi = lambda m, r, n: ((m + r)[i] / TILE).floor().clamp(0, n - 1).long()
        x0, x1, y0, y1 = lo(mx, rx, across), hi(mx, rx, across), lo(my, ry, down), hi(my, ry, down); w = x1 - x0 + 1; n = w * (y1 - y0 + 1); who = torch.repeat_interleave(torch.arange(len(i), device=dev), n); k = torch.arange(len(who), device=dev) - torch.repeat_interleave(n.cumsum(0) - n, n)
        tile = (y0[who] + k // w[who]) * across + x0[who] + k % w[who]; put = (tile * max(1, len(i)) + who).argsort(); pairs = i[who[put]].int(); first = torch.zeros(across * down + 1, dtype=torch.long, device=dev); first[1:] = torch.bincount(tile, minlength=across * down).cumsum(0); first = first.int()
    if plain is None: plain = dev.type != "mps"
    if not len(pairs): out = torch.zeros(H, W, 5, device=dev); out[..., 4] = 1
    else: out = (draw_plain if plain else Draw.apply)(spots, paint, first, pairs, W, H)
    solid = 1 - out[..., 4]; rgb = out[..., :3]
    if back is not None: rgb = rgb + out[..., 4:] * torch.as_tensor(back, dtype=rgb.dtype, device=dev)
    return rgb, solid, out[..., 3] / solid.clamp(min=1e-6)
