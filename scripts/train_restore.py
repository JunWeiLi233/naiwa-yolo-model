"""Train the restore model: `erase` learns to remove watermarks, `upscale` learns to repair and enlarge.

usage: train_restore.py erase LISTS.json erase.pt [--steps N] [--batch N]
       train_restore.py upscale SHARP.json upscale.pt --eraser erase.pt --start RealESRGAN_x4plus.pth [--steps N] [--batch N]
       train_restore.py detail SHARP.json detail_out.pt --eraser erase.pt --start upscale.pt --base detail.pt [--steps N] [--batch 1]
Both lists: {"train": [pictures without watermark], "val": [...], "extra": [other clean pictures, optional]}
SHARP.json must hold only sharp pictures, 480 pixels or more on the short side: the model copies what it is shown.
"""
import argparse, copy, json, math, random, time
from functools import lru_cache

import numpy as np
import torch
import torch.nn.functional as F

from restore_data import load, sample
from restore_nets import Critic, Eraser, Upscaler

cached = lru_cache(40)(load)  # per worker; more fills the memory


def tensor(a): return torch.from_numpy(np.array(a)).permute(2, 0, 1).float() / 255


def erase_item(r, files, extra):
    im = cached(r.choice(extra if extra and r.random() < .15 else files))
    low, clean, _, m = sample(r, im, 256, 1, math.exp(r.uniform(math.log(230), math.log(950))), p_mark=.8, p_caption=.6)
    return tensor(low), tensor(clean), torch.from_numpy(m.copy())[None]


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, item, *args): self.item, self.args = item, args

    def __iter__(self):
        torch.set_num_threads(1); r = random.Random(torch.initial_seed())
        while True: yield self.item(r, *self.args)


def fixed(item, n, *args):
    r = random.Random(7); return [torch.stack(t) for t in zip(*[item(r, *args) for _ in range(n)])]


def psnr(a, b): return -10 * torch.log10(((a - b) ** 2).mean() + 1e-8).item()


def paste(x, y, p): return x * (1 - p) + y * p


def erase_loss(y, z, clean, m):
    t = F.max_pool2d((m > .03).float(), 3, 1, 1); p = z.sigmoid()
    w = 1 + 30 * t; e = (y - clean).abs(); d = y - clean
    grad = ((d[..., 1:] - d[..., :-1]).abs() * w[..., 1:]).mean() + ((d[..., 1:, :] - d[..., :-1, :]).abs() * w[..., 1:, :]).mean()
    where = F.binary_cross_entropy_with_logits(z, t, pos_weight=torch.tensor(3., device=z.device)) + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return (e * w).mean() + .5 * grad + .3 * where


@torch.no_grad()
def erase_score(net, val, dev):
    """Inside the watermark: how close to the clean picture, before and after. Then hits and false alarms of the mask."""
    ys, ps = [], []
    for x in val[0].split(8): y, z = net(x.to(dev)); ys.append(y.float().cpu()); ps.append(z.float().sigmoid().cpu())
    y, p = torch.cat(ys), torch.cat(ps); x, c, m = val; t = F.max_pool2d((m > .03).float(), 3, 1, 1) > 0; out = paste(x, y, (p > .5).float()).clamp(0, 1); k = t.expand_as(x); none = ~t.flatten(1).any(1)
    return f"inside mark {psnr(x[k], c[k]):.2f} -> {psnr(out[k], c[k]):.2f} dB | mask IoU {((p > .5) & t).sum() / ((p > .5) | t).sum():.3f} | false area on unmarked {(p[none] > .5).float().mean() * 100:.3f}%"


def upscale_item(r, files, extra):
    im = cached(r.choice(extra if extra and r.random() < .25 else files))
    low, _, big, m = sample(r, im, 96, 4, max(im.size) * r.uniform(.6, 1.25) / 4, p_mark=.5)
    ys, xs = np.nonzero(m > .03)  # the part to learn from: near the watermark when there is one
    if len(xs) and r.random() < .7: i = r.randrange(len(xs)); x, y = xs[i] - r.randint(8, 56), ys[i] - r.randint(8, 56)
    else: x, y = r.randint(0, 32), r.randint(0, 32)
    x, y = (int(min(max(v, 0), 32)) for v in (x, y))
    return tensor(low), tensor(big[y * 4:y * 4 + 256, x * 4:x * 4 + 256]), torch.tensor([x, y])


class Look(torch.nn.Module):
    """Compares pictures by the first layers of a trained YOLO11m, which see edges and textures, not single pixels."""

    def __init__(self, weights="../yolo11m.pt"):
        super().__init__()
        from ultralytics import YOLO
        self.net = YOLO(weights).model.float().model[:5].eval().requires_grad_(False)

    def forward(self, a, b):
        loss = 0
        for layer in self.net:
            a, b = layer(a), layer(b); s = b.pow(2).mean((0, 2, 3), keepdim=True).sqrt() + 1e-3; loss = loss + ((a - b) / s).abs().mean()
        return loss / len(self.net)


def sharpen(x):
    """The target is made a little crisper than the source picture."""
    k = torch.tensor([1., 4., 6., 4., 1.], device=x.device); k = (k[:, None] * k[None] / 256).expand(3, 1, 5, 5)
    return (x + .5 * (x - F.conv2d(F.pad(x, (2,) * 4, mode="replicate"), k, groups=3))).clamp(0, 1)


def cut(x, at, size=64): return torch.stack([p[:, y:y + size, x0:x0 + size] for p, (x0, y) in zip(x, at.tolist())])


@torch.no_grad()
def erased(eraser, x):
    y, z = eraser(x); return paste(x, y.float(), (z.float().sigmoid() > .5).float()).clamp(0, 1)


@torch.no_grad()
def upscale_score(net, look, val, dev):
    e = [(net(x[None].to(dev)).float().clamp(0, 1), y[None].to(dev)) for x, y in zip(*val)]
    return f"{np.mean([psnr(a, b) for a, b in e]):.2f} dB | look {np.mean([look(a, b).item() for a, b in e]):.4f}"


def train_erase(a, L, dev):
    val = fixed(erase_item, 96, L["val"], None); net, critic, look = Eraser().to(dev), Critic().to(dev), Look().to(dev); bce = F.binary_cross_entropy_with_logits
    if a.start: net.load_state_dict(torch.load(a.start, map_location=dev))
    ema = copy.deepcopy(net).requires_grad_(False); opt = torch.optim.AdamW(net.parameters(), a.lr or 4e-4, (.9, .99), weight_decay=1e-4)
    copt = torch.optim.Adam(critic.parameters(), 2e-4, (.9, .99)); data = stream(erase_item, L, a.batch); t0 = time.time(); run = 0
    for i in range(1, a.steps + 1):
        pace(opt, i, a.steps, a.lr or 4e-4); batch = [t.to(dev) for t in next(data)]
        x, clean, m = batch
        with torch.autocast(dev, dtype=torch.bfloat16): y, z = net(x)
        loss = erase_loss(y.float(), z.float(), clean, m); near = F.max_pool2d((m > .03).float(), 5, 1, 2); out = paste(clean, y.float(), near)  # judged only where the watermark was
        critic.requires_grad_(False); v = critic(out); real = (bce(v, torch.ones_like(v), reduction="none") * near).sum() / (near.sum() + 1)
        loss = loss + a.look * 5 * look(out, clean) + (a.critic * real if i > 300 else 0)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); follow(ema, net, i)
        critic.requires_grad_(True); v, u = critic(clean), critic(out.detach())
        c = ((bce(v, torch.ones_like(v), reduction="none") + bce(u, torch.zeros_like(u), reduction="none")) * near).sum() / (near.sum() + 1); copt.zero_grad(); c.backward(); copt.step()
        run = run * .98 + loss.detach() * .02 if i > 1 else loss.detach()
        if i % 500 == 0 or i == a.steps:
            print(f"{i} {(time.time() - t0) / 60:.0f} min loss {run.item():.4f} | {erase_score(ema.eval(), val, dev)}", flush=True); torch.save(ema.state_dict(), a.out)


def train_upscale(a, L, dev):
    eraser = Eraser().to(dev).eval().requires_grad_(False); eraser.load_state_dict(torch.load(a.eraser, map_location=dev))
    net, critic, look = Upscaler().to(dev), Critic().to(dev), Look().to(dev)
    if a.start: w = torch.load(a.start, map_location=dev, weights_only=True); net.load_state_dict(w.get("params_ema", w))
    low, big, at = fixed(upscale_item, 48, L["val"], None); val = cut(erased(eraser, low.to(dev)), at).cpu(), big
    ema = copy.deepcopy(net).requires_grad_(False); lr = a.lr or 1e-4; print("start", upscale_score(ema, look, val, dev), flush=True)
    opt, copt = torch.optim.Adam(net.parameters(), lr, (.9, .99)), torch.optim.Adam(critic.parameters(), lr * 2, (.9, .99))
    data = stream(upscale_item, L, a.batch); t0 = time.time(); run = torch.zeros(4, device=dev); warm = 300; bce = F.binary_cross_entropy_with_logits
    for i in range(1, a.steps + 1):
        pace(opt, i, a.steps, lr); low, big, at = next(data); x, y = cut(erased(eraser, low.to(dev)), at), sharpen(big.to(dev))
        with torch.autocast(dev, dtype=torch.bfloat16): out = net(x)
        out = out.float(); critic.requires_grad_(False); real = torch.zeros((), device=dev)
        pix, seen = (out - y).abs().mean(), look(out, y); loss = pix + a.look * seen
        if i > warm:  # the critic learns alone first
            v = critic(out); real = bce(v, torch.ones_like(v)); loss = loss + a.critic * real
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step(); follow(ema, net, i)
        critic.requires_grad_(True)
        v, u = critic(y), critic(out.detach()); c = bce(v, torch.ones_like(v)) + bce(u, torch.zeros_like(u)); copt.zero_grad(); c.backward(); copt.step()
        run = run * .98 + torch.stack([pix, seen, real, c]).detach() * .02 if i > 1 else torch.stack([pix, seen, real, c]).detach()
        if i % 250 == 0 or i == a.steps:
            print(f"{i} {(time.time() - t0) / 60:.0f} min pixel {run[0]:.4f} look {run[1]:.4f} critic {run[2]:.3f} {run[3]:.3f} | {upscale_score(ema, look, val, dev)}", flush=True); torch.save(ema.state_dict(), a.out)


def detail_item(r, files, extra):
    im = cached(r.choice(extra if extra and r.random() < .25 else files))
    low, _, big, _ = sample(r, im, 128, 4, max(im.size) * r.uniform(.7, 1.1) / 4, p_mark=.4, p_caption=.4)
    return tensor(low), tensor(big)


class Extra(torch.nn.Module):
    """A frozen layer plus a small trained one (LoRA)."""

    def __init__(self, layer, rank=8):
        super().__init__(); self.layer = layer; conv = isinstance(layer, torch.nn.Conv2d); o, i = layer.weight.shape[:2]
        self.a = torch.nn.Conv2d(i, rank, layer.kernel_size, layer.stride, layer.padding, bias=False) if conv else torch.nn.Linear(i, rank, bias=False)
        self.b = torch.nn.Conv2d(rank, o, 1, bias=False) if conv else torch.nn.Linear(rank, o, bias=False)
        torch.nn.init.normal_(self.a.weight, std=1 / rank); torch.nn.init.zeros_(self.b.weight)

    def forward(self, x): return self.layer(x) + self.b(self.a(x))

    def merged(self):
        w = self.layer.weight; a, b = self.a.weight.float(), self.b.weight.float()
        return (w.float() + (torch.einsum("or,rihw->oihw", b[:, :, 0, 0], a) if a.ndim == 4 else b @ a)).to(w.dtype)


def add_layers(net, skip=("time_emb",)):
    for name, m in list(net.named_modules()):
        for k, c in list(m.named_children()):
            if isinstance(c, (torch.nn.Linear, torch.nn.Conv2d)) and not isinstance(m, Extra) and not any(v in f"{name}.{k}" for v in skip): setattr(m, k, Extra(c))


def merged_state(net):
    out = {k.replace(".layer.", "."): v for k, v in net.state_dict().items() if not k.endswith((".a.weight", ".b.weight"))}
    for name, m in net.named_modules():
        if isinstance(m, Extra): out[name + ".weight"] = m.merged()
    return {k: v.cpu() for k, v in out.items()}


def train_detail(a, L, dev):
    from torch.utils.checkpoint import checkpoint
    from restore_sd import Detail, Res, Transformer, one_step
    load_ = lambda net, f: (net.load_state_dict({k: v.float() for k, v in torch.load(f, map_location="cpu", weights_only=True).items()}), net.to(dev).eval().requires_grad_(False))[1]
    eraser, up, critic, look = load_(Eraser(), a.eraser), load_(Upscaler(), a.start), Critic().to(dev), Look().to(dev)
    with torch.device("meta"): net = Detail()
    net.load_state_dict(torch.load(a.base, map_location="cpu", weights_only=True, mmap=True), assign=True); net.requires_grad_(False); add_layers(net.unet); net.to(dev)
    for m in net.modules():  # saves memory: middle results are computed again when needed
        if isinstance(m, (Res, Transformer)): m.forward = (lambda f: lambda *x: checkpoint(f, *x, use_reentrant=False))(m.forward)
    new = [p for p in net.parameters() if p.requires_grad]; print(f"{sum(p.numel() for p in new) / 1e6:.1f}M new weights", flush=True)
    lr = a.lr or 5e-5; opt, copt = torch.optim.AdamW(new, lr, (.9, .99), weight_decay=1e-3), torch.optim.Adam(critic.parameters(), 2e-4, (.9, .99)); bce = F.binary_cross_entropy_with_logits

    @torch.no_grad()
    def start(low):
        with torch.autocast(dev, dtype=torch.bfloat16): x = erased(eraser, low.to(dev)); s = up(x)
        s = s.float().clamp(0, 1); return (s + F.interpolate(x, s.shape[2:], mode="bicubic").clamp(0, 1)) / 2

    def run(x, at=None):  # at: only this 32 x 32 part of the latent is turned into pixels, which saves most of the memory
        with torch.autocast(dev, dtype=torch.bfloat16): return one_step(net, x, at).float() / 2 + .5

    val = fixed(detail_item, 16, L["val"], None)

    @torch.no_grad()
    def score():
        e = [(run(start(x[None])).clamp(0, 1), y[None].to(dev)) for x, y in zip(*val)]; return f"{np.mean([psnr(p, q) for p, q in e]):.2f} dB | look {np.mean([look(p, q).item() for p, q in e]):.4f}"

    print("start", score(), flush=True); data = stream(detail_item, L, a.batch); t0 = time.time(); avg = torch.zeros(4, device=dev); warm = 150; r = random.Random(1)
    for i in range(1, a.steps + 1):
        pace(opt, i, a.steps, lr); low, big = next(data); x = start(low); v, u = r.randrange(0, 33, 4), r.randrange(0, 33, 4); out = run(x, (v, u)); e = 16
        y = big[:, :, v * 8:v * 8 + 256, u * 8:u * 8 + 256].to(dev)[..., e:-e, e:-e]; out = out[..., e:-e, e:-e]
        critic.requires_grad_(False); pix, seen, real = (out - y).abs().mean(), look(out, y), torch.zeros((), device=dev); loss = pix + a.look * seen
        if i > warm: q = critic(out); real = bce(q, torch.ones_like(q)); loss = loss + a.critic * real
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(new, 1.); opt.step(); critic.requires_grad_(True)
        p, q = critic(y), critic(out.detach()); c = bce(p, torch.ones_like(p)) + bce(q, torch.zeros_like(q)); copt.zero_grad(); c.backward(); copt.step()
        now = torch.stack([pix, seen, real, c]).detach(); avg = avg * .98 + now * .02 if i > 1 else now
        if i % 200 == 0 or i == a.steps:
            print(f"{i} {(time.time() - t0) / 60:.0f} min pixel {avg[0]:.4f} look {avg[1]:.4f} critic {avg[2]:.3f} {avg[3]:.3f} | {score()}", flush=True); torch.save(merged_state(net), a.out)


def stream(item, L, batch): return iter(torch.utils.data.DataLoader(Stream(item, L["train"], L.get("extra")), batch, num_workers=3 if item is detail_item else 6, prefetch_factor=4, persistent_workers=True))


def pace(opt, i, steps, lr):
    for g in opt.param_groups: g["lr"] = lr * min(i / 300, 1) * (.02 + .98 * (1 + math.cos(math.pi * i / steps)) / 2)


@torch.no_grad()
def follow(ema, net, i):
    for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, 1 - min(.999, i / (i + 50)))


if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("part", choices=["erase", "upscale", "detail"]); a.add_argument("lists"); a.add_argument("out")
    a.add_argument("--steps", type=int, default=14000); a.add_argument("--batch", type=int, default=8); a.add_argument("--lr", type=float); a.add_argument("--start"); a.add_argument("--eraser"); a.add_argument("--base")
    a.add_argument("--look", type=float, default=.1); a.add_argument("--critic", type=float, default=.01); a = a.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    {"erase": train_erase, "upscale": train_upscale, "detail": train_detail}[a.part](a, json.load(open(a.lists)), dev)
