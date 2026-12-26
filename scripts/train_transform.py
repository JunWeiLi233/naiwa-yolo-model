"""Train Stable Diffusion 2.1 to draw 奶蛙 at the place of a picture's subject.

usage: train_transform.py DATA.pt SD_FOLDER OUT.pt [--steps 6000] [--batch 2] [--start earlier.pt] [--more PAIRS.pt]
DATA.pt comes from transform_data.py. --more adds a second file of the same form (its pictures are drawn --share of the time).
"""
import argparse, json, math, random, time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from restore_sd import Res, Transformer
from transform_nets import add_parts, load_unet, new_state

ABAR = torch.cumprod(1 - torch.linspace(0.00085 ** .5, 0.012 ** .5, 1000) ** 2, 0)


def noisy(z, e, t): a = ABAR[t].view(-1, 1, 1, 1).to(z); return a ** .5 * z + (1 - a) ** .5 * e


def main():
    p = argparse.ArgumentParser(); p.add_argument("data"); p.add_argument("sd"); p.add_argument("out"); p.add_argument("--steps", type=int, default=6000); p.add_argument("--batch", type=int, default=2); p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--start"); p.add_argument("--more"); p.add_argument("--share", type=float, default=.5); p.add_argument("--rank", type=int, default=32); p.add_argument("--save", type=int, default=500); a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"; torch.manual_seed(0); r = random.Random(0)
    sets = [torch.load(f, weights_only=True) for f in [a.data, a.more] if f]; last = int(sets[0]["which"].max()); held = {i for i in range(1, last + 1) if i % 20 == 0}
    pools = [[i for i, w in enumerate(s["which"].tolist()) if n or w not in held] for n, s in enumerate(sets)]; val = [i for i, w in enumerate(sets[0]["which"].tolist()) if w in held][:48]
    net = add_parts(load_unet(a.sd), a.rank, a.rank // 2)
    if a.start: print(net.load_state_dict(torch.load(a.start, map_location="cpu", weights_only=True), strict=False).unexpected_keys)
    new = [q for k, q in net.named_parameters() if any(s in k for s in (".a.", ".b.", ".more."))]
    for q in net.parameters(): q.requires_grad_(False)
    for q in new: q.data = q.data.float(); q.requires_grad_(True)
    net.to(dev); print(f"{sum(q.numel() for q in new) / 1e6:.1f}M new weights, {[len(q) for q in pools]} crops", flush=True)
    for m in net.modules():  # saves memory: middle results are computed again when needed
        if isinstance(m, (Res, Transformer)): m.forward = (lambda f: lambda *x: checkpoint(f, *x, use_reentrant=False) if torch.is_grad_enabled() else f(*x))(m.forward)
    opt = torch.optim.AdamW(new, a.lr, (.9, .99), weight_decay=1e-2); ema = [q.detach().clone() for q in new]

    def loss_of(items, t, e, drop):
        z, c, m, w = (torch.stack([s[k][i] if k != "words" else s[k][int(s["which"][i])] for s, i in items]).float().to(dev) for k in ("z", "c", "m", "words"))
        empty = sets[0]["words"][0].float().to(dev); w = torch.where(torch.tensor(drop, device=dev).view(-1, 1, 1), empty, w)
        with torch.autocast(dev, dtype=torch.bfloat16): o = net(torch.cat([noisy(z, e, t), c, m * 2 - 1], 1), t.to(dev), w)
        snr = (ABAR[t] / (1 - ABAR[t])).to(dev); d = (o.float() - e) ** 2 * (.3 + .7 * m) * (snr.clamp(max=5) / snr).view(-1, 1, 1, 1)
        return d.mean()

    @torch.no_grad()
    def score():
        g = torch.Generator().manual_seed(5); tot = 0
        for n, i in enumerate(val): tot += loss_of([(sets[0], i)], torch.tensor([(n * 21 + 10) % 1000]), torch.randn(1, 4, 64, 64, generator=g).to(dev), [False]).item()
        return tot / len(val)

    print(f"start {score():.4f}", flush=True); t0 = time.time(); avg = None
    for i in range(1, a.steps + 1):
        for g in opt.param_groups: g["lr"] = a.lr * min(i / 200, 1) * (.05 + .95 * (1 + math.cos(math.pi * i / a.steps)) / 2)
        src = [1 if len(sets) > 1 and r.random() < a.share else 0 for _ in range(a.batch)]; items = [(sets[n], r.choice(pools[n])) for n in src]
        loss = loss_of(items, torch.randint(0, 1000, (a.batch,)), torch.randn(a.batch, 4, 64, 64, device=dev), [r.random() < .1 for _ in src])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(new, 1.); opt.step(); avg = loss.detach() if avg is None else avg * .99 + loss.detach() * .01
        with torch.no_grad(): torch._foreach_lerp_(ema, new, 1 - min(.998, i / (i + 20)))
        if i % 20 == 0 and i <= 100: print(f"{i} {(time.time() - t0) / i:.2f} s/step {avg.item():.4f}", flush=True)
        if i % a.save == 0 or i == a.steps:
            keep = [q.detach().clone() for q in new]
            with torch.no_grad():
                for q, v in zip(new, ema): q.copy_(v)
                print(f"{i} {(time.time() - t0) / 60:.0f} min train {avg.item():.4f} held-out {score():.4f}", flush=True); torch.save({k: v.half().cpu() for k, v in new_state(net).items()}, a.out)
                for q, v in zip(new, keep): q.copy_(v)


if __name__ == "__main__": main()
