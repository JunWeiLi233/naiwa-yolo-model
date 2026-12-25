"""Train the 相似图片 model: DINOv2 plus parts that learn which 奶蛙 pictures share a theme.

usage: train_similar.py DATASET TAGS.json OUT.pt [--uploads UPLOADS] [--learn train|train+val|all] [--size small|base] [--rounds N] [--cache FILE]
DATASET  images/{train,val,test}/ and meta.json ("split", and "group": pictures that are nearly the same)
TAGS     {"picture.jpg": ["laugh", "suit", ...]}, one picture per group; rare shared tags count more than common ones
UPLOADS  made by gallery_set.py ... train; its distorted copies teach the model to ignore screenshots, crops and compression
--learn  which splits to learn from. Scores are printed only for splits it did not learn from, so choose settings with "train" and
         use "all" for the model you publish
--size   of DINOv2; base is slower, and its file is about four times as large
--rounds how many times the tuned half sees each picture
--cache  keeps the prepared pictures in FILE, so the next run skips the slow detection
Needs: pip install transformers
"""
import argparse, json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from gallery_check import Checker, open_picture
from similar import SHARED, Net, views

SAME = .90      # crops at least this alike are the same picture; chosen by looking at pairs outside the test split
COPIES, DIM = 4, 256


def backbone(size):
    from transformers import AutoModel
    old = AutoModel.from_pretrained(f"facebook/dinov2-{size}").state_dict(); net = Net(old["embeddings.cls_token"].shape[-1], DIM); new = {}
    for k, v in old.items():
        if "mask_token" in k: continue
        for a, b in (("embeddings.cls_token", "cls"), ("embeddings.position_embeddings", "pos"), ("embeddings.patch_embeddings.projection", "patch"), ("encoder.layer.", "blocks."), ("attention.", ""), ("_proj", ""),
                     ("layer_scale1.lambda1", "scale1"), ("layer_scale2.lambda1", "scale2"), ("mlp.", ""), ("layernorm", "norm")): k = k.replace(a, b)
        new[k] = v
    grid = new["pos"][:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2)      # made for 518-pixel pictures
    new["pos"] = torch.cat([new["pos"][:, :1], F.interpolate(grid, size=(16, 16), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).flatten(1, 2)], 1)
    for k in [k for k in new if k.startswith("blocks.") and int(k.split(".")[1]) >= SHARED]: _, i, rest = k.split(".", 2); new[f"tuned.{int(i) - SHARED}.{rest}"] = new[k]
    for k in ("weight", "bias"): new[f"tuned_norm.{k}"] = new[f"norm.{k}"]
    left = net.load_state_dict(new, strict=False); assert not left.unexpected_keys and set(left.missing_keys) == {"mean", "head.weight", "tuned_head.weight", "tuned_head.bias"}, left
    return net.eval()


def load(paths, dev):
    ck = Checker(); ck.model.overrides["device"] = dev; found = [ck.check(p) for p in paths]
    with ThreadPoolExecutor(6) as ex: return torch.stack(list(ex.map(lambda a: views(open_picture(a[0], a[1]["frame"]), a[1]["boxes"]), zip(paths, found))))


@torch.no_grad()
def encode(net, x, dev):
    """(plain summary, merged input for the tuned layers) of each picture."""
    out = [(net.plain(e).cpu(), net.merge(e).half().view(len(b), 2, 65, -1).cpu()) for b in x.split(48) for e in [net.early(b.to(dev).float().flatten(0, 1))]]
    return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])


def distort(x, others, seed):
    """Another version of one picture (2 views): flip, light, blur, shift, and a border around the whole picture."""
    g = torch.Generator().manual_seed(seed)
    u = lambda a, b: float(torch.rand(1, generator=g) * (b - a) + a); y = x.float(); z = x.shape[-1]
    if u(0, 1) < .5: y = y.flip(-1)
    if u(0, 1) < .5: y = (y * torch.tensor([u(.8, 1.2) for _ in range(3)]).view(3, 1, 1) * u(.6, 1.3)).clamp(0, 255)
    if u(0, 1) < .3: k = int(u(40, 110)); y = F.interpolate(F.interpolate(y, size=(k, k), mode="area"), size=(z, z), mode="bilinear")
    h, w = int(z * u(.86, 1)), int(z * u(.86, 1)); t, l = int(u(0, z - h)), int(u(0, z - w)); y = F.interpolate(y[:, :, t:t + h, l:l + w], size=(z, z), mode="bilinear")
    if u(0, 1) < .4:
        r, s = u(0, 1), int(z * u(.55, .85)); back = torch.full((3, z, z), 255. if r > .8 else u(0, 255))
        if r < .6: back = F.avg_pool2d(others[int(u(0, len(others)))][:1].float(), 15, 1, 7)[0] * .25 + 170 * u(.85, 1.1)
        t, l = int(u(0, z - s)), int(u(0, z - s)); back[:, t:t + s, l:l + s] = F.interpolate(y[:1], size=(s, s), mode="bilinear")[0]; y = torch.stack([back, y[1]])
    return y.clamp(0, 255).byte()


def relevance(tags):
    """How much of their themes two pictures share, 0 to 1. First: of both together (training). Second: averaged with the share of the row's own theme (scoring)."""
    tags = [set(t) - {"frame"} for t in tags]; n = Counter(t for x in tags for t in x); words = sorted(n)
    w = np.log(len(tags) / np.array([n[t] for t in words])); M = np.array([[t in x for t in words] for x in tags], float); both = (M * w) @ M.T; own = (M * w).sum(1)
    union = both / np.maximum(own[:, None] + own[None] - both, 1e-9); score = (union + both / np.maximum(own[:, None], 1e-9)) / 2; np.fill_diagonal(union, 0); np.fill_diagonal(score, 0)
    return torch.tensor(union, dtype=torch.float32), score


def alike(s, want, t):
    """Pushes the similarities s to follow `want`, the shared themes; a picture is never compared with itself."""
    log = F.log_softmax((s / t).masked_fill(torch.eye(len(s), dtype=torch.bool, device=s.device), -1e4), 1); ok = want.sum(1) > 0
    return -(want / want.sum(1, keepdim=True).clamp(1e-9) * log)[ok].sum(1).mean()


def fit(x, group, theme, dev, steps=500, batch=256):
    """The layer on plain DINOv2. x: summaries of all versions, group: index into theme. Starts from whitening and stays near it."""
    torch.manual_seed(0); mean = x.mean(0); _, s, v = torch.linalg.svd(x - mean, full_matrices=False); W0 = v[:DIM] / (s[:DIM, None] / len(x) ** .5) ** .5
    W0 = W0 / ((x - mean) @ W0.T).norm(dim=1).mean(); x, center, W0, theme = x.to(dev), mean.to(dev), W0.to(dev), theme.to(dev); W = W0.clone().requires_grad_(); by = [np.where(group == g)[0] for g in range(len(theme))]; rng = np.random.default_rng(0)
    opt = torch.optim.AdamW([W], lr=.01 * float(W0.abs().mean()), weight_decay=0); slow = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for _ in range(steps):
        g = rng.permutation(len(by))[:batch]; pick = lambda: [rng.choice(by[k]) for k in g]
        a, b = (F.normalize(F.dropout(x[pick()] - center, .2) @ W.T, dim=1) for _ in range(2)); s = a @ b.T
        loss = F.cross_entropy(s / .07, torch.arange(len(g), device=dev)) + alike(s, theme[g][:, g] ** 1.5, .15) + ((W - W0) ** 2).sum() / (W0 ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step(); slow.step()
    return mean, W.detach().cpu()


def tune(net, x, group, theme, tags, dev, rounds, batch=80, rate=4e-4):
    """The tuned layers. Besides sharing themes they must name the tags, which are thrown away afterwards."""
    torch.manual_seed(0); rng = np.random.default_rng(0); by = [np.where(group == g)[0] for g in range(len(theme))]; batch = min(batch, len(by)); steps = rounds * max(len(by) // batch, 1)
    name = torch.nn.Linear(x.shape[-1] * 4, tags.shape[1]).to(dev); torch.nn.init.zeros_(name.weight); torch.nn.init.constant_(name.bias, -4.); parts = [*net.tuned.parameters(), *net.tuned_norm.parameters()], [*net.tuned_head.parameters(), *name.parameters()]
    opt = torch.optim.AdamW([dict(params=parts[0], lr=rate), dict(params=parts[1], lr=5 * rate)], weight_decay=.05); warm = torch.optim.lr_scheduler.OneCycleLR(opt, [rate, 5 * rate], total_steps=steps, pct_start=.1); net.train()
    for _ in range(steps):
        g = rng.choice(len(by), batch, replace=False); i = [rng.choice(by[k]) for _ in range(2) for k in g]; b = x[i].to(dev).float().flatten(0, 1); g = torch.tensor(g)
        with torch.autocast(dev, torch.float16, enabled=dev != "cpu"): f = net.themes(b, .2); e, y = net.tuned_head(f), name(8 * f)
        p, q = F.normalize(e.float(), dim=1).split(batch); want = theme[g][:, g].to(dev) ** 1.5
        loss = .2 * F.cross_entropy(p @ q.T / .07, torch.arange(batch, device=dev)) + sum(alike(s, want, .1) for s in (p @ q.T, p @ p.T, q @ q.T)) / 3
        loss = loss + F.binary_cross_entropy_with_logits(y.float(), tags[g].repeat(2, 1).to(dev), reduction="none").sum(1).mean() / 10
        opt.zero_grad(); (256 * loss).backward()        # scaled up because half precision rounds tiny gradients to zero
        for w in parts[0] + parts[1]: w.grad.div_(256)
        torch.nn.utils.clip_grad_norm_(parts[0] + parts[1], 1.); opt.step(); warm.step()
    net.eval()


def evaluate(theme, crop, score, split, held):
    """Of the first 5 neighbours as the website shows them (no copies), how many share a good part of the theme tags; and how often all 5 do."""
    hits = []
    for q in np.where(split == held)[0]:
        got = []
        for j in np.argsort(-(theme @ theme[q])):
            if j == q or crop[j] @ crop[q] >= SAME or any(crop[j] @ crop[k] >= SAME for k in got): continue
            got.append(j)
            if len(got) == 5: break
        hits.append((score[q][got] >= .25).sum())
    return np.mean(hits), np.mean(np.array(hits) == 5)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path); p.add_argument("tags", type=Path); p.add_argument("out", type=Path); p.add_argument("--uploads", type=Path)
    p.add_argument("--learn", choices=["train", "train+val", "all"], default="train"); p.add_argument("--size", choices=["small", "base"], default="small"); p.add_argument("--rounds", type=int, default=28); p.add_argument("--cache", type=Path); a = p.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"; learn = {"train": ["train"], "train+val": ["train", "val"], "all": ["train", "val", "test"]}[a.learn]
    meta, tags = json.load(open(a.dataset / "meta.json")), json.load(open(a.tags)); key = list(tags); place = {meta[n]["group"]: i for i, n in enumerate(key)}; split = np.array([meta[n]["split"] for n in key])
    files = {n: (a.dataset / "images" / m["split"] / n, place[m["group"]]) for n, m in meta.items() if m["group"] in place and m["kind"].startswith("naiwa")}; real = list(files)
    if a.uploads:
        for n, m in json.load(open(a.uploads / "meta.json")).items():
            if m["has"] == "naiwa" and m["src"] in files: files[n] = (a.uploads / "images/train" / n, files[m["src"]][1])
    if a.cache and a.cache.exists(): saved = torch.load(a.cache); x = saved["x"][[saved["names"].index(n) for n in files]]
    else:
        x = load([f[0] for f in files.values()], dev)
        if a.cache: torch.save(dict(names=list(files), x=x), a.cache)
    print(f"{len(real)} pictures and {len(files) - len(real)} distorted copies ready", flush=True)
    owner = [f[1] for f in files.values()]; mine = [i for i in range(len(files)) if split[owner[i]] in learn]; base = [i for i in mine if i < len(real)]
    some = x[base]
    with ThreadPoolExecutor(4) as ex: copies = torch.stack(list(ex.map(lambda a: distort(x[a[1]], some, a[0]), enumerate(base * COPIES))))
    net = backbone(a.size).to(dev); plain, inner = encode(net, torch.cat([x, copies]), dev); print("features ready", flush=True)
    union, score = relevance(list(tags.values())); used = sorted({owner[i] for i in mine}); small = {k: i for i, k in enumerate(used)}
    rows = mine + list(range(len(x), len(x) + len(copies))); group = np.array([small[owner[i]] for i in mine + base * COPIES]); theme = union[used][:, used]
    count = Counter(t for k in used for t in set(tags[key[k]]) - {"frame"}); words = sorted(t for t in count if count[t] >= 3); names = torch.tensor([[float(t in tags[key[k]]) for t in words] for k in used])
    mean, W = fit(plain[rows], group, theme, dev); net.mean.copy_(mean); net.head.weight.data.copy_(W); net.tuned_head.weight.data.copy_(W); net.tuned_head.bias.data.zero_(); print("first half trained", flush=True)
    tune(net, inner[rows], group, theme, names, dev, a.rounds); net = net.cpu()
    torch.save(dict(net={k: v.half().contiguous().clone() for k, v in net.state_dict().items()}, same=SAME), a.out); print(f"saved {a.out}", flush=True)
    at = [list(files).index(n) for n in key]; f = plain[at]; net = net.to(dev)
    with torch.no_grad(): second = torch.cat([F.normalize(net.tuned_head(net.themes(b.to(dev).float().flatten(0, 1))), dim=1).cpu() for b in inner[at].split(96)])
    first = F.normalize((f - mean) @ W.T, dim=1); d = f.shape[1] // 4; crop = f[:, 2 * d:3 * d].numpy()
    for held in ("val", "test"):
        if held not in learn:
            for name, e in (("DINOv2 alone", f[:, :d]), ("first half", first), ("whole model", torch.cat([first, second], 1) / 2 ** .5)): print("{:<5}{:<14}right among the first 5: {:.2f}   all 5 right: {:.0%}".format(held, name, *evaluate(e.numpy(), crop, score, split, held)))
