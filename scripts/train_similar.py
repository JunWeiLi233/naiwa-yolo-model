"""Train the 相似图片 model: DINOv2-small, kept as it is, plus one layer that learns which 奶蛙 pictures share a theme.

usage: train_similar.py DATASET TAGS.json OUT.pt [--uploads UPLOADS]
DATASET  images/{train,val,test}/ and meta.json ("split", and "group": pictures that are nearly the same)
TAGS     {"picture.jpg": ["laugh", "suit", ...]}, one picture per group; rare shared tags count more than common ones
UPLOADS  made by gallery_set.py ... train; its distorted copies teach the layer to ignore screenshots, crops and compression
Trains on the train split only and prints scores for val and test. Needs: pip install transformers
"""
import argparse, json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from gallery_check import Checker, open_picture
from similar import Net, views

SAME = .90      # crops at least this alike are the same picture; chosen by looking at pairs outside the test split
COPIES, DIM, STEPS, BATCH = 8, 256, 500, 256


def backbone():
    from transformers import AutoModel
    old = AutoModel.from_pretrained("facebook/dinov2-small").state_dict(); net = Net(out=DIM); new = {}
    for k, v in old.items():
        if "mask_token" in k: continue
        for a, b in (("embeddings.cls_token", "cls"), ("embeddings.position_embeddings", "pos"), ("embeddings.patch_embeddings.projection", "patch"), ("encoder.layer.", "blocks."), ("attention.", ""), ("_proj", ""),
                     ("layer_scale1.lambda1", "scale1"), ("layer_scale2.lambda1", "scale2"), ("mlp.", ""), ("layernorm", "norm")): k = k.replace(a, b)
        new[k] = v
    grid = new["pos"][:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2)      # made for 518-pixel pictures
    new["pos"] = torch.cat([new["pos"][:, :1], F.interpolate(grid, size=(16, 16), mode="bicubic", align_corners=False).permute(0, 2, 3, 1).flatten(1, 2)], 1)
    left = net.load_state_dict(new, strict=False); assert not left.unexpected_keys and set(left.missing_keys) == {"mean", "head.weight"}, left
    return net.eval()


def load(paths, dev):
    ck = Checker(); ck.model.overrides["device"] = dev; found = [ck.check(p) for p in paths]
    with ThreadPoolExecutor(6) as ex: return torch.stack(list(ex.map(lambda a: views(open_picture(a[0], a[1]["frame"]), a[1]["boxes"]), zip(paths, found))))


@torch.no_grad()
def encode(net, x, dev): return torch.cat([net.features(b.to(dev).float().flatten(0, 1)).view(len(b), -1).cpu() for b in x.split(48)])


def distort(x, others, g):
    """Another version of one picture (2 views): flip, light, blur, shift, and a border around the whole picture."""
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


def fit(x, group, theme):
    """x: features of all versions, group: index into theme. Starts from whitening and may only drift slowly away from it."""
    torch.manual_seed(0); mean = x.mean(0); _, s, v = torch.linalg.svd(x - mean, full_matrices=False); W0 = v[:DIM] / (s[:DIM, None] / len(x) ** .5) ** .5
    W0 = W0 / ((x - mean) @ W0.T).norm(dim=1).mean(); W = W0.clone().requires_grad_(); by = [torch.where(group == g)[0] for g in range(len(theme))]
    opt = torch.optim.AdamW([W], lr=.01 * float(W0.abs().mean()), weight_decay=0); slow = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS); me = torch.arange(min(BATCH, len(by)))
    for _ in range(STEPS):
        g = torch.randperm(len(by))[:BATCH]; pick = lambda: torch.stack([by[k][torch.randint(len(by[k]), (1,))[0]] for k in g])
        a, b = (F.normalize(F.dropout(x[pick()] - mean, .2) @ W.T, dim=1) for _ in range(2)); s = a @ b.T; want = theme[g][:, g] ** 1.5; ok = want.sum(1) > 0
        same = F.cross_entropy(s / .07, me)                                                       # versions of one picture belong together
        log = F.log_softmax((s / .15).masked_fill(torch.eye(len(g), dtype=torch.bool), -1e4), 1)      # then pictures with the same theme
        loss = same - (want / want.sum(1, keepdim=True).clamp(1e-9) * log)[ok].sum(1).mean() + ((W - W0) ** 2).sum() / (W0 ** 2).sum()
        opt.zero_grad(); loss.backward(); opt.step(); slow.step()
    return mean, W.detach()


def evaluate(e, score, split, held):
    """Results come only from val and test pictures, which training never saw."""
    q = np.where(split == held)[0]; pool = np.where(split != "train")[0]; s = e[q] @ e[pool].T; s[q[:, None] == pool[None]] = -9; rel = score[q][:, pool]
    top = np.take_along_axis(rel, np.argsort(-s, 1)[:, :10], 1); d = 1 / np.log2(np.arange(2, 12)); best = (-np.sort(-rel, 1)[:, :10] * d).sum(1)
    return ((top * d).sum(1) / np.maximum(best, 1e-9)).mean(), (top[:, :8] >= .25).mean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("dataset", type=Path); p.add_argument("tags", type=Path); p.add_argument("out", type=Path); p.add_argument("--uploads", type=Path); a = p.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    meta, tags = json.load(open(a.dataset / "meta.json")), json.load(open(a.tags)); key = list(tags); place = {meta[n]["group"]: i for i, n in enumerate(key)}
    files, group = [], []
    for n, m in meta.items():
        if m["group"] in place and m["kind"].startswith("naiwa") and (m["split"] == "train" or n in tags): files.append((n, a.dataset / "images" / m["split"] / n, m["split"])); group.append(place[m["group"]])
    n_real = len(files)
    if a.uploads:
        for n, m in json.load(open(a.uploads / "meta.json")).items():
            if m["has"] == "naiwa" and m["src"] in meta and meta[m["src"]]["split"] == "train" and meta[m["src"]]["group"] in place: files.append((n, a.uploads / "images/train" / n, "train")); group.append(place[meta[m["src"]]["group"]])
    net = backbone().to(dev); x = load([f[1] for f in files], dev); base = encode(net, x, dev); print(f"{n_real} pictures and {len(files) - n_real} distorted copies ready", flush=True)
    split = np.array([meta[n]["split"] for n in key]); union, score = relevance(list(tags.values())); g = torch.Generator().manual_seed(0)
    tr = [i for i, f in enumerate(files) if f[2] == "train"]; real = [i for i in tr if i < n_real]; feats, owner = [base[tr]], [group[i] for i in tr]
    for _ in range(COPIES): feats.append(encode(net, torch.stack([distort(x[i], x[real], g) for i in real]), dev)); owner += [group[i] for i in real]
    used = sorted(set(owner)); small = {k: i for i, k in enumerate(used)}
    mean, W = fit(torch.cat(feats), torch.tensor([small[o] for o in owner]), union[used][:, used])
    net = net.cpu(); net.mean.copy_(mean); net.head.weight.data.copy_(W)
    torch.save(dict(net={k: v.half().contiguous().clone() for k, v in net.state_dict().items()}, same=SAME), a.out)
    row = {f[0]: i for i, f in enumerate(files)}; r = base[[row[n] for n in key]]
    for held in ("val", "test"):
        for name, e in (("DINOv2 alone", F.normalize(r[:, :384], dim=1)), ("this model", F.normalize((r - mean) @ W.T, dim=1))): print("{:<5}{:<14}nDCG@10 {:.3f}   clearly related among the first 8: {:.3f}".format(held, name, *evaluate(e.numpy(), score, split, held)))
