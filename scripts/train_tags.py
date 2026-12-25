"""Train the 标签 model: SigLIP 2 plus parts that learn the tags of the naiwa-archive website.

usage: train_tags.py DATASET TAGS.json NAMES.json OUT.pt [--learn train+val|all] [--goal 0.96] [--rounds 14] [--cache FILE]
DATASET  images/{train,val,test}/ and meta.json ("split", and "group": pictures that are nearly the same)
TAGS     {"picture.jpg": ["艺术", "睡莲禅意与向日葵", ...]}, one picture per group; the first tag is the broad one
NAMES    {"阿迪达斯": {"kind": "品牌|角色|名作", "text": ["the adidas logo", ...]}}; names need no pictures, only a lowercase English description.
         Kind 标签 describes one of the tags in TAGS instead, which helps when it has few pictures
--learn  which splits to learn from; "test" pictures are scored only when they were not learned from
--goal   how often a tag must be right in cross-validation; a higher goal gives fewer, surer tags
--cache  keeps the prepared pictures in FILE, so the next run skips the slow part
Needs: pip install transformers
"""
import argparse, json, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from gallery_check import Checker, open_picture
from similar import views
from tag import BROAD, ENCODER, REVISION, STAR, Top, best_device, encode, hint_scores, name_scores, siglip, tiles
from train_similar import distort

COPIES, MIX, FOLDS = 3, .5, 5
NAME_LIMIT, MARGIN = {"品牌": .06, "角色": .07, "名作": .07}, .008      # a name must score this much, and this much more than any picture known not to show it
SAME_LOOK = .90                      # crops at least this alike show the same make-up


def prepare(paths, main, dev, vision):
    """Everything SigLIP says about each picture. main: which pictures also need their parts looked at, for names."""
    ck = Checker(); ck.model.overrides["device"] = dev; found = [ck.check(p) for p in paths]
    with ThreadPoolExecutor(6) as ex:
        ims = list(ex.map(lambda a: open_picture(a[0], a[1]["frame"]), zip(paths, found))); x = torch.stack(list(ex.map(lambda a: views(a[0], a[1]["boxes"]), zip(ims, found))))
        copies = torch.stack(list(ex.map(lambda a: distort(x[a[1]], x, a[0]), enumerate(list(range(len(x))) * COPIES)))); parts = torch.stack(list(ex.map(lambda i: tiles(ims[i]), main)))
    def go(y, n):
        mid, out = [], []
        for b in y.split(n):
            with torch.autocast(dev, torch.float16, enabled=dev != "cpu"): h, f = encode(vision, b.to(dev))
            mid.append(h.half().cpu()); out.append(f.float().cpu())
        return torch.cat(mid), torch.cat(out)
    a, b = go(torch.cat([x, x.flip(-1), copies]), 48); n = len(x)
    return dict(mid=torch.cat([a[:n], a[2 * n:]]).view(COPIES + 1, n, 2, 49, -1), flat=b[:2 * n].flatten(1).view(2, n, -1), parts=go(parts, 7)[1][:, :, :768])


def straight(X, Y):
    """The linear half, on unchanged SigLIP vectors. Returns weight, bias, mean, std."""
    mean, std = X.mean(0), (X.std(0) + 1e-6) * X.shape[1] ** .5; Z = (X - mean) / std; W = torch.zeros(X.shape[1], Y.shape[1], requires_grad=True); b = torch.full((Y.shape[1],), -2., requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=150, history_size=10, line_search_fn="strong_wolfe")
    def loss(): opt.zero_grad(); l = F.binary_cross_entropy_with_logits(Z @ W + b, Y, reduction="none").mean(0).sum() + 3e-5 * (W ** 2).sum(); l.backward(); return l
    opt.step(loss); return W.detach(), b.detach(), mean, std


def tune(vision, mid, Y, owner, use, dev, rounds, rate=1e-4, batch=48):
    """The tuned half: SigLIP's last layers learn the tags. Each round shows one version of one picture per group."""
    torch.manual_seed(0); rng = np.random.default_rng(0); m = Top(vision, Y.shape[1]); torch.nn.init.zeros_(m.out.weight); torch.nn.init.constant_(m.out.bias, -2.5); m = m.to(dev).train(); by = {}
    for i in np.where(use)[0]: by.setdefault(owner[i], []).append(i)
    by = list(by.values()); steps = rounds * (len(by) // batch); body = [p for n, p in m.named_parameters() if not n.startswith("out")]
    opt = torch.optim.AdamW([dict(params=body, lr=rate), dict(params=m.out.parameters(), lr=10 * rate)], weight_decay=.05); warm = torch.optim.lr_scheduler.OneCycleLR(opt, [rate, 10 * rate], total_steps=steps, pct_start=.15)
    for _ in range(steps):
        i = [rng.choice(by[k]) for k in rng.choice(len(by), batch, replace=False)]; h = torch.stack([mid[rng.integers(len(mid)), k] for k in i]).to(dev).float()
        with torch.autocast(dev, torch.float16, enabled=dev != "cpu"): z = m(h, .3)
        l = F.binary_cross_entropy_with_logits(z.float(), Y[i].to(dev) * .96 + .01, reduction="none").sum(1).mean(); opt.zero_grad(); (64 * l).backward()      # scaled up: half precision rounds tiny gradients to zero
        for p in m.parameters():
            if p.grad is not None: p.grad.div_(64)
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); warm.step()
    return m.eval()


def learn(vision, d, Y, owner, use, dev, rounds):
    u = torch.tensor(use); return tune(vision, d["mid"], Y, owner, use, dev, rounds), straight(torch.cat([d["flat"][0][u], d["flat"][1][u]]), torch.cat([Y[u], Y[u]]))


@torch.no_grad()
def chances(model, d, i, hints):
    """i: rows of the pictures; hints: what the descriptions add for them."""
    top, (W, b, mean, std) = model; i = torch.tensor(i); dev = next(top.parameters()).device
    return ((1 - MIX) * torch.cat([top(d["mid"][0, k].to(dev).float()).cpu() for k in i.split(64)]) + MIX * ((d["flat"][0][i] - mean) / std @ W + b) + hints).sigmoid()


def limits(P, T, goal):
    """The lowest limit at which each tag is right often enough. The broad tag counts only where it is the likeliest one."""
    out = []; first = P[:, :len(BROAD)].argmax(1)
    for j in range(P.shape[1]):
        k = first == j if j < len(BROAD) else torch.ones(len(P), dtype=torch.bool); p, i = P[k, j].sort(descending=True); y = T[k, j][i].cumsum(0); n = torch.arange(1, len(y) + 1); ok = ((y / (n + .3) >= goal) & (y >= 3)).nonzero()
        out.append(max(.35, float(p[ok[-1]]) - 1e-4) if len(ok) else .9)
    return torch.tensor(out)


def name_limits(q, T, kinds):
    """Stricter for names that also fit pictures without them; halfway when known pictures of the name stand clear of the rest."""
    out = []
    for j in range(q.shape[1]):
        yes = T[:, j] > 0; high = float(q[~yes, j].max()); limit = max(NAME_LIMIT[kinds[j]], high + MARGIN)
        if yes.any() and float(q[yes, j].min()) > high: limit = max(.04, (float(q[yes, j].min()) + high) / 2)
        out.append(limit)
    return torch.tensor(out)


def given(P, lim): g = P >= lim; b = len(BROAD); return torch.cat([g[:, :b] & F.one_hot(P[:, :b].argmax(1), b).bool(), g[:, b:]], 1)


def score(title, g, T, words, each=False):
    T = T > 0; b = len(BROAD); show = lambda n, a, t: print(f"  {n:<14}{int((a & t).sum())} of {int(a.sum())} given tags right = {float((a & t).sum() / a.sum().clamp(1)):.1%}   found {int((a & t).sum())} of {int(t.sum())} = {float((a & t).sum() / t.sum().clamp(1)):.1%}")
    print(f"{title}: {len(T)} pictures, {float(g.sum() / len(T)):.2f} tags each, {float(g.any(1).float().mean()):.0%} got at least one"); show("all tags", g, T); show("broad tag", g[:, :b], T[:, :b]); show("other tags", g[:, b:], T[:, b:])
    if each: [show(w, g[:, j:j + 1], T[:, j:j + 1]) for j, w in enumerate(words)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("dataset", "tags", "names", "out"): p.add_argument(a, type=Path)
    p.add_argument("--learn", choices=["train+val", "all"], default="train+val"); p.add_argument("--goal", type=float, default=.96); p.add_argument("--rounds", type=int, default=14); p.add_argument("--cache", type=Path); a = p.parse_args()
    dev = best_device(); clock = time.time(); meta, tags, info = (json.load(open(f)) for f in (a.dataset / "meta.json", a.tags, a.names)); key = {meta[n]["group"]: n for n in tags}
    files = [n for n, m in meta.items() if m["group"] in key and m["kind"].startswith("naiwa")]; owner = np.array([key[meta[n]["group"]] for n in files]); main = [files.index(n) for n in tags]
    split = np.array([meta[o]["split"] for o in owner]); mine = split != "test" if a.learn == "train+val" else np.ones(len(files), bool); names = [n for n in info if info[n]["kind"] != "标签"]
    count = Counter(t for n in set(owner[mine]) for t in tags[n]); words = BROAD + sorted((t for t in count if t not in BROAD and t not in names and count[t] >= 4), key=lambda t: -count[t]); print("learning", {w: count[w] for w in words}, flush=True)
    Y = torch.tensor([[float(w in tags[o]) for w in words] for o in owner]); whole = siglip().to(dev); vision = whole.vision_model
    if a.cache and a.cache.exists(): d = torch.load(a.cache)
    else:
        d = prepare([a.dataset / "images" / meta[n]["split"] / n for n in files], main, dev, vision)
        if a.cache: torch.save(d, a.cache)
    print(f"{len(files)} pictures ready, {time.time() - clock:.0f} s", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION)
    def say(n):
        with torch.no_grad(): return F.normalize(whole.get_text_features(**{k: v.to(dev) for k, v in tok([t.lower() for t in info[n]["text"]], padding="max_length", max_length=64, truncation=True, return_tensors="pt").items()}).pooler_output, dim=1).cpu()
    text = torch.stack([F.normalize(say(n).mean(0), dim=0) for n in names]); told = {j: say(w) for j, w in enumerate(words) if info.get(w, {}).get("kind") == "标签"}
    hint = dict(words=words, hint_text=torch.cat(list(told.values())), hint_owner=torch.tensor([j for j, t in told.items() for _ in t])); r = d["parts"][torch.tensor(mine[main])] @ hint["hint_text"].T; r = r - r.mean(2, keepdim=True); hint.update(hint_mean=r.mean((0, 1)), hint_std=r.std((0, 1)))
    extra = torch.zeros(len(files), len(words)); extra[torch.tensor(main)] = hint_scores(d["parts"], hint)
    q = name_scores(d["parts"], text); Q = torch.tensor([[float(n in tags[o]) for n in names] for o in tags]); known = mine[main]; kinds = [info[n]["kind"] for n in names]; nl = name_limits(q[known], Q[known], kinds)
    # each tag's limit comes from pictures the model had not learned from
    groups = np.random.default_rng(0).permutation(sorted(set(owner[mine]))); fold = {n: i % FOLDS for i, n in enumerate(groups)}; f = np.array([fold.get(o, -1) for o in owner]); row = np.array(main); P = torch.zeros(len(files), len(words))
    for k in range(FOLDS): P[row[f[row] == k]] = chances(learn(vision, d, Y, owner, mine & (f != k), dev, a.rounds), d, row[f[row] == k], extra[row[f[row] == k]]); print(f"part {k + 1} of {FOLDS}, {time.time() - clock:.0f} s", flush=True)
    seen = row[known]; lim = limits(P[seen], Y[seen], a.goal); half = f[seen] % 2 == 0; cross = torch.zeros(len(seen), len(words), dtype=torch.bool)
    for goal in sorted({.9, .92, .94, .96} - {a.goal}) + [a.goal]:
        for h in (half, ~half): cross[h] = given(P[seen][h], limits(P[seen][~h], Y[seen][~h], goal))
        t = Y[seen] > 0; print(f"--goal {goal}: {float((cross & t).sum() / cross.sum()):.1%} of the given tags right, {float((cross & t).sum() / t.sum()):.1%} of all tags found")
    score("cross-validation (limits chosen on the other half)", cross, Y[seen], words, each=a.learn == "all")
    qk, Tk, fk, gn = q[known], Q[known], f[seen], torch.zeros(len(seen), len(names), dtype=torch.bool)      # names: limits from the other parts, too
    for k in range(FOLDS): gn[fk == k] = qk[fk == k] >= name_limits(qk[fk != k], Tk[fk != k], kinds)
    print("  names  " + "   ".join(f"{w}: {int((gn & (Tk > 0))[:, c].sum())} of {int(gn[:, c].sum())} given right, found {int((gn & (Tk > 0))[:, c].sum())} of {int(Tk[:, c].sum())}" for w in dict.fromkeys(kinds) for c in [torch.tensor([x == w for x in kinds])]))
    model = learn(vision, d, Y, owner, mine, dev, a.rounds); top, (W, b, mean, std) = model
    torch.save(dict(**hint, names=names, kind=kinds, top={k: v.half().cpu().contiguous().clone() for k, v in top.state_dict().items()}, weight=W.half(), bias=b, mean=mean, std=std, mix=MIX, limits=lim, text=text, name_limits=nl, same_look=SAME_LOOK), a.out); print(f"saved {a.out}, {time.time() - clock:.0f} s", flush=True)
    if a.learn != "all":
        t = row[~known]; g, gn = given(chances(model, d, t, extra[t]), lim), q[~known] >= nl; score("test, never learned from", g, Y[t], words, each=True); T = Q[~known] > 0; print(f"  names         {int((gn & T).sum())} of {int(gn.sum())} given names right, found {int((gn & T).sum())} of {int(T.sum())}")
        for i, j in gn.nonzero().tolist(): print("   ", list(tags)[int(np.where(~known)[0][i])], names[j], "right" if T[i, j] else "WRONG")
