"""Train the 分类合集 model: SigLIP 2 plus parts that learn which titled collection a 奶蛙 picture belongs to.

usage: train_collections.py DATASET LABELS.json TITLES.json OUT.pt [--learn train+val|all] [--answers FILE.csv] [--rounds 14] [--cache FILE]
DATASET   images/{train,val,test}/ and meta.json ("split", and "group": pictures that are nearly the same)
LABELS    {"picture.jpg": [["二创艺术"], ["二创艺术", "表情特写"]]}: one list per judge, the best title first, then others that fit; one picture per group
TITLES    {"二创艺术": ["a parody of a famous painting", ...]}: every title, with lowercase English descriptions
--learn   which splits to learn from; "test" pictures are scored only when they were not learned from
--answers writes the answer key next to the model's answer for every test picture
--cache   keeps the prepared pictures in FILE, so the next run skips the slow part
Needs: pip install transformers

A given title is right when at least one judge gave it. F1 per collection compares the pictures put in it with the pictures that belong there.
"""
import argparse, csv, json, time
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from tag import ENCODER, REVISION, best_device, hint_scores, siglip
from train_tags import FOLDS, MIX, learn, prepare

HINT = 2.           # weight of the English descriptions; chosen on pictures outside the test split
SURE = .9           # a title is sure when at least this share of such answers was right


@torch.no_grad()
def logits(model, d, i, hints):
    top, (W, b, mean, std) = model; dev = next(top.parameters()).device; i = torch.tensor(i)
    return (1 - MIX) * torch.cat([top(d["mid"][0, k].to(dev).float()).cpu() for k in i.split(64)]) + MIX * ((d["flat"][0][i] - mean) / std @ W + b) + HINT * hints


def f1(given, fits, best):
    """(F1 over all pictures, average F1 of the collections, [title number, given, right, belong]). A picture belongs where it was put if that fits, otherwise to its best title."""
    right = fits[torch.arange(len(given)), given]; belong = torch.where(right, given, best); rows = [(j, int((given == j).sum()), int(((given == j) & right).sum()), int((belong == j).sum())) for j in range(fits.shape[1])]
    return float(right.float().mean()), float(np.mean([2 * r / (g + b) for _, g, r, b in rows if g + b])), rows


def report(title, given, judges, T):
    """judges: (pictures, 2 judges, titles), 1 for the best title, .5 for others that fit."""
    either = judges.amax(1) > 0; best = judges.sum(1).argmax(1); a, m, rows = f1(given, either, best)
    print(f"{title}: {len(given)} pictures   F1 {a:.3f}   average F1 of the {sum(g + b > 0 for _, g, _, b in rows)} collections {m:.3f}")
    print("  stricter: " + "   ".join(f"{n} {float(x[torch.arange(len(given)), given].float().mean()):.3f}" for n, x in (("judge 1 alone", judges[:, 0] > 0), ("judge 2 alone", judges[:, 1] > 0), ("judges' best title", F.one_hot(best, len(T)) > 0))))
    print("  the judges with each other: " + "   ".join(f"{float((judges[:, 1 - k] > 0)[torch.arange(len(given)), judges[:, k].argmax(1)].float().mean()):.3f}" for k in (0, 1)) + f"   same best title {float((judges[:, 0].argmax(1) == judges[:, 1].argmax(1)).float().mean()):.3f}")
    for j, g, r, b in rows: print(f"    {T[j]:<8}{r} of {g} right, {b} belong there   F1 {2 * r / max(g + b, 1):.2f}")
    return either, best


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("dataset", "labels", "titles", "out"): p.add_argument(a, type=Path)
    p.add_argument("--learn", choices=["train+val", "all"], default="train+val"); p.add_argument("--rounds", type=int, default=14); p.add_argument("--answers", type=Path); p.add_argument("--cache", type=Path); a = p.parse_args()
    dev = best_device(); clock = time.time(); meta, labels, info = (json.load(open(f)) for f in (a.dataset / "meta.json", a.labels, a.titles)); T = list(info); key = {meta[n]["group"]: n for n in labels}; names = list(labels)
    files = [n for n, m in meta.items() if m["group"] in key and m["kind"].startswith("naiwa")]; owner = np.array([key[meta[n]["group"]] for n in files]); row = np.array([files.index(n) for n in names]); at = {n: i for i, n in enumerate(names)}
    J = torch.tensor([[[1. if v[0] == t else .5 if t in v else 0. for t in T] for v in labels[n]] for n in names]); Y = J.mean(1)[[at[o] for o in owner]]
    known = np.array([a.learn == "all" or meta[n]["split"] != "test" for n in names]); mine = known[[at[o] for o in owner]]; whole = siglip().to(dev); vision = whole.vision_model
    if a.cache and a.cache.exists(): d = torch.load(a.cache)
    else:
        d = prepare([a.dataset / "images" / meta[n]["split"] / n for n in files], row.tolist(), dev, vision)
        if a.cache: torch.save(d, a.cache)
    print(f"{len(files)} pictures ready, learning from {mine.sum()}, {time.time() - clock:.0f} s", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION); say = [t.lower() for w in T for t in info[w]]
    with torch.no_grad(): text = F.normalize(whole.get_text_features(**{k: v.to(dev) for k, v in tok(say, padding="max_length", max_length=64, truncation=True, return_tensors="pt").items()}).pooler_output, dim=1).cpu()
    hint = dict(words=T, hint_text=text, hint_owner=torch.tensor([j for j, w in enumerate(T) for _ in info[w]])); r = d["parts"][torch.tensor(known)] @ text.T; r = r - r.mean(2, keepdim=True); hint.update(hint_mean=r.mean((0, 1)), hint_std=r.std((0, 1))); extra = hint_scores(d["parts"], hint)
    # every picture scored by a model that had not learned from it
    groups = np.random.default_rng(0).permutation([n for n, k in zip(names, known) if k]); fold = {n: i % FOLDS for i, n in enumerate(groups)}; f = np.array([fold.get(n, -1) for n in names]); fo = f[[at[o] for o in owner]]; P = torch.zeros(len(names), len(T))
    for k in range(FOLDS): i = np.where(f == k)[0]; P[i] = logits(learn(vision, d, Y, owner, mine & (fo != k), dev, a.rounds), d, row[i], extra[i]).sigmoid(); print(f"part {k + 1} of {FOLDS}, {time.time() - clock:.0f} s", flush=True)
    k = torch.tensor(known); given = P[k].argmax(1); either, _ = report("cross-validation", given, J[k], T); right = either[torch.arange(len(given)), given]
    q, i = P[k].amax(1).sort(); share = right[i].flip(0).cumsum(0).flip(0) / torch.arange(len(q), 0, -1); sure = float(q[(share >= max(SURE, float(right.float().mean()) + .03)).nonzero()[0]]) if (share >= max(SURE, float(right.float().mean()) + .03)).any() else 1.
    print(f"sure from {sure:.2f}: {float((q >= sure).float().mean()):.0%} of the pictures, {float(right[i][q >= sure].float().mean()):.1%} of them right")
    model = learn(vision, d, Y, owner, mine, dev, a.rounds); top, (W, b, mean, std) = model
    torch.save(dict(**hint, top={n: v.half().cpu().contiguous().clone() for n, v in top.state_dict().items()}, weight=W.half(), bias=b, mean=mean, std=std, mix=MIX, hint=HINT, sure=sure), a.out); print(f"saved {a.out}, {time.time() - clock:.0f} s", flush=True)
    if a.learn != "all":
        i = np.where(~known)[0]; p = logits(model, d, row[i], extra[i]).sigmoid(); given = p.argmax(1); either, best = report("test, never learned from", given, J[~k], T)
        if a.answers:
            with open(a.answers, "w", newline="", encoding="utf-8-sig") as out:
                w = csv.writer(out); w.writerow(["picture", "answer key: best title", "judge 1", "judge 2", "model", "right", "sure"])
                for n, j in enumerate(i): w.writerow([names[j], T[best[n]], " ".join(labels[names[j]][0]), " ".join(labels[names[j]][1]), T[given[n]], "yes" if either[n, given[n]] else "NO", "yes" if p[n].max() >= sure else "no"])
