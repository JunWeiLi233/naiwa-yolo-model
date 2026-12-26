"""Train how likely it is that somebody types a search, for the predictions of suggest.py.

usage: train_suggest.py PARAGRAPHS.json SHOWS.json TYPED.json OUT.pt [--all]
PARAGRAPHS, SHOWS  as in search.py index
TYPED       {"好累": 5, "下雨": 4, ...}: searches as people type them, 5 for the most popular ones, 1 for rare ones
--all       learns from every search. Without it, a third is kept hidden and gives the scores: how often the right search is offered after the first characters

The vectors of the search model already know what words mean. One layer on top learns what kind of search is popular: 好累 more than 渐变背景.
"""
import argparse, json, zlib
from pathlib import Path
import torch
from search import Searcher, clean, facts
from suggest import ENDING, Pinyin, Suggester

HARD = (.1, .3, 1., 3., 10., 30.)      # how strongly the layer is held back; the best on a part of the lessons is taken
part = lambda e: zlib.crc32(e.encode()) % 6


def fit(x, y, w, hold):
    m = (w[:, None] * x).sum(0) / w.sum(); c = (w * y).sum() / w.sum(); a = x - m; k = torch.linalg.solve((a * w[:, None]).T @ a + hold * torch.eye(x.shape[1], dtype=x.dtype), (a * w[:, None]).T @ (y - c)); return k, c - m @ k


def scores(rows, asked, said):
    s = Suggester(rows, said); by = {x["text"]: x["likely"] for x in s.rows}
    for name, cut in (("1st character", lambda e: e[:1]), ("2 characters", lambda e: e[:2] if len(e) > 2 else None), ("pinyin of the 1st", lambda e: said(e)[0]), ("2 first letters", lambda e: "".join(p[0] for p in said(e)[:2])), ("pinyin, one letter missing", lambda e: "".join(said(e))[:-1])):
        at = [([ENDING.sub("", x["text"]) for x in s(cut(e), 8)] + [None]) for e in asked if not e.isascii() and cut(e)]; want = [ENDING.sub("", e) for e in asked if not e.isascii() and cut(e)]
        print(f"  {name:28} right one in the first 3: {sum(e in a[:3] for e, a in zip(want, at)) / len(want):.0%}   in all 8: {sum(e in a for e, a in zip(want, at)) / len(want):.0%}   ({len(want)})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); [p.add_argument(k, type=Path) for k in ("paragraphs", "shows", "typed", "out")]; p.add_argument("--all", action="store_true"); a = p.parse_args()
    read = lambda f: json.loads(f.read_text(encoding="utf-8")); s = Searcher(None); typed = {clean(e, s.simple): float(n) for e, n in read(a.typed).items()}
    shows = read(a.shows); pictures = {k: {**x, **shows.get(k, {})} for k, x in read(a.paragraphs).items()}; s.add(pictures); n = s.predict(pictures, typed, None); rows = s.suggester.rows; say = [r["text"] for r in rows]; x = facts(s, say, [r["pictures"] for r in rows]).double()
    y = torch.tensor([typed.get(e, 0.) for e in say]).double(); w = torch.tensor([1. if e in typed else .3 for e in say]).double(); at = torch.tensor([part(e) for e in say]); learn = at >= 2 if not a.all else torch.ones(len(say), dtype=torch.bool); val = learn & (at == 5); less = learn & (at != 5)
    off = {h: float((w[val] * (x[val] @ (r := fit(x[less], y[less], w[less], h))[0] + r[1] - y[val]) ** 2).sum() / w[val].sum()) for h in HARD}; hold = min(off, key=off.get); print("held back", hold, {h: round(v, 3) for h, v in off.items()}, f"always the mean: {float((w[val] * (y[val] - (w[less] * y[less]).sum() / w[less].sum()) ** 2).sum() / w[val].sum()):.3f}")
    k, c = fit(x[learn], y[learn], w[learn], hold); torch.save(dict(weight=k.float(), bias=c.float()), a.out); print(a.out, a.out.stat().st_size, "bytes")
    if not a.all:
        hidden = {e for e in typed if part(e) < 2}; asked = [e for e in say if e in hidden]; said = Pinyin(); guess = (x.float() @ k.float() + c.float()).clamp(0, 5).tolist(); print(f"{n} searches can be offered; {len(asked)} of {len(hidden)} hidden searches find a picture")
        for name, like in (("by the number of pictures", [min(5., r["pictures"] / 6) for r in rows]), ("by the model", guess)): print(name); scores([dict(r, likely=g if e in hidden or e not in typed else typed[e]) for r, e, g in zip(rows, say, like)], asked, said)
        torch.save([dict(r, likely=typed.get(e) or g) for r, e, g in zip(rows, say, guess)], a.out.with_suffix(".rows"))
