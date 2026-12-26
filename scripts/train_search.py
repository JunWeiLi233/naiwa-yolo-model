"""Train the 搜索 model: SciBERT that learns Chinese, and then which paragraph fits what somebody types.

usage: train_search.py META.json PARAGRAPHS.json QUERIES.json WORDS.json OUT.pt [--tags T.json] [--learn train|train+val|all] [--layers 12] [--simple TABLE.json] [--cache FILE]
META        "split" of every picture, as in the other guides
PARAGRAPHS  {"a.jpg": {"zh": "...", "en": "...", "also": ["...", ...]}}
QUERIES     {"a.jpg": {"typed": ["哭", "下雨没带伞", ...], "blind": {"word": "...", "long": "...", ...}}}: what somebody would type to find the picture. "blind" ones were written without
            seeing the paragraph: only they are used for scores
WORDS       {"rain": ["下雨", "雨天", "rain", ...]}: words that people use for a theme; --tags has the themes of every picture: {"a.jpg": ["rain", "night"]}
--learn     which splits to learn from. Scores are printed only for splits it did not learn from
--test      also scores the test pictures. Use it once, after all choices were made on the val pictures
--cache     keeps the lessons of the teacher, SigLIP 2, in FILE
--start     keeps the model after the first part, which does not depend on --learn all, in FILE

1. SciBERT cannot read a single Chinese character. It gets new ones, and copies what SigLIP 2, which reads Chinese, makes of 30,000 words and phrases.
2. It learns to put the paragraph of the right picture first.
"""
import argparse, json, math, pickle, random, re, time, types
from collections import defaultdict
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from search import LONG, LONGEST, Letters, Net, batch, clean, passage, tokenizer
from tag import ENCODER, REVISION as SIGLIP_REVISION, best_device, siglip

BASE, REVISION = "allenai/scibert_scivocab_uncased", "24f92d32b1bfb0bcaf9ab193ff3ad01e87732fc1"
LETTERS = 8.        # weight of the plain comparison of characters; chosen on the val pictures
KINDS = ("word", "short", "mood", "long", "en")


def shrink(v):
    """Tables as whole numbers from -127 to 127 and one size per row: a quarter of the space."""
    if v.dim() != 2: return v.float().contiguous().clone()
    size = v.float().abs().amax(1, keepdim=True).clamp(min=1e-9) / 127; return [(v.float() / size).round().to(torch.int8), size]


class TensorsOnly(pickle.Unpickler):
    """SciBERT's file is in a format too old for weights_only=True. This refuses everything in it that is not a tensor."""
    def find_class(self, module, name):
        if (module, name) in {("collections", "OrderedDict"), ("torch._utils", "_rebuild_tensor_v2"), ("torch._utils", "_rebuild_parameter")} or module == "torch" and name.endswith("Storage"): return super().find_class(module, name)
        raise pickle.UnpicklingError(f"{module}.{name} is not allowed")


def start(layers, texts):
    """SciBERT with the Chinese characters of GB 2312, and those in our own texts, added to its vocabulary."""
    from huggingface_hub import hf_hub_download
    get = lambda f: hf_hub_download(BASE, f, revision=REVISION); vocab = open(get("vocab.txt"), encoding="utf-8").read().split("\n"); vocab = vocab[:-1] if vocab[-1] == "" else vocab; old = torch.load(get("pytorch_model.bin"), map_location="cpu", weights_only=False, pickle_module=types.SimpleNamespace(__name__="tensors", Unpickler=TensorsOnly, load=lambda f, **k: TensorsOnly(f, **k).load()))
    tok = tokenizer(vocab); used = {i for t in texts for i in tok.encode(t).ids}; keep = [i for i, w in enumerate(vocab) if i < 104 or i in used or len(w.replace("##", "")) <= 3 and w.isascii()]       # the rest are words of science
    new = {bytes([a, b]).decode("gb2312") for a in range(0xb0, 0xf8) for b in range(0xa1, 0xff) if not (a == 0xd7 and b > 0xf9)} | set("，。！？、：；“”《》…·") | {c for t in texts for c in t if "\u4e00" <= c <= "\u9fff"}
    new = sorted(new - set(vocab)); net = Net(len(keep) + len(new), layers); state = {k.replace("gamma", "weight").replace("beta", "bias")[5:]: v for k, v in old.items() if k.startswith("bert.") and "pooler" not in k and "position_ids" not in k}
    e = state["embeddings.word_embeddings.weight"]; state["embeddings.word_embeddings.weight"] = torch.cat([e[keep], e.mean(0) + torch.randn(len(new), 768) * e.std(0) * .5]); vocab = [vocab[i] for i in keep] + new
    left = net.bert.load_state_dict({k: v for k, v in state.items() if not (k.startswith("encoder.layer.") and int(k.split(".")[2]) >= layers)}, strict=False); assert not left.unexpected_keys and all("position_ids" in k for k in left.missing_keys), left
    return net, vocab


@torch.no_grad()
def lessons(texts, simple, dev):
    """Words and phrases, and the vectors SigLIP 2 gives them. Words it does not know all get the same vector: those are left out."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ENCODER, revision=SIGLIP_REVISION); m = siglip().to(dev); known = [x.replace("▁", "") for x, _ in sorted(tok.get_vocab().items(), key=lambda x: x[1])]
    words = {clean(x, simple) for x in known if re.fullmatch("[\u4e00-\u9fff]+", x)} | set(list(dict.fromkeys(x for x in known if re.fullmatch("[a-z]{4,}", x)))[:8000]); say = sorted(words) + sorted(set(texts) - words)
    v = torch.cat([F.normalize(m.get_text_features(**{k: x.to(dev) for k, x in tok(say[i:i + 256], padding="max_length", max_length=64, truncation=True, return_tensors="pt").items()}).pooler_output, dim=1).float().cpu() for i in range(0, len(say), 256)])
    blank = (v @ F.normalize(v[[say.index(w) for w in ("大笑", "下雨") if w in say]].mean(0), dim=0)) > .95; zh = torch.tensor([bool(re.search("[\u4e00-\u9fff]", s)) for s in say]); keep = ~blank
    for g in (zh, ~zh): v[g] = F.normalize(v[g] - v[g & keep].mean(0), dim=1)      # Chinese and English words sit in different corners: put both in the middle
    return [s for s, k in zip(say, keep) if k], v[keep].half()


def optimizer(net, extra, lr, fresh, steps):
    new = [net.bert.embeddings.word_embeddings.weight]; heads = [*net.word.parameters(), *net.whole.parameters(), net.scale, *extra]; rest = [p for n, p in net.bert.named_parameters() if "word_embeddings" not in n]
    o = torch.optim.AdamW([dict(params=rest, lr=lr, weight_decay=.01), dict(params=new, lr=fresh, weight_decay=0.), dict(params=heads, lr=fresh, weight_decay=0.)]); return o, torch.optim.lr_scheduler.LambdaLR(o, lambda s: min(1, (s + 1) / (steps * .08)) * max(.02, .5 + .5 * math.cos(math.pi * min(1, s / steps))))


def learn_chinese(net, tok, say, target, dev, rounds, size=192):
    teach = torch.nn.Linear(1536, 768).to(dev); steps = rounds * (len(say) // size); o, plan = optimizer(net, teach.parameters(), 6e-5, 1e-3, steps); net.train(); order = []; seen = 0.; clock = time.time()
    for s in range(steps):
        if not order:       # texts of about the same length together
            x = np.random.permutation(len(say)).tolist(); order = [b for k in range(0, len(x), size * 16) for g in [sorted(x[k:k + size * 16], key=lambda j: len(say[j]))] for b in (g[m:m + size] for m in range(0, len(g), size)) if len(b) == size]; random.Random(s).shuffle(order)
        i = order.pop(); ids, mask = batch(tok, [say[j] for j in i], 64, dev, 8); t = target[i].to(dev).float()
        with torch.autocast(dev, torch.float16 if dev == "mps" else torch.bfloat16, enabled=dev != "cpu"): _, h = net.summary(ids, mask)
        y = F.normalize(teach(h.float()), dim=1); loss = 2 * (1 - (y * t).sum(1)).mean() + F.cross_entropy(y @ t.T / .05, torch.arange(size, device=dev))
        o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); plan.step(); seen += (y * t).sum(1).mean().item()
        if (s + 1) % 200 == 0: print(f"  step {s + 1} of {steps}  like the teacher {seen / 200:.3f}  {time.time() - clock:.0f} s", flush=True); seen = 0.
    return net


def asked(q): return [(k, w) for k, v in q.get("blind", {}).items() for w in (v if isinstance(v, list) else [v])]


class Lessons:
    """What to type for a picture, and which other pictures it also fits."""
    def __init__(self, names, text, also, queries, tags, words, fields, simple):
        self.also = {n: [clean(q, simple) for q in also[n]] for n in names}
        self.names, self.text, self.tags, self.fields = names, text, tags, fields; self.words = {t: [clean(w, simple) for w in ws] for t, ws in words.items()}; self.theme = defaultdict(set)
        for t, ws in words.items():
            for w in ws: self.theme[clean(w, simple)].add(t)
        self.queries = {n: [clean(q, simple) for q in [*queries[n]["typed"], *(w for _, w in asked(queries[n]))] if q] for n in names}

    def fits(self, q, n):
        return bool(self.theme.get(q, set()) & set(self.tags.get(n, []))) or (len(q) > 1 and q in self.text[n]) or q in self.queries[n]

    def paragraph(self, n, r, typed):
        """What the model reads of a picture in training: without the phrases that are being typed, which would make it too easy."""
        some = [q for q in self.also[n] if q not in typed and r.random() < .8]; r.shuffle(some); return " ".join(p for p in (self.text[n], self.fields[n] if r.random() < .5 else "", ";".join(some)) if p)

    def one(self, n, r):
        x = r.random(); mine = [t for t in self.tags.get(n, []) if t in self.words]
        if x < .3 and mine: return r.choice(self.words[r.choice(mine)])
        if x < .42:         # a piece of the paragraph itself
            part = r.choice([p for p in re.split(r"[，。！？、：；,.;:“”《》]", self.text[n]) if len(p) > 1]); part = part.strip()
            if re.search("[\u4e00-\u9fff]", part): k = r.randint(2, 8); i = r.randint(0, max(0, len(part) - k)); return part[i:i + k]
            part = part.split(); k = r.randint(1, 3); i = r.randint(0, max(0, len(part) - k)); return " ".join(part[i:i + k]) or n
        return r.choice(self.queries[n])


def learn_search(net, tok, L, dev, steps, look, size=32, each=2):
    o, plan = optimizer(net, (), 3e-5, 3e-4, steps); r = random.Random(0); net.train(); clock = time.time(); seen = 0.; order = []; near = defaultdict(list)
    for n in L.names:
        for t in L.tags.get(n, []): near[t].append(n)
    for s in range(steps):
        if len(order) < size: order = r.sample(L.names, len(L.names))
        pick, order = order[:size // 2], order[size // 2:]
        for n in list(pick):        # and as many pictures that share a theme, which are harder to tell apart
            c = [x for t in L.tags.get(n, []) for x in near[t] if x not in pick]; pick.append(r.choice(c) if c else r.choice([x for x in L.names if x not in pick]))
        qs = [L.one(n, r) for n in pick for _ in range(each)]; own = torch.arange(size, device=dev).repeat_interleave(each); good = torch.tensor([[float(L.fits(q, n)) for n in pick] for q in qs], device=dev); good[torch.arange(len(qs)), own] = 1.
        ps = [L.paragraph(n, r, set(qs)) for n in pick]; qi, qm = batch(tok, qs, LONGEST, dev, 16); pi, pm = batch(tok, ps, LONG, dev, 64)
        with torch.autocast(dev, torch.float16 if dev == "mps" else torch.bfloat16, enabled=dev != "cpu"): (q, qv), (p, pv) = net(qi, qm), net(pi, pm)
        q, qv, p, pv = q.float(), qv.float(), p.float(), pv.float()
        c = torch.cat([checkpoint(net.compare, q[k:k + 8], qm[k:k + 8], qv[k:k + 8], p, pm, pv, use_reentrant=False) for k in range(0, len(q), 8)])       # in slices, to save memory
        down = F.log_softmax(c, 1); loss = -(down * good / good.sum(1, keepdim=True)).sum(1).mean()
        # the other way round: among everything typed, what was typed for this picture
        back = F.log_softmax(c.T, 1); g = good.T; loss = loss + .3 * -(back * g / g.sum(1, keepdim=True)).sum(1).mean()
        o.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.); o.step(); plan.step(); seen += loss.item()
        if dev == "mps" and s % 5 == 0: torch.mps.empty_cache()
        if (s + 1) % 100 == 0: print(f"  step {s + 1} of {steps}  loss {seen / 100:.3f}  {time.time() - clock:.0f} s", flush=True); seen = 0.
        if (s + 1) % 300 == 0 and s + 1 < steps: look(f"after {s + 1} steps"); net.train()
    return net


@torch.no_grad()
def scores(net, tok, qs, texts, dev):
    """(questions, paragraphs)"""
    net.eval(); P = [(m, *net(i, m)) for i, m in (batch(tok, texts[k:k + 32], LONG, dev) for k in range(0, len(texts), 32))]; out = []
    for k in range(0, len(qs), 64): i, m = batch(tok, qs[k:k + 64], LONGEST, dev); q, v = net(i, m); out.append(torch.cat([net.compare(q, m, v, p, pm, pv) for pm, p, pv in P], 1).float().cpu())
    return torch.cat(out).numpy()


def ranks(s, right):
    """Place of the right picture. Among equal scores it is in the middle."""
    x = s[np.arange(len(s)), right][:, None]; return (s > x).sum(1) + ((s == x).sum(1) + 1) / 2


def report(title, s, right, kinds):
    r = ranks(s, right); kinds = np.array(kinds); line = lambda k: f"{(k <= 1).mean():.2f} {(k <= 5).mean():.2f} {(k <= 10).mean():.2f} {(1 / k).mean():.3f}"
    print(f"{title:<34}" + "   ".join([f"all {line(r)}"] + [f"{k} {line(r[kinds == k])}" for k in KINDS]), flush=True); return (1 / r).mean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for a in ("meta", "paragraphs", "queries", "words", "out"): p.add_argument(a, type=Path)
    p.add_argument("--tags", type=Path); p.add_argument("--learn", choices=["train", "train+val", "all"], default="train"); p.add_argument("--layers", type=int, default=12); p.add_argument("--simple", type=Path)
    p.add_argument("--cache", type=Path); p.add_argument("--start", type=Path); p.add_argument("--test", action="store_true"); p.add_argument("--rounds", type=int, default=12); p.add_argument("--steps", type=int, default=900); a = p.parse_args(); dev = best_device(); dev == "mps" and torch.mps.set_per_process_memory_fraction(.65); torch.manual_seed(0); np.random.seed(0)
    read = lambda f: json.load(open(f)) if f else {}; meta, para, queries, words, tags, simple = map(read, (a.meta, a.paragraphs, a.queries, a.words, a.tags, a.simple)); names = list(para); split = {n: meta[n]["split"] for n in names}
    mine = [n for n in names if a.learn == "all" or split[n] in a.learn.split("+")]; text = {n: clean(passage({k: para[n].get(k) for k in ("zh", "en")}), simple) for n in names}; fields = {n: clean(" ".join([*para[n].get("tag", []), para[n].get("series") or ""]), simple) for n in names}
    parts = {q for n in mine for p in re.split(r"[，。！？、：；,.;:“”《》]", text[n]) for q in [p.strip()] if len(q) > 1} | {clean(q, simple) for n in mine for q in [*queries[n]["typed"], *(w for _, w in asked(queries[n]))]} | {clean(w, simple) for v in words.values() for w in v}
    if a.start and a.start.exists(): s = torch.load(a.start); vocab = s["vocab"]; net = Net(len(vocab), a.layers); net.load_state_dict(s["net"]); net.to(dev); tok = tokenizer(vocab)
    else:
        if a.cache and a.cache.exists(): say, target = torch.load(a.cache)
        else:
            say, target = lessons(parts, simple, dev)
            if a.cache: torch.save((say, target), a.cache)
        net, vocab = start(a.layers, [*say, *(text[n] for n in names)]); net.to(dev); tok = tokenizer(vocab)
        print(f"{len(vocab)} words and characters; learning Chinese from {len(say)} lessons", flush=True); learn_chinese(net, tok, say, target, dev, a.rounds)
        if a.start: torch.save(dict(vocab=vocab, net={k: v.cpu() for k, v in net.state_dict().items()}), a.start)
    texts = [clean(passage({k: para[n][k] for k in ("zh", "en", "also") if k in para[n]}), simple) for n in names]; letters = Letters(texts)

    def look(title, part="val"):
        those = [(clean(q, simple), names.index(n), k) for n in names if split[n] == part and n not in set(mine) for k, q in asked(queries[n])]
        if those: qs, right, kinds = zip(*those); right = np.array(right); l = np.stack([letters.score(q) for q in qs]); s = scores(net, tok, qs, texts, dev); [report(f"{title}, + {w} letters" if w < 99 else "letters only", (s if w < 99 else 0) + w * l, right, kinds) for w in ((LETTERS,) if title.startswith("after") else (0, 2, 5, 8, 99))]
    L = Lessons(mine, text, {n: para[n].get("also", []) for n in names}, queries, tags, words, fields, simple); print(f"learning to search from {len(mine)} pictures. Scores: right picture first, in the first 5, in the first 10, average of 1/place", flush=True); learn_search(net, tok, L, dev, a.steps, look)
    small = {k: shrink(v.cpu()) for k, v in net.state_dict().items() if "position_ids" not in k}; stamp = f"{sum(float(v[0].float().abs().sum()) if isinstance(v, list) else float(v.abs().sum()) for v in small.values()):.6f}"
    torch.save(dict(vocab=vocab, layers=a.layers, simple=simple, net=small, stamp=stamp, letters=LETTERS), a.out); print(f"saved {a.out}")
    look("val")
    if a.test: look("test", "test")
