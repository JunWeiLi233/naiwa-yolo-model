"""Train the small 搜索 model of student_search.py: a tiny network that copies the vectors of the large one, so that everything else in the search stays as it is.

usage: train_student_search.py all    --for val|test|use       every step below, in order; what is finished is not done again, so the same command goes on after a crash
       train_student_search.py bank   --for ...                1. makes up texts and writes down what the large model answers
       train_student_search.py learn  --for ...                2. the small network learns to give the same answers
       train_student_search.py finish --for ...                3. writes the .onnx file, with the limits and the popularity of searches that belong to the small model
       train_student_search.py score  --for val|test           the large and the small model on the searches of these pictures. "test" only once, at the end
       train_student_search.py same                            proves that student_search.py splits words and picks pictures exactly as search.py does
--for      val: never reads anything about the val and test pictures; for choices. test: nothing about the test pictures, for the scores. use: everything, for model/student/search.onnx
--teacher  the large model; by default runs/student/teachers/search.pt, and model/search.pt for "use"
           runs/student/teachers/search.pt has learned from the val pictures itself, so its own scores on val are too good; on the test pictures the comparison is fair
--minutes  stops after so many minutes with exit code 75, which means that there is more to do; the same command goes on later. 0 means that all is done, 1 is an error
--device   mps or cpu

No labels are needed: the texts are what people typed for the pictures, the paragraphs, words, and countless pieces and mixtures of them, and the large model says what each should become.
Everything is written below runs/student/search/NAME, NAME is the value of --for unless given with --name.
"""
import argparse, json, math, random, re, sys, time, unicodedata
from pathlib import Path

import numpy as np, torch, torch.nn.functional as F

import search as large
import student_search as small
from search import DOG, EMOJI, LONG, LONGEST, WHOLE, WORD, clean, passage

ROOT = Path(__file__).resolve().parent.parent
DATA, RUNS = ROOT / "data", ROOT / "runs" / "student" / "search"
LESSONS = ROOT / "runs" / "search" / "lessons.pt"       # 28,000 words and phrases; those from paragraphs are from training pictures only
CHUNK, NEAR_IT, FREE = 512, 4, 6144      # one file of the bank: so many paragraphs, typed texts for each of them, and other typed texts
GROUP = 32          # paragraphs in one step
PAIRS = 1024        # free typed words that are compared with them
SCALE = 1024.       # the steepness of the loss is so small that 16 bits would lose it
SPLIT = r"[，。！？、：；,.;:“”《》]"
KEPT = {"val": ("train",), "test": ("train", "val"), "use": ("train", "val", "test")}
hidden = lambda e: __import__("zlib").crc32(e.encode()) % 6 < 2       # the typed searches that train_suggest.py hides for its scores


def data(which):
    """What this version may read. "names" are its pictures; everything about the others stays out."""
    read = lambda f: json.loads((DATA / f).read_text(encoding="utf-8")); meta = json.loads((ROOT / "dataset_v15" / "meta.json").read_text()); simple = read("search_simplify.json"); para, shows = read("search_paragraphs.json"), read("search_shows.json")
    split = {n: meta[n]["split"] for n in para}; names = [n for n in para if split[n] in KEPT[which]]; typed = {clean(e, simple): float(p) for e, p in read("search_typed.json").items()}
    return dict(names=names, split=split, simple=simple, pictures={n: {**x, **shows.get(n, {})} for n, x in para.items()}, queries=read("search_queries.json"), themes=read("search_words.json"), typed=typed)


def asked(q): return [(k, w) for k, v in q.get("blind", {}).items() for w in (v if isinstance(v, list) else [v])]


class Stream:
    """Endless made-up texts: what somebody might type, and paragraphs together with what somebody might type for them."""
    BEFORE = "我 好 真 太 很 超 超级 有点 快 快要 想 好想 不想 别 没 没有 不要 在 正在 要 去 一起 讨厌 喜欢 会 被 给 一只 两只 一个 穿 戴 拿着 抱着 坐在 躺在 站在 看 吃 喝 玩 打 骑 适合 像 变成 扮成 今天 又 终于 不 害".split()
    AFTER = "死了 死我了 了 啊 呀 吧 呢 吗 成狗 炸了 坏了 爆了 的时候 的人 的样子 时发 的奶蛙 的表情 表情包 着 一下 不动 起来 不了 怎么办 图 哭了 笑死 得要命 到爆 中 里 上 旁边 和朋友 , ! 。".split()
    ENGLISH = "{} frog|{} meme|a {} frog|so {}|i am {}|very {}|not {}|{} and {}|{} with {}|{} in the {}|{} on a {}|{} {}|when you are {}|no {}|my {}|feeling {}|{} {} {}|the {}|{} time|happy {}".split("|")

    def __init__(self, d, vocab, which):
        c = lambda e: clean(e, d["simple"]); self.about, self.mine = {}, set()
        for n in d["names"]:
            x, q = d["pictures"][n], d["queries"][n]; cut = lambda t: [p for p in (p.strip() for p in re.split(SPLIT, c(t))) if len(p) > 1]
            ask = [e for e in map(c, [*x.get("also", []), *(x.get("shows") or []), *q["typed"], *(w for _, w in asked(q))]) if e]; self.about[n] = dict(zh=x.get("zh", ""), en=x.get("en", ""), also=x.get("also", []), ask=ask, parts=cut(x.get("zh", "")), english=cut(x.get("en", ""))); self.mine |= set(ask)
        self.names = list(self.about); self.mine = sorted(self.mine); self.typed = [e for e in d["typed"] if which == "use" or not hidden(e)]; self.words = sorted({c(w) for v in d["themes"].values() for w in v}); say, _ = torch.load(LESSONS, map_location="cpu", mmap=True, weights_only=True); self.lessons = say
        self.latin = sorted({w for w in vocab if re.fullmatch("[a-z]{3,}", w)}); self.signs = [w for w in vocab if len(w) == 1 and "\u4e00" <= w <= "\u9fff"]; self.common = sorted({x for e in [*self.mine, *self.typed, *self.words] for x in e if "\u4e00" <= x <= "\u9fff"}); self.faces = list(EMOJI.values()); self.simple = d["simple"]

    def phrase(self, r):
        x = r.random(); return r.choice(self.mine if x < .42 else self.typed if x < .6 else self.words if x < .75 else self.lessons)

    def part(self, r, a=None):
        """A piece of a sentence of a paragraph, or the whole sentence."""
        a = a or self.about[r.choice(self.names)]; t = r.choice(a["english"] if r.random() < .25 and a["english"] else a["parts"] or a["english"] or ["奶蛙"])
        if r.random() < .3: return t
        if re.search("[\u4e00-\u9fff]", t): k = r.randint(1, 9); i = r.randint(0, max(0, len(t) - k)); return t[i:i + k]
        t = t.split(); k = r.randint(1, 5); i = r.randint(0, max(0, len(t) - k)); return " ".join(t[i:i + k])

    def slip(self, r, t):
        """A typing mistake, or another word in its place."""
        for _ in range(r.choice((1, 1, 2))):
            if not t: break
            i = r.randrange(len(t)); x = r.random(); sign = r.choice(self.common if r.random() < .7 else self.signs) if t[i] > "\u4e00" else r.choice("abcdefghijklmnopqrstuvwxyz")
            t = t[:i] + sign + t[i + 1:] if x < .4 else t[:i] + t[i + 1:] if x < .6 else t[:i] + sign + t[i:] if x < .75 else t[:i] + t[i] + t[i:] if x < .8 else t[:i] + r.choice(self.lessons) + t[i + 1:]
        return t

    def with_more(self, r, t):
        """好累 becomes 我好累啊."""
        if t.isascii():
            say = r.choice(self.ENGLISH); others = [r.choice(self.latin) if r.random() < .4 else self.phrase(r) for _ in range(3)]; return say.format(*[t, *others][:max(1, say.count("{}"))])
        x = r.random(); return (r.choice(self.BEFORE) if x < .65 else "") + t + (r.choice(self.AFTER) if x > .4 else "")

    def short(self, r):
        x = r.random()
        if x < .32: t = self.phrase(r)
        elif x < .47: t = self.part(r)
        elif x < .62: t = self.with_more(r, self.phrase(r))
        elif x < .76: t = r.choice(("", "", " ", ",", "和", "的", "、", "在")).join(self.phrase(r) for _ in range(r.choice((2, 2, 2, 3))))
        elif x < .85: t = self.slip(r, self.phrase(r) if r.random() < .7 else self.part(r))
        elif x < .92: t = r.choice((",", " ", "", "。")).join(self.part(r) for _ in range(r.randint(2, 4)))
        elif x < .95: t = f"{self.phrase(r)} {r.choice(self.faces)} {self.phrase(r) if r.random() < .5 else ''}"
        elif x < .975: t = "".join(r.choice(self.signs) for _ in range(r.randint(1, 6)))
        else: t = " ".join(r.choice(self.latin) for _ in range(r.randint(1, 5)))
        return self.finish(t)

    def finish(self, t): return DOG.sub("死了", clean(t, self.simple)[:LONGEST].strip()) or "奶蛙"

    def long(self, r):
        """A paragraph as the index has it, and typed texts that have to do with it."""
        x = r.random(); own = [r.choice(self.names)] if x < .6 else r.sample(self.names, r.randint(2, 5)); some = [self.about[n] for n in own]; some_of = lambda v, p: [e for e in v if r.random() < p]
        if x < .6:          # a real one: complete as in the index, or with something left out
            a = some[0]; full = r.random() < .5; zh, en, also = a["zh"], a["en"] if full or r.random() < .7 else "", a["also"] if full else some_of(a["also"], .6)
            if x > .45: zh, en = self.other(r, zh), self.other(r, en)
        else:               # sentences of several pictures
            parts = [p for a in some for p in some_of(a["parts"], .5)]; r.shuffle(parts); zh = "".join(p + r.choice(("，", "，", "。", "、", "：")) for p in parts[:r.randint(3, 9)])
            en = ". ".join(p for a in some for p in some_of(a["english"], .5)); also = [e for a in some for e in some_of(a["also"], .4)]; r.shuffle(also)
            if r.random() < .3: also += [self.phrase(r) for _ in range(r.randint(1, 4))]
        tag = [r.choice(self.words) for _ in range(r.randint(1, 5))] if r.random() < .12 else []; text = clean(passage(dict(zh=zh, en=en, also=also, tag=tag)), self.simple) or "奶蛙"; near = []
        for _ in range(NEAR_IT):
            a = r.choice(some); y = r.random(); t = r.choice(a["ask"]) if y < .5 else self.part(r, a) if y < .75 else self.with_more(r, r.choice(a["ask"])) if y < .9 else self.slip(r, r.choice(a["ask"])); near.append(self.finish(t))
        return text, near

    def other(self, r, t):
        """The same text with some of its words replaced."""
        if not re.search("[\u4e00-\u9fff]", t): return " ".join(r.choice(self.latin) if r.random() < .12 else w for w in t.split())
        for _ in range(r.randint(1, 5)): i = r.randrange(len(t)); k = r.randint(1, 4); t = t[:i] + self.phrase(r) + t[i + k:]
        return t


@torch.no_grad()
def answers(net, tok, texts, longest, dev, tokens=12288):
    """What the large model makes of these texts: numbers of the words, how many each text has, and the vectors in 8 bits, one text after the other."""
    ids = [e.ids for e in tok.encode_batch(texts)]; ids = [i if len(i) <= longest else i[:longest - 1] + i[-1:] for i in ids]; order = sorted(range(len(ids)), key=lambda k: -len(ids[k])); words, whole = [None] * len(ids), torch.zeros(len(ids), WHOLE, dtype=torch.int8); k = 0
    pack = lambda v: (v / v.abs().amax(-1, keepdim=True).clamp(min=1e-9) * 127).round().to(torch.int8).cpu()
    while k < len(order):       # the longest first. Only a few different sizes, because the GPU prepares itself for each new one; empty places are filled with texts of nothing
        n = 16 * -(-len(ids[order[k]]) // 16); size = max(1, tokens // n); some = order[k:k + size]; k += size; a, m = torch.zeros(size, n, dtype=torch.long), torch.zeros(size, n, dtype=torch.long); m[:, 0] = 1
        for i, j in enumerate(some): a[i, :len(ids[j])] = torch.tensor(ids[j]); m[i, :len(ids[j])] = 1
        with torch.autocast(dev, torch.bfloat16, enabled=dev == "mps"): h, s = net.summary(a.to(dev), m.to(dev))
        w, v = pack(net.word(h.float())), pack(net.whole(s.float())); whole[some] = v[:len(some)]
        for i, j in enumerate(some): words[j] = w[i, :len(ids[j])].clone()
    return dict(ids=torch.tensor([x for i in ids for x in i], dtype=torch.int16), n=torch.tensor([len(i) for i in ids], dtype=torch.int16), words=torch.cat(words), whole=whole)


def teacher(path, dev="cpu"):
    s = large.Searcher(None, path, dev); assert len(s.tok.get_vocab()) < 32768; return s


def bank(a):
    b = torch.load(a.teacher, map_location="cpu", mmap=True, weights_only=True); vocab, stamp = b["vocab"], b["stamp"]; clock = time.time(); made = 0; folder = a.folder / "bank"; folder.mkdir(parents=True, exist_ok=True); note = folder / "teacher.txt"
    if note.exists() and note.read_text() != stamp: sys.exit(f"{folder} was made by another large model. Move it away, or use another --name")
    note.write_text(stamp); left = [k for k in range(a.chunks) if not (folder / f"{k:04}.pt").exists()]
    if not left: print(f"all {a.chunks} parts of the bank are there"); return True
    S = Stream(data(a.which), vocab, a.which); t = teacher(a.teacher, a.device); print(f"{len(S.names)} pictures, {len(S.mine)} texts typed for them, {len(S.typed)} searches, {len(S.lessons)} lessons; {len(left)} of {a.chunks} parts of the bank are missing", flush=True)
    for k in left:
        if time.time() > a.end: print("time is over: run it again to go on"); return False
        r = random.Random(f"{a.which} {k}"); pairs = [S.long(r) for _ in range(CHUNK)]; typed = [q for _, q in pairs]; free = [S.short(r) for _ in range(FREE)]
        out = dict(long=answers(t.net, t.tok, [p for p, _ in pairs], LONG, a.device), near=answers(t.net, t.tok, [q for g in typed for q in g], LONGEST, a.device), free=answers(t.net, t.tok, free, LONGEST, a.device))
        torch.save(out, folder / "new.part"); (folder / "new.part").rename(folder / f"{k:04}.pt"); made += 1
        if made % 5 == 1: print(f"  part {k + 1} of {a.chunks}, {(time.time() - clock) / made:.1f} s each", flush=True)
        if a.device == "mps": torch.mps.empty_cache()
    return True


class Layer(torch.nn.Module):
    def __init__(self, wide, heads, inner):
        super().__init__(); self.heads = heads; self.n1, self.n2 = torch.nn.LayerNorm(wide), torch.nn.LayerNorm(wide); self.ask, self.out, self.up, self.down = torch.nn.Linear(wide, 3 * wide), torch.nn.Linear(wide, wide), torch.nn.Linear(wide, inner), torch.nn.Linear(inner, wide)

    def forward(self, x, hide):
        b, n, w = x.shape; q, k, v = self.ask(self.n1(x)).view(b, n, 3, self.heads, w // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        x = x + self.out(((q @ k.transpose(-1, -2) / (w // self.heads) ** .5 + hide).softmax(-1) @ v).transpose(1, 2).reshape(b, n, w)); return x + self.down(F.gelu(self.up(self.n2(x))))


class Small(torch.nn.Module):
    """A tiny transformer. Gives the same two kinds of vectors as search.Net."""
    def __init__(self, words, narrow=128, wide=256, layers=2, heads=4, inner=1024):
        super().__init__(); self.form = dict(words=words, narrow=narrow, wide=wide, layers=layers, heads=heads, inner=inner); self.table = torch.nn.Embedding(words, narrow); self.place = torch.nn.Embedding(LONG, narrow); self.widen = torch.nn.Linear(narrow, wide)
        self.layers = torch.nn.ModuleList(Layer(wide, heads, inner) for _ in range(layers)); self.norm = torch.nn.LayerNorm(wide); self.word = torch.nn.Linear(wide, WORD); self.whole = torch.nn.Linear(2 * wide, WHOLE); self.register_buffer("scale", torch.zeros(2)); torch.nn.init.normal_(self.place.weight, std=.02)

    def forward(self, ids, mask):
        m = mask.to(self.place.weight.dtype); x = self.widen(self.table(ids) + self.place.weight[:ids.shape[1]]); hide = (1 - m[:, None, None]) * -1e4
        for l in self.layers: x = l(x, hide)
        x = self.norm(x); s = torch.cat([x[:, 0], (x * m[..., None]).sum(1) / m.sum(1, keepdim=True)], 1); w, v = self.word(x).float(), self.whole(s).float()
        return w / w.norm(dim=-1, keepdim=True).clamp(min=1e-6) * m[..., None], v / v.norm(dim=-1, keepdim=True).clamp(min=1e-6)

    compare = large.Net.compare


def fresh(t, a):
    """The small network. Its table of words begins as the most important directions of the large one."""
    e = t.net.bert.embeddings.word_embeddings.weight.detach().float().cpu(); net = Small(len(e), a.narrow, a.wide, a.layers, a.wide // 64, 4 * a.wide); e = e - e.mean(0); _, v = torch.linalg.eigh(e.T @ e); e = e @ v[:, -a.narrow:]
    net.table.weight.data = e / e.std() * .1; net.scale.data = t.net.scale.detach().cpu().clone(); return net


def rows(x, begin, some, dev, step):
    """These texts of one part of the bank, filled up to the same length."""
    n = x["n"][some].long(); w = step * -(-int(n.max()) // step); mask = torch.arange(w)[None] < n[:, None]; at = (begin[some][:, None] + torch.arange(w)[None])[mask]; ids = torch.zeros(len(some), w, dtype=torch.long); ids[mask] = x["ids"][at].long(); v = torch.zeros(len(some), w, WORD, dtype=torch.int8); v[mask] = x["words"][at]
    return ids.to(dev), mask.to(dev).float(), F.normalize(v.to(dev).float(), dim=-1), F.normalize(x["whole"][some].to(dev).float(), dim=-1)


def learn(a):
    d = data(a.which); files = sorted((a.folder / "bank").glob("[0-9]*.pt"))
    if not files: sys.exit("the bank is empty: run bank first")
    dev, state = a.device, a.folder / "state.pt"; torch.manual_seed(0); t = teacher(a.teacher); each = CHUNK // GROUP; s = 0; best = None
    if (a.folder / "bank" / "teacher.txt").read_text() != t.stamp: sys.exit("the bank was made by another large model")
    if state.exists():
        old = torch.load(state, map_location="cpu", weights_only=True); net = Small(**old["form"]); net.load_state_dict(old["net"]); mean = old["mean"]; s = old["step"]
        if s >= a.steps: print(f"already learned {s} steps"); return True
        print(f"goes on after step {s}", flush=True)
    else: net = fresh(t, a); mean = {k: v.clone() for k, v in net.state_dict().items()}
    net.to(dev).train(); mean = {k: v.to(dev) for k, v in mean.items()}; p = [q for q in net.parameters()]; o = torch.optim.AdamW([dict(params=[q for q in p if q.ndim > 1 and q is not net.table.weight], weight_decay=.01), dict(params=[q for q in p if q.ndim < 2 or q is net.table.weight], weight_decay=0.)], lr=a.lr, betas=(.9, .98))
    if s: o.load_state_dict(old["optimizer"]); del old
    print(f"{sum(q.numel() for q in p) / 1e6:.2f} million numbers, {len(files)} parts of the bank, {a.steps} steps", flush=True); look = watch(d, t, a); del t; seen = []; clock = saved = time.time(); first = s; bad = 0

    def save(): torch.save(dict(form=net.form, net={k: v.cpu() for k, v in net.state_dict().items()}, mean={k: v.cpu() for k, v in mean.items()}, optimizer=o.state_dict(), step=s), a.folder / "state.part"); (a.folder / "state.part").rename(state)

    while s < a.steps:
        turn, k = divmod(s // each, len(files)); part = torch.load(files[random.Random(turn).sample(range(len(files)), len(files))[k]], map_location="cpu", weights_only=True); begin = {n: torch.cumsum(x["n"].long(), 0) - x["n"].long() for n, x in part.items()}
        r = np.random.default_rng(s // each); alike_long = lambda n, off: np.argsort(n.numpy() + off * r.random(len(n)), kind="stable").reshape(each, -1); long, free = alike_long(part["long"]["n"], 40), r.permuted(alike_long(part["free"]["n"], 1), axis=1); r.shuffle(long); r.shuffle(free)      # texts of about the same length together
        for g in range(s % each, each):
            own = torch.from_numpy(long[g]); near = (own[:, None] * NEAR_IT + torch.arange(NEAR_IT)).flatten(); near = near[part["near"]["n"][near].argsort(descending=True)]; lr = a.lr * min(1, (s + 1) / 300) * (.02 + .98 * (.5 + .5 * math.cos(math.pi * s / a.steps)))
            for q in o.param_groups: q["lr"] = lr
            batches = [rows(part[n], begin[n], some, dev, step) for n, some, step in (("long", own, 32), ("near", near[:GROUP], 8), ("near", near[GROUP:], 4), ("free", torch.from_numpy(free[g]), 4))]; share = (1 / 3, 1 / 12, 1 / 4, 1 / 3)      # how much each of them counts
            with torch.autocast("mps", torch.float16, enabled=dev == "mps"): got = [net(ids, m) for ids, m, _, _ in batches]       # 16 bits: a third faster
            words = sum(x * ((1 - (y * w).sum(-1)) * m).sum() / m.sum() for x, (y, _), (_, m, w, _) in zip(share, got, batches)); whole = sum(x * (1 - (z * v).sum(1)).mean() for x, (_, z), (_, _, _, v) in zip(share, got, batches))
            (_, pm, pw, pv), (y, z), order_, size = batches[0], got[0], 0., 0.
            for part_, (_, qm, qw, qv), (u, x) in zip(share[1:], batches[1:], got[1:]):        # typed texts against paragraphs: the same order, and the same scores. Fewer of the free ones, because every word meets every word
                few = len(qm) if part_ < .3 else max(16, min(len(qm), PAIRS // qm.shape[1])); qm, qw, qv, u, x = qm[:few], qw[:few], qv[:few], u[:few], x[:few]
                with torch.no_grad(): right = net.compare(qw, qm, qv, pw, pm, pv)
                mine = net.compare(u, qm, x, y, pm, z); order_ = order_ + 1.5 * part_ * F.kl_div(F.log_softmax(mine, 1), F.log_softmax(right, 1), log_target=True, reduction="batchmean"); size = size + 1.5 * part_ * F.smooth_l1_loss(mine, right)
            loss = a.words * words + a.whole * whole + a.order * order_ + a.size * size; seen.append(torch.stack([words, whole, order_, size]).detach())
            o.zero_grad(); (loss * SCALE).backward(); torch._foreach_div_([q.grad for q in p], SCALE); steep = float(torch.nn.utils.clip_grad_norm_(p, 1.)); s += 1; keep = min(.999, s / (9 + s))
            if math.isfinite(steep): o.step(); bad = 0
            else:       # 16 bits were not enough once: leave this step out
                bad += 1
                if bad > 20: sys.exit(f"the numbers are not finite for 20 steps before step {s} (loss {loss.item()}): start again from {state} with a smaller --lr")
            with torch.no_grad(): torch._foreach_lerp_([mean[k] for k, _ in net.named_parameters()], [q.detach() for q in p], 1 - keep)
            if s % a.show == 0 or s == a.steps:
                print(f"  step {s} of {a.steps}  " + "  ".join(f"{k} {v:.4f}" for k, v in zip(("words", "whole", "order", "size"), torch.stack(seen).mean(0).tolist())) + f"  {(time.time() - clock) / 60:.1f} min, {(s - first) / (time.time() - clock):.1f} steps a second", flush=True); seen = []
            if s % (10 * a.show) == 0 or s == a.steps: look(net, mean, f"after {s}")
            if s == a.steps: break
        if time.time() - saved > 180: save(); saved = time.time()
        if time.time() > a.end and s < a.steps: save(); print(f"time is over at step {s} of {a.steps}: run it again to go on"); return False
    save(); return True


def texts_of(d, names): return [clean(passage({k: d["pictures"][n][k] for k in ("zh", "en", "also") if k in d["pictures"][n]}), d["simple"]) for n in names]


def watch(d, t, a):
    """The blind searches of the val pictures among all paragraphs that this version may read, and the val ones."""
    from train_search import KINDS, LETTERS, Letters, report, scores
    val = [n for n in d["split"] if d["split"][n] == "val"]; names = [n for n in d["split"] if d["split"][n] != "test"]; texts = texts_of(d, names); at = {n: i for i, n in enumerate(names)}; those = [(clean(q, d["simple"]), at[n], k) for n in val for k, q in asked(d["queries"][n])]; qs, right, kinds = zip(*those); right = np.array(right); l = LETTERS * np.stack([Letters(texts).score(q) for q in qs])
    file = a.folder / "watch.pt"
    if not file.exists(): torch.save(torch.from_numpy(scores(t.net, t.tok, qs, texts, "cpu")), file)
    want = torch.load(file, weights_only=True).numpy(); report("  the large model on val", want + l, right, kinds); tok = t.tok

    @torch.no_grad()
    def look(net, mean, title):
        now = {k: v.clone() for k, v in net.state_dict().items()}; net.load_state_dict(mean); s = scores(net, tok, qs, texts, a.device); net.load_state_dict(now); net.train()
        report(f"  {title}, val", s + l, right, kinds); top = np.argsort(-(want + l), 1)[:, :10]; mine = np.argsort(-(s + l), 1)[:, :10]; print(f"    off by {np.abs(s - want).mean():.2f} in the score, {np.mean([len(set(x) & set(y)) for x, y in zip(top, mine)]) / 10:.3f} of the first 10 are the same", flush=True)
    return look


def signs(vocab, file=RUNS / "signs.json"):
    """Which characters the package tokenizers leaves out, takes off a letter and sets apart, asked for every character there is. Ranges as first, last, first, last ..."""
    if file.exists(): return json.loads(file.read_text())
    from tokenizers.normalizers import BertNormalizer
    from tokenizers.pre_tokenizers import BertPreTokenizer
    off = dict(handle_chinese_chars=False, lowercase=False); clear, bare, cut = BertNormalizer(clean_text=True, strip_accents=False, **off), BertNormalizer(clean_text=False, strip_accents=True, **off), BertPreTokenizer(); out = {k: [] for k in ("gone", "marks", "points")}
    for i in range(0x110000):
        if 0xd800 <= i < 0xe000: continue
        c = chr(i)
        for k, yes in (("gone", clear.normalize_str(c) == ""), ("marks", unicodedata.normalize("NFD", c) == c and bare.normalize_str(c) == ""), ("points", [x for x, _ in cut.pre_tokenize_str(f"a{c}a")] == ["a", c, "a"])):
            if yes and out[k] and out[k][-1] == i - 1: out[k][-1] = i
            elif yes: out[k] += [i, i]
    file.parent.mkdir(parents=True, exist_ok=True); file.write_text(json.dumps(out)); return out


def attach(file, out, about):
    """The network with a note that student_search.py reads: an .onnx file may have more fields at its end (number 14: a name and a text)."""
    def field(number, b):
        n, size = len(b), b""
        while n > 127: size += bytes([n & 127 | 128]); n >>= 7
        return bytes([number << 3 | 2]) + size + bytes([n]) + b
    import student_core
    out.parent.mkdir(parents=True, exist_ok=True); new = out.with_suffix(".part"); new.write_bytes(file.read_bytes() + field(14, field(1, b"search") + field(2, json.dumps(about, ensure_ascii=False).encode()))); new.rename(out); student_core.net.cache_clear()


def both(d, t, model, names, folder):
    """The large and the small search, with the same pictures. The large one reads slowly on a processor: its index is kept. It is asked through Borrowed, which "same" proves to give the same results, and which is much faster."""
    some = {n: d["pictures"][n] for n in names}; file = folder / f"large_{len(names)}.pt"; T = None
    if file.exists():
        try: T = large.Searcher(file, t)
        except ValueError: pass
    if T is None: T = large.Searcher(None, t); T.add(some); T.save(file)
    T, net = Borrowed(T, torch.load(t, map_location="cpu", mmap=True, weights_only=True)["vocab"]), T; net.items = []; net.ready(); S = small.Searcher(None, model); S.add(some); assert [x["name"] for x in S.items] == [x["name"] for x in T.items]; return T, S


def shown(s, texts):
    """The numbers of all pictures that a search shows for each text, best first."""
    out = []
    for k in range(0, len(texts), 128): some = texts[k:k + 128]; out += [s.rank(e, MOST, x)[0] for e, x in zip(some, s.read([s.meaning(e)[0] or " " for e in some]))]
    return out


MOST = 10000        # all of them


def alike(right, mine):
    """0 to 1: how much two lists of pictures have in common; two empty ones are the same."""
    n = len(set(right) & set(mine)); return 1. if not right and not mine else 2 * n / (len(right) + len(mine))


def agreement(title, T, S, texts):
    keep = S.said, S.meant, S.near, S.spread; S.said = S.meant = S.near = 1e9; sure = shown(S, texts); S.said, S.meant, S.near, S.spread = keep; right, mine = shown(T, texts), shown(S, texts)
    for name, at in (("all", range(len(texts))), ("of these, not decided by the lists alone", [i for i, x in enumerate(sure) if not x])):
        r, m = [right[i] for i in at], [mine[i] for i in at]; n = sum(len(set(x) & set(y)) for x, y in zip(r, m)); each = [(len(set(x) & set(y)), len(y), len(x)) for x, y in zip(r, m)]; mean = lambda v: np.mean(v) if len(v) else float("nan"); p, q = [a / b for a, b, _ in each if b], [a / c for a, _, c in each if c]
        print(f"{title}, {name}: {len(at)} searches. Shown by the small one and by the large one too {mean(p):.3f} (all results together {n / max(1, sum(map(len, m))):.3f}), shown by the large one and by the small one too {mean(q):.3f} ({n / max(1, sum(map(len, r))):.3f}), "
              f"in common {mean([alike(x, y) for x, y in zip(r, m)]):.3f}, both the same pictures {mean([set(x) == set(y) for x, y in zip(r, m)]):.3f}, the same first one {mean([x[:1] == y[:1] for x, y in zip(r, m)]):.3f}, the same in the first 8 {mean([alike(x[:8], y[:8]) for x, y in zip(r, m)]):.3f}, nothing found {sum(not x for x in r)} and {sum(not y for y in m)}", flush=True)
    return np.mean([alike(x, y) for x, y in zip(right, mine)])


def limits(T, S, d, stream, count=1600):
    """The limits with which the small model shows the same pictures as the large one, on typed texts that need them."""
    r = random.Random("limits"); ask = sorted({*stream.mine, *stream.typed}); r.shuffle(ask); made = [stream.short(r) for _ in range(count)]; ask = ask[:2 * count]
    S.said = S.meant = S.near = 1e9; texts = [e for some in (ask, made) for e in [e for e, x in zip(some, shown(S, some)) if not x and len(e) > 2][:count // 2]]; right = shown(T, texts); vectors = [x for k in range(0, len(texts), 128) for x in S.read([S.meaning(e)[0] or " " for e in texts[k:k + 128]])]
    now = dict(said=small.SAID, meant=small.MEANT, near=small.NEAR, spread=small.SPREAD); shape = len(texts), len(S.items); like, near, all_words, want, long = np.zeros(shape, np.float32), np.full(shape, -1., np.float32), np.zeros(shape, bool), np.zeros(shape, bool), np.zeros((len(texts), 1), bool)
    for i, (e, (w, v), x) in enumerate(zip(texts, vectors, right)):      # everything that rank() looks at, once: then hundreds of limits can be tried
        q, word, _ = S.meaning(e); full = clean(e, S.simple); size = len(re.findall("[\u4e00-\u9fff]", full)) + 2 * len(re.findall("[a-z0-9]+", full)); like[i] = S.compare(w, v); want[i, x] = True; long[i] = len(re.findall("[\u4e00-\u9fff]|[a-z0-9]+", q)) >= small.LONGER
        if not word and size >= 4: all_words[i] = S.letters.score(q) > .999
        if not word and size >= small.SHORT:
            np.maximum.at(near[i], S.owner, S.show @ v)
            if re.match("不|没|别|讨厌", q): near[i, [any(len(e) > 1 and e in q for e in x["shows"] or []) for x in S.items]] = -1

    def fits(l):
        ok = like >= l["meant"]; a = all_words & ok; return np.where(a.any(1, keepdims=True), a, np.where(long, ok & (like >= like.max(1, keepdims=True) - l["spread"]), ok & (near >= l["near"])))

    def good(l):        # like alike(), but a picture too many counts four times as much as a missing one: the search has to be strict
        f = fits(l); n = f.sum(1) + want.sum(1) / 4; return float(np.where(n > 0, 1.25 * (f & want).sum(1) / np.maximum(n, .25), 1).mean())

    def use(l):
        for k, x in l.items(): setattr(S, k, x)

    before = good(now)
    for _ in range(3):
        for k, tries in (("meant", np.arange(12, 20.1, .25)), ("near", np.arange(.5, .86, .01)), ("spread", np.arange(.25, 4.1, .25))): tried = {x: good({**now, k: x}) for x in np.round(tries, 3).tolist()}; now[k] = max(tried, key=lambda x: (tried[x], -abs(x - now[k])))
    after = good(now); use(now); f = fits(now); some = r.sample(range(len(texts)), min(300, len(texts))); assert all(set(S.rank(texts[i], MOST, vectors[i])[0]) == set(np.flatnonzero(f[i])) for i in some), "limits() and rank() do not agree"
    keep = S.items, T.items; S.items, T.items = ([dict(x, shows=None, show=x["show"][:0]) for x in s.items] for s in (S, T)); S.ready(); T.ready()      # pictures without a list
    ask = [e for e in texts if 1 < len(e) < 12][:500]; at = dict(zip(texts, vectors)); right = shown(T, ask); tried = {}
    for x in np.arange(12, 18.1, .5).tolist(): S.said = x; tried[x] = float(np.mean([alike(a, S.rank(e, MOST, at[e])[0]) for a, e in zip(right, ask)]))
    now["said"] = max(tried, key=lambda x: (tried[x], -abs(x - small.SAID))); S.items, T.items = keep; S.ready(); T.ready(); use(now)
    print(f"limits {now}: as the large model decides, strictly counted, {before:.3f} -> {after:.3f} on {len(texts)} texts; pictures without a list {tried[small.SAID]:.3f} -> {tried[now['said']]:.3f}", flush=True); return now


def popular(S, d, names, everything):
    """How likely it is that somebody types a search, from the vectors of the model S: the same as in train_suggest.py, with these pictures."""
    from train_suggest import HARD, fit, part
    some = {n: d["pictures"][n] for n in names}; S.predict(some, d["typed"], None); found = S.suggester.rows; say = [x["text"] for x in found]; x = torch.as_tensor(small.facts(S, say, [x["pictures"] for x in found])).double(); typed = d["typed"]
    y = torch.tensor([typed.get(e, 0.) for e in say]).double(); w = torch.tensor([1. if e in typed else .3 for e in say]).double(); at = torch.tensor([part(e) for e in say]); use = at >= 2 if not everything else torch.ones(len(say), dtype=torch.bool); val = use & (at == 5); less = use & (at != 5)
    off = {h: float((w[val] * (x[val] @ (r := fit(x[less], y[less], w[less], h))[0] + r[1] - y[val]) ** 2).sum() / w[val].sum()) for h in HARD}; hold = min(off, key=off.get); k, c = fit(x[use], y[use], w[use], hold); print(f"popularity: held back {hold}, off by {off[hold]:.3f} (square) on searches it did not see", flush=True); return dict(weight=[round(v, 6) for v in k.tolist()], bias=round(float(c), 6))


def out_file(a): return ROOT / "model" / "student" / "search.onnx" if a.which == "use" and a.name == "use" else a.folder / "search.onnx"


def finish(a):
    from student_export import export
    d = data(a.which); s = torch.load(a.folder / "state.pt", map_location="cpu", weights_only=True); net = Small(**s["form"]); net.load_state_dict(s["mean"]); base, out = a.folder / "net.onnx", out_file(a); print(f"learned {s['step']} steps"); b = torch.load(a.teacher, map_location="cpu", weights_only=True); vocab = b["vocab"]
    export(net, (torch.randint(104, 5000, (3, 9)), torch.tensor([[1] * 9, [1] * 7 + [0] * 2, [1] * 4 + [0] * 5])), base, ("ids", "mask"), ("words", "whole"), {"ids": {0: "n", 1: "long"}, "mask": {0: "n", 1: "long"}, "words": {0: "n", 1: "long"}, "whole": {0: "n"}}, a.bits)
    import zlib
    about = dict(vocab=vocab, signs=signs(vocab), simple=d["simple"], stamp=f"{zlib.crc32(base.read_bytes()):08x}", letters=b["letters"], scale=net.scale.exp().tolist()); draft = a.folder / "draft.onnx"; attach(base, draft, about)
    T, S = both(d, a.teacher, draft, d["names"], a.folder); stream = Stream(d, vocab, a.which)
    if time.time() > a.end: print("time is over: run it again to go on"); return False       # the index of the large model is kept, it was the longest part
    if a.which == "val": val = blind(d, "val"); agreement("val searches before", T, S, [q for _, _, q in val])
    about["limits"] = limits(T, S, d, stream)
    if a.which == "val": agreement("val searches after", T, S, [q for _, _, q in val]); hid = [e for e in d["typed"] if hidden(e)]; agreement("typed searches it did not see", T, S, hid)
    about["likely"] = popular(S, d, d["names"], a.which == "use"); attach(base, out, about); draft.unlink(); print(f"saved {out}, {out.stat().st_size / 1e6:.2f} MB")
    if a.which == "use": print("now make the index: student_search.py index data/search_paragraphs.json data/search_shows.json --pictures FOLDER")
    return True


def blind(d, part): return [(n, k, q) for n in d["split"] if d["split"][n] == part for k, q in asked(d["queries"][n])]


def score(a):
    """The large and the small model, with exactly the same searches, paragraphs and rules."""
    from train_search import LETTERS, Letters, report, scores
    from train_suggest import part, scores as offered
    from suggest import Pinyin
    if a.which == "use": sys.exit("the model for use has read everything: there is nothing to score it with")
    d = data(a.which); names = list(d["split"]); T, S = both(d, a.teacher, out_file(a), names, a.folder); asks = blind(d, a.which); qs = [clean(q, d["simple"]) for _, _, q in asks]; right = np.array([names.index(n) for n, _, _ in asks]); kinds = [k for _, k, _ in asks]; texts = texts_of(d, names)
    if time.time() > a.end: print("time is over: run it again to go on"); return False       # the index of the large model is kept, it was the longest part
    print(f"{len(qs)} searches of the {len({n for n, _, _ in asks})} {a.which} pictures among {len(names)} paragraphs. First, in the first 5, in the first 10, average of 1/place"); l = LETTERS * np.stack([Letters(texts).score(q) for q in qs])
    assert texts == [x["read"] for x in S.items]; mine = np.stack([S.compare(*S.encode([q])[0]) for q in qs]); report("the large model", scores(T.t.net, T.t.tok, qs, texts, "cpu") + l, right, kinds); report("the small model", mine + l, right, kinds); report("letters only", l, right, kinds)
    print("\nThe pictures that find() shows, the small model against the large one:"); agreement(f"{a.which} searches", T, S, [q for _, _, q in asks]); agreement("typed searches", T, S, list(d["typed"])); agreement("typed searches it did not learn from", T, S, [e for e in d["typed"] if hidden(e)])
    print("\nPredictions while typing: how often the right one is offered, for searches whose popularity was hidden")
    for name, s in (("the large model", T), ("the small model", S)):
        few = d["names"]; keep = s.items; s.items = [x for x in keep if x["name"] in set(few)]; s.ready(); like = popular(s, d, few, False); s.items = keep; s.ready(); s.predict({n: d["pictures"][n] for n in names}, d["typed"], None); found = s.suggester.rows; say = [x["text"] for x in found]
        guess = small.estimate(s, say, [x["pictures"] for x in found], like); secret = {e for e in d["typed"] if part(e) < 2}; wanted = [e for e in say if e in secret]; print(f"{name}: {len(say)} searches can be offered, {len(wanted)} of {len(secret)} hidden ones find a picture")
        offered([dict(r, likely=float(g) if e in secret or e not in d["typed"] else d["typed"][e]) for r, e, g in zip(found, say, guess)], wanted, Pinyin())
    return True


class Borrowed(small.Searcher):
    """student_search.py with the vectors of the large model, to prove that everything around the network is right."""
    def __init__(self, t, vocab, index=None):
        self.t = t; self.simple, self.tok, self.stamp, self.letters_count, self.scale, self.likely = t.simple, small.Splitter(vocab, signs(vocab)), t.stamp, t.letters_count, t.net.scale.exp().tolist(), None; self.said, self.meant, self.near, self.spread = small.SAID, small.MEANT, small.NEAR, small.SPREAD; self.suggester = small.Suggester([])
        self.items = [dict(x, words=x["words"].numpy(), whole=x["whole"].numpy(), part=x["part"].numpy(), show=x["show"].numpy()) for x in t.items]; self.ready()

    def encode(self, texts, longest=LONGEST):
        with torch.no_grad(): i, m = large.batch(self.t.tok, texts, longest); w, v = self.t.net(i, m); return [(w[k, :n].numpy(), v[k].numpy()) for k, n in enumerate(m.sum(1).tolist())]


def same(a):
    for k in ("WORD", "WHOLE", "LONG", "LONGEST", "MOST", "SAID", "MEANT", "NEAR", "SPREAD", "OFFERED", "UNASKED", "FOUND", "SHORT", "LONGER", "EMOJI", "FEELING", "VERY", "OTHER", "VERB", "SAYING", "SMALL", "ABOUT", "DOG", "CUT", "PAGE"):
        if getattr(large, k) != getattr(small, k): sys.exit(f"{k} in student_search.py is not what it is in search.py")
    print("the rules are the same"); path = a.teacher; vocab = torch.load(path, map_location="cpu", weights_only=True)["vocab"]; t = large.Searcher(None, path); mine = small.Splitter(vocab, signs(vocab)); texts = set()

    def strings(x):
        if isinstance(x, str): texts.add(x)
        elif isinstance(x, dict): [strings(e) for kv in x.items() for e in kv]
        elif isinstance(x, list): [strings(e) for e in x]
    for f in sorted(DATA.glob("search_*.json")): strings(json.loads(f.read_text(encoding="utf-8")))
    d = data("use"); texts |= {passage(x) for x in d["pictures"].values()}; r = random.Random(0); n = len(texts); signs_ = [chr(i) for i in range(0x3000) if not 0xd800 <= i < 0xe000] + list("ｆｕｌｌ１２　㍿①é𠀀𝐀🥰👨‍👩‍👧İıßΣς가힣ｶﾞ[]#"); some = sorted(texts)
    odd = {"".join(r.choice(signs_ if r.random() < .3 else r.choice(some)) for _ in range(r.randint(1, 60))) for _ in range(20000)} | {chr(i) for i in range(0x20000) if not 0xd800 <= i < 0xe000} | {"a" + chr(i) + "b" for i in range(0x20000) if not 0xd800 <= i < 0xe000} | {"[CLS] a[SEP]b [MASK]", "x" * 100, "x" * 101, "", " "}
    for name, group in (("texts in data/search_*.json", texts), ("the same after clean()", {clean(x, t.simple) for x in texts}), ("texts full of strange signs, after clean() as in every search", {clean(x, t.simple) for x in odd} | {x for x in odd if len(x) < 4})):
        for x in group:
            e = t.tok.encode(x)
            if (e.ids, e.offsets) != mine(x): sys.exit(f"split in another way: {x!r}\n{list(zip(e.tokens, e.offsets))}\n{mine(x)}")
        print(f"{len(group)} {name}: split in exactly the same way", flush=True)
    full = a.folder / "large_739.pt"; full.parent.mkdir(parents=True, exist_ok=True); T = None
    try: T = large.Searcher(full, path) if full.exists() else None
    except ValueError: pass
    if T is None: T = large.Searcher(None, path); T.add(d["pictures"]); T.save(full)
    S = Borrowed(T, vocab); again = Borrowed(t, vocab); few = dict(list(d["pictures"].items())[:40]); again.add(few)
    for x, y in zip(again.items, S.items): assert x["name"] == y["name"] and x["read"] == y["read"] and x["shows"] == y["shows"] and (x["part"] == y["part"]).all() and np.abs(x["words"].astype(float) - y["words"]).max() < 2e-3 and np.abs(x["whole"] - y["whole"]).max() < 1e-4 and np.abs(x["show"] - y["show"]).max(initial=0) < 2e-3, x["name"]
    print("add() makes the same index"); asks = sorted({*d["typed"], *(q for x in d["queries"].values() for q in [*x["typed"], *(w for _, w in asked(x))])}); asks += [f"{x}{y}" for x, y in (("奶蛙", ""), ("奶蛙", "睡觉"), ("累成狗", ""), ("", " "), ("", "😭"), ("打", "篮球"), ("不想", "上班"), ("\u200b", ""), ("ＳＡＤ", ""), ("沒帶傘", ""), ("奶蛙的图片", ""))]
    ask = sorted({m for m in (T.meaning(q)[0] for q in asks) if m}, key=len); assert all(T.meaning(q)[0] == S.meaning(q)[0] and T.meaning(q)[2] == S.meaning(q)[2] for q in asks); v = {q: x for k in range(0, len(ask), 128) for q, x in zip(ask[k:k + 128], T.read(ask[k:k + 128]))}      # the large network answers once, for both
    T.read, S.read = lambda ask: [v[q] for q in ask], lambda ask: [(v[q][0][0].numpy(), v[q][1][0].numpy()) for q in ask]
    for bare in (False, True):
        if bare:
            for s in (T, S): s.items = [dict(x, shows=None, show=x["show"][:0]) if i % 2 else x for i, x in enumerate(s.items)]; s.ready()
        off = 0
        for q in asks:
            x, y = T.find(q, 739), S.find(q, 739)
            if [(e["name"], e["part"]) for e in x] != [(e["name"], e["part"]) for e in y]:
                close = len(x) == len(y) and {e["name"] for e in x} == {e["name"] for e in y} and all(abs(e["score"] - f["score"]) < .011 for e, f in zip(x, y)); off += 1
                if not close: sys.exit(f"other results for {q!r}: {[(e['name'], e['score'], e['part']) for e in x][:5]} {[(e['name'], e['score'], e['part']) for e in y][:5]}")
        print(f"{len(asks)} searches{', half of the pictures without a list' if bare else ''}: the same pictures in the same order, but for {off} where two pictures have the same score", flush=True)
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("do", choices=["all", "bank", "learn", "finish", "score", "same"]); p.add_argument("--for", dest="which", choices=list(KEPT), default="val"); p.add_argument("--name"); p.add_argument("--teacher", type=Path); p.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu"); p.add_argument("--minutes", type=float)
    p.add_argument("--chunks", type=int, default=100, help="parts of the bank"); p.add_argument("--steps", type=int, default=6000); p.add_argument("--lr", type=float, default=1.5e-3); p.add_argument("--narrow", type=int, default=128, help="numbers per word in the table"); p.add_argument("--wide", type=int, default=256); p.add_argument("--layers", type=int, default=2); p.add_argument("--bits", type=int, default=8)
    p.add_argument("--words", type=float, default=4.); p.add_argument("--whole", type=float, default=4.); p.add_argument("--order", type=float, default=.5); p.add_argument("--size", type=float, default=.5); p.add_argument("--show", type=int, default=100)
    a = p.parse_args(); start = time.time(); a.name = a.name or a.which; a.folder = RUNS / a.name; a.folder.mkdir(parents=True, exist_ok=True); a.teacher = a.teacher or (ROOT / "model" / "search.pt" if a.which == "use" or a.do == "same" else ROOT / "runs" / "student" / "teachers" / "search.pt")
    if not a.teacher.exists(): sys.exit(f"no large model at {a.teacher}")
    if a.device == "mps": torch.mps.set_per_process_memory_fraction(.4)
    a.end = start + 60 * a.minutes if a.minutes else math.inf
    for step in ([bank, learn, finish] + [score] * (a.which == "val") if a.do == "all" else [globals()[a.do]]):
        if a.do == "all":
            print(f"--- {step.__name__}", flush=True)
            if step is finish and out_file(a).exists() and out_file(a).stat().st_mtime > (a.folder / "state.pt").stat().st_mtime: print(f"{out_file(a)} is there already"); continue
            if time.time() > a.end: print("time is over: run it again to go on"); sys.exit(75)
        if not step(a): sys.exit(75)
