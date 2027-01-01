"""Makes the second, larger network of the look student (second.onnx and second.npz): student_look.py asks it about the tags and the collection of every picture. It is SigLIP 2's picture half with the tuned layers of the teachers for tags and for collections, stored and calculated in 8 bits.

usage: train_student_second.py make OUT.onnx [--teachers model] [--rank 64] [--only titles]       writes OUT.onnx and OUT.npz beside it. No training: 3 minutes on the processor, about 2 GB of memory. The installed file is made like this
       train_student_second.py folds collections|tags [--minutes 19]     teachers that have not learned from one fifth of the pictures each, to be judged on it (GPU, 3 minutes)
       train_student_second.py honest [--minutes 28]      the same for the small network: for every fifth a student that copies only such teachers (GPU, 30 minutes). Needs `train_student_look.py all --for test --name NAME --merge 9` first
       train_student_second.py work [--minutes 28]        the second network as it is at work, made once for every fold from those teachers and asked about the pictures of that fold, with the boxes of the student's detector (processor, 20 minutes)
       train_student_second.py rules FOLDER               how both answers are joined, and all limits: from the three steps before, written into look.npz and second.npz of FOLDER (where both networks are)
In this order: folds collections, honest, work, make FOLDER/second.onnx, look.onnx and look.npz of `train_student_look.py all --for use` copied to FOLDER, rules FOLDER, and the four files copied to model/student.

--teachers  folder with tags.pt and collections.pt: model for use, runs/student/teachers for the test
--rank      the tuned layers are kept as SigLIP's own last layers plus a small correction of this rank; 0 keeps them whole (50 MB more)
--only      titles: leave out the tags (5 MB less)
--minutes   stops in time and ends with code 75; the same command goes on. It ends with 0 when all is done. One piece of work has to fit in: at least 3 for folds, 10 for honest and 6 for work, otherwise it never gets on
Everything between is kept in runs/student/look/second_look (or NAIWA_SECOND). Nothing of the split "test" is learned from, scored or kept.

In: x, (views, 3, 224, 224) whole numbers. View 1 is the whole picture, view 2 the part with 奶蛙; more may follow (parts of the picture, for names).
Out: vectors (views, 768), SigLIP's own; tags and titles (1, n), what speaks for each before the sigmoid, without the hints of the descriptions. Those are in second.npz: hint_text, hint_owner, hint_mean, hint_std for both, added by numpy.
How: every weight is a whole number from -63 to 63 with one size for each result, the input of each layer is rounded to 8 bits after every place of the picture was brought to the same largest number. Before that the channels are evened out (as in SmoothQuant), so that a few loud ones do not spoil the rest; this changes nothing in the exact network.
Needs PyTorch and the download of SigLIP 2; the finished files need neither."""
import argparse, copy, glob, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "scripts")); os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(os.environ.get("NAIWA_SECOND", ROOT / "runs/student/look/second_look")); LOOK = ROOT / "runs/student/look"; TEST = ROOT / "runs/student/teachers"; DATA = ROOT / "dataset_v15"      # TEST: the teachers that have not learned from the split "test"
SHARED = 8          # so many layers are the same for everybody
SEVEN = "early.[0-3].[qkv].main.w"          # these tables are stored in 7 bits (see student_eight.py): the file stays below 100 MiB
TOP = 63            # largest weight. Up to 63 they are stored with a sign: that is quicker, and cannot overflow on Intel processors without VNNI. 127 is a little more exact
LOUD = 16           # see Shared
EACH = 'all'        # which layers bring every place to the same largest number first. 'gelu': only those behind a GELU, a tenth quicker and a third less exact
FLOOR = 0., .7      # evening out: channels that were quiet in the examples count as loud as this share of all channels is at most; 1: no evening out. The second number is for the results of a GELU, where a channel can be silent in all examples and loud in the next picture


def read(f): return json.loads(Path(f).read_text())
def say(*a): print(*a, flush=True)
def device(): return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
def keep(f, x): f.parent.mkdir(parents=True, exist_ok=True); t = f.with_name(f.name + ".part"); torch.save(x, t); t.replace(f)
def stop(): say("time is up; the same command goes on"); sys.exit(75)


# ---------------------------------------------------------------- the exact network

class Block(nn.Module):
    """A layer of SigLIP."""
    def __init__(self, s, p):
        super().__init__(); g = lambda n: line(s, p + n); self.norm1, self.norm2 = norm(s, p + "layer_norm1"), norm(s, p + "layer_norm2")
        self.q, self.k, self.v, self.o, self.fc1, self.fc2 = g("self_attn.q_proj"), g("self_attn.k_proj"), g("self_attn.v_proj"), g("self_attn.out_proj"), g("mlp.fc1"), g("mlp.fc2")

    def forward(self, x): x = x + self.o(attend(*(f(y) for y in [self.norm1(x)] for f in (self.q, self.k, self.v)))); return x + self.fc2(F.gelu(self.fc1(self.norm2(x)), approximate="tanh"))


def attend(q, k, v, d=64):
    q, k, v = (t.reshape(t.shape[0], t.shape[1], 12, d).transpose(1, 2) for t in (q, k, v)); a = (q @ k.transpose(-1, -2) / d ** .5).softmax(-1); y = (a @ v).transpose(1, 2); return y.reshape(y.shape[0], y.shape[1], 768)


def line(s, p): w = s[p + ".weight"].float(); m = nn.Linear(w.shape[1], w.shape[0]); m.weight.data, m.bias.data = w.clone(), s[p + ".bias"].float().clone(); return m
def norm(s, p): m = nn.LayerNorm(768, 1e-6); m.weight.data, m.bias.data = s[p + ".weight"].float().clone(), s[p + ".bias"].float().clone(); return m


class Pool(nn.Module):
    """SigLIP's overall vector: one question asked to all places."""
    def __init__(self, s, p):
        super().__init__(); w, b = s[p + "attention.in_proj_weight"], s[p + "attention.in_proj_bias"]; part = lambda i: line({"a.weight": w[768 * i:768 * (i + 1)], "a.bias": b[768 * i:768 * (i + 1)]}, "a")
        self.q = nn.Parameter(part(0)(s[p + "probe"].float()).detach()); self.k, self.v, self.o = part(1), part(2), line(s, p + "attention.out_proj"); self.norm, self.fc1, self.fc2 = norm(s, p + "layernorm"), line(s, p + "mlp.fc1"), line(s, p + "mlp.fc2")

    def forward(self, x): y = self.o(attend(self.q.expand(x.shape[0], -1, -1), self.k(x), self.v(x))); return (y + self.fc2(F.gelu(self.fc1(self.norm(y)), approximate="tanh")))[:, 0]


class End(nn.Module):
    """Four layers, the last norm and the overall vector. The unchanged half and each tuned one have this shape."""
    def __init__(self, s, layers, post, pool): super().__init__(); self.layers = nn.ModuleList(Block(s, f"{p}.") for p in layers); self.post, self.pool = norm(s, post), Pool(s, pool)
    def forward(self, h):
        for l in self.layers: h = l(h)
        h = self.post(h); return torch.cat([F.normalize(self.pool(h), dim=1), F.normalize(h.mean(1), dim=1)], 1)


class Tuned(End):
    """What a teacher adds: its four tuned layers and its straight line on the unchanged vectors."""
    def __init__(self, s):
        t = {k: v.float() for k, v in s["top"].items()}; super().__init__(t, [f"layers.{i}" for i in range(4)], "post", "pool."); self.out = line(t, "out"); self.line = nn.Linear(3072, len(s["words"])); std = s["std"].float()
        self.line.weight.data = (s["weight"].float() / std[:, None]).T.contiguous().clone(); self.line.bias.data = s["bias"].float() - self.line.weight.data @ s["mean"].float(); self.mix = s["mix"]

    def forward(self, h, f): return (1 - self.mix) * self.out(8 * super().forward(h).reshape(-1, 3072)) + self.mix * self.line(f.reshape(-1, 3072))


def vision():
    """The weights of SigLIP's picture half. Nothing else is read, so this needs only 1 GB."""
    from safetensors import safe_open
    f = next(iter(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--siglip2-base-patch16-224/snapshots/75de2d55*/model.safetensors"))))
    with safe_open(f, "pt") as s: return {k[13:]: s.get_tensor(k) for k in s.keys() if k.startswith("vision_model.")}


class Second(nn.Module):
    """The exact network: SigLIP, and the tuned layers of both teachers."""
    def __init__(self, tags=None, titles=None, s=None):
        super().__init__(); s = s or vision(); self.patch = nn.Conv2d(3, 768, 16, 16); self.patch.weight.data, self.patch.bias.data = s["embeddings.patch_embedding.weight"].clone(), s["embeddings.patch_embedding.bias"].clone(); self.pos = nn.Parameter(s["embeddings.position_embedding.weight"][None].clone())
        self.early = nn.ModuleList(Block(s, f"encoder.layers.{i}.") for i in range(SHARED)); self.end = End(s, [f"encoder.layers.{i}" for i in range(SHARED, 12)], "post_layernorm", "head."); self.tags, self.titles = Tuned(tags) if tags else None, Tuned(titles) if titles else None

    def start(self, x):
        h = self.patch(x.float() / 127.5 - 1).flatten(2).transpose(1, 2) + self.pos
        for l in self.early: h = l(h)
        return h

    @staticmethod
    def merged(h): return h.reshape(-1, 7, 2, 7, 2, 768).mean((2, 4)).reshape(-1, 49, 768)

    def forward(self, x):
        h = self.start(x); f = self.end(h); two = self.merged(h[:2]); return (f[:, :768], *(m(two, f[:2]) for m in (self.tags, self.titles) if m is not None))


# ---------------------------------------------------------------- the tuned layers as small corrections

def lines(end): return {n: m for n, m in end.named_modules() if isinstance(m, nn.Linear) and not n in ("out", "line")}


@torch.no_grad()
def corrections(base, tuned, mid, rank, calm=1e-3):
    """{name: (A, B, bias)}: tuned(x) = base(x) + B A x + bias. The change is cut to `rank` where it matters least for the inputs that really occur (mid: pictures, 2, 49, 768)."""
    C = {}; hooks = []
    def note(n):
        def f(m, i): x = i[0].reshape(-1, i[0].shape[-1]).double(); C[n] = C.get(n, 0) + x.T @ x
        return f
    own, new = lines(base), lines(tuned); hooks = [m.register_forward_pre_hook(note(n)) for n, m in new.items()]
    for h in mid.split(32): End.forward(tuned, h.flatten(0, 1).float())
    [h.remove() for h in hooks]; out = {}
    for n, m in new.items():
        D = (m.weight - own[n].weight).double(); c = C[n] / C[n].diagonal().mean(); e, V = torch.linalg.eigh(c + calm * torch.eye(len(c), dtype=c.dtype)); root, back = (V * e.clamp(min=1e-9) ** p @ V.T for p in (.5, -.5)); U, S, W = torch.linalg.svd(D @ root, full_matrices=False); s = S[:rank] ** .5
        A, B = s[:, None] * (W[:rank] @ back), U[:, :rank] * s; k = (A.norm() / B.norm()) ** .5; out[n] = (A / k).float(), (B * k).float(), (m.bias - own[n].bias).float()
    return out


def clean_middles(count=300, parts=("train",)):
    """What SigLIP's 8th layer says about clean training pictures (kept by the student's training)."""
    out = []; d = LOOK / "pairs"
    for p in parts: r = json.load(open(d / f"{p}.json")); at = np.cumsum([0] + [q[5] for q in r])[:-1]; m = np.load(d / f"{p}_mid.npy", mmap_mode="r"); i = [at[j] for j, q in enumerate(r) if q[1] == "naiwa"]; i = i[::max(1, len(i) // count)]; out.append(torch.from_numpy(np.stack([m[j] for j in i])))
    return torch.cat(out)


# ---------------------------------------------------------------- the network in 8 bits

class Sum(torch.autograd.Function):
    """onnxruntime's MatMulInteger, with a range for the input that is new for every layer and picture. each: every place of the picture is brought to the same largest number first, so that a single loud place does not make all others coarse."""
    @staticmethod
    def forward(ctx, x, w, size, b, each):
        r = x.abs().amax(-1, keepdim=True).clamp(min=1e-9) if each else torch.ones(()); x = x / r; lo, hi = x.min().clamp(max=0), x.max().clamp(min=0); s = ((hi - lo) / 255).clamp(min=1e-12); z = (-lo / s).round().clamp(0, 255); return ((x / s + z).round().clamp(0, 255) - z) @ (w.float() - 128 if w.dtype == torch.uint8 else w.float()) * (s * size) * r + b
    @staticmethod
    def symbolic(g, x, w, size, b, each):
        c = lambda v: g.op("Constant", value_t=torch.as_tensor(v)); r = g.op("Max", g.op("ReduceMax", g.op("Abs", x), axes_i=[-1], keepdims_i=1), c(1e-9)) if each else None; q, s, z = g.op("DynamicQuantizeLinear", g.op("Div", x, r) if each else x, outputs=3); y = g.op("Cast", g.op("MatMulInteger", q, w, z, *([c(np.uint8(128))] if TOP > 63 else [])), to_i=1)
        y = g.op("Mul", y, g.op("Mul", s, size)); y = g.op("Add", g.op("Mul", y, r) if each else y, b); t = x.type().sizes(); return y.setType(x.type().with_sizes([*t[:-1], w.type().sizes()[1]]) if t else x.type())


class Int(nn.Module):
    def __init__(self, w, b=None, each=False): super().__init__(); self.each = each; w = w.detach().float(); s = w.abs().amax(1).clamp(min=1e-9) / TOP; w = (w / s[:, None]).round().clamp(-TOP, TOP); self.register_buffer("w", ((w + 128).to(torch.uint8) if TOP > 63 else w.to(torch.int8)).T.contiguous()); self.register_buffer("size", s); self.register_buffer("b", torch.zeros(len(w)) if b is None else b.detach().float().clone())
    def forward(self, x): return Sum.apply(x, self.w, self.size, self.b, self.each)


class Shared(nn.Module):
    """One layer of SigLIP for everything that goes through it at once: the unchanged places, and those of each tuned part, which get their correction. xs: [(views, places, d), (2, places, d), ...]"""
    def __init__(self, m, fixes=(), even=None, loud=None):
        """even: how much smaller each input channel comes in; the layer before has seen to it. With loud (the largest number in each input channel) this layer does it itself, and the LOUD loudest channels are calculated apart, in 32 bits: after a GELU single channels are a hundred times as large as all others."""
        super().__init__(); e = torch.ones(m.weight.shape[1]) if even is None else even; W = [m.weight, *(A for A, _, _ in fixes)]
        if loud is None: self.few = None
        else:
            i = loud.argsort(descending=True)[:LOUD].sort().values; less = 1 / e; less[i] = 0; self.register_buffer("less", less); self.register_buffer("few", i); self.register_buffer("few_w", m.weight[:, i].T.contiguous().clone()); W = [w.clone() for w in W]; W[0][:, i] = 0; self.few_a = nn.ParameterList(nn.Parameter(A[:, i].T.contiguous().clone(), requires_grad=False) for A, _, _ in fixes)
            for w in W[1:]: w[:, i] = 0
        each = EACH == 'all' or EACH == 'gelu' and loud is not None; self.main = Int(W[0] * e, m.bias, each); self.a = nn.ModuleList(Int(A * e, None, each) for A in W[1:]); self.b = nn.ModuleList(Int(B, b, EACH == 'all') for _, B, b in fixes)

    def forward(self, xs):
        few = [x.index_select(-1, self.few) for x in xs] if self.few is not None else None
        if few: xs = [x * self.less for x in xs]
        if len(xs) == 1: y = self.main(xs[0]); return [y + few[0] @ self.few_w if few else y]
        d = xs[0].shape[-1]; n = [x.shape[0] * x.shape[1] for x in xs]; y = self.main(torch.cat([x.reshape(1, -1, d) for x in xs], 1))
        if few: y = y + torch.cat([x.reshape(1, -1, x.shape[-1]) for x in few], 1) @ self.few_w
        e = y.shape[-1]; tail = sum(n[1:]); out = [y[:, :-tail].reshape(xs[0].shape[0], xs[0].shape[1], e)]; at = -tail
        for k, x in enumerate(xs[1:]):
            z = y[:, at:] if at + n[k + 1] == 0 else y[:, at:at + n[k + 1]]; z = z.reshape(x.shape[0], x.shape[1], e); at += n[k + 1]
            if len(self.a): a = self.a[k](x); z = z + self.b[k](a + few[k + 1] @ self.few_a[k] if few else a)
            out.append(z)
        return out


class Own(nn.Module):
    """The same without sharing: every part has its own weights."""
    def __init__(self, ms, even=None, loud=None): super().__init__(); self.all = nn.ModuleList(Shared(m, (), even, loud) for m in ms)
    def forward(self, xs): return [m([x])[0] for m, x in zip(self.all, xs)]


def scaled(m, e): m = copy.deepcopy(m); m.weight.data /= e; m.bias.data /= e; return m             # a norm whose results are smaller by e
def rows(m, e): m = copy.deepcopy(m); m.weight.data /= e[:, None]; m.bias.data /= e; return m      # the same for a layer


class Layer(nn.Module):
    """A layer of the unchanged network (ms[0]) and of the tuned ones. loud: the largest number in each input channel of its six matrices."""
    def __init__(self, ms, loud, fixes, how):
        super().__init__(); w = lambda *k: torch.stack([getattr(m, q).weight.abs().amax(0) for m in ms for q in k]).amax(0); even = {}; norms = {}
        for name, k in (("in", "qkv"), ("o", "o"), ("fc1", ("fc1",)), ("fc2", ("fc2",))): x = loud["q" if name == "in" else name]; x = x.maximum(x.quantile(FLOOR[name == "fc2"])).clamp(min=1e-5); e = x ** how / w(*k).clamp(min=1e-5) ** (1 - how) if FLOOR[name == "fc2"] < 1 else torch.ones(len(x)); even[name] = e / e.log().mean().exp()
        self.norm1, self.norm2 = nn.ModuleList(scaled(m.norm1, even["in"]) for m in ms), nn.ModuleList(scaled(m.norm2, even["fc1"]) for m in ms)
        def make(k, e, loud=None, out=None):
            own = [getattr(m, k) for m in ms]; f = fixes and [x[k] for x in fixes]
            if out is not None: own = [rows(m, out) for m in own]; f = f and [(A, B / out[:, None], b / out) for A, B, b in f]
            return Shared(own[0], f or (), e, loud) if f or len(ms) == 1 else Own(own, e, loud)
        self.q, self.k, self.v, self.o, self.fc1, self.fc2 = make("q", even["in"]), make("k", even["in"]), make("v", even["in"], out=even["o"]), make("o", even["o"]), make("fc1", even["fc1"]), make("fc2", even["fc2"], loud["fc2"])

    def forward(self, xs):
        y = [n(x) for n, x in zip(self.norm1, xs)]; xs = [x + z for x, z in zip(xs, self.o([attend(*t) for t in zip(self.q(y), self.k(y), self.v(y))]))]
        return [x + z for x, z in zip(xs, self.fc2([F.gelu(z, approximate="tanh") for z in self.fc1([n(x) for n, x in zip(self.norm2, xs)])]))]


class Small(nn.Module):
    def __init__(self, net, views, mid, rank=64, how=.5):
        """views: example views (n, 3, 224, 224), mid: merged middles of example pictures (n, 2, 49, 768); both from pictures the teachers learned from."""
        super().__init__(); self.patch, self.pos = net.patch, net.pos; tuned = [t for t in (net.tags, net.titles) if t is not None]; ends = [net.end, *tuned]; loud = listen(net, ends, views, mid)
        fixes = [corrections(net.end, t, mid, rank, 30.) for t in tuned] if rank and tuned else []; g = lambda p: [{k[len(p):]: v for k, v in f.items() if k.startswith(p)} for f in fixes]
        self.early = nn.ModuleList(Layer([b], loud[b], [], how) for b in net.early); self.late = nn.ModuleList(Layer([e.layers[i] for e in ends], {k: torch.stack([loud[e.layers[i]][k] for e in ends]).amax(0) for k in loud[net.end.layers[i]]}, g(f"layers.{i}."), how) for i in range(4))
        self.post = nn.ModuleList(e.post for e in ends); pools = [e.pool for e in ends]; f = g("pool."); self.ask = nn.ParameterList(p.q for p in pools); self.norm = nn.ModuleList(p.norm for p in pools); make = lambda k: Shared(getattr(pools[0], k), [x[k] for x in f]) if f or len(pools) == 1 else Own([getattr(p, k) for p in pools]); self.k, self.v, self.o, self.fc1, self.fc2 = (make(k) for k in ("k", "v", "o", "fc1", "fc2"))
        self.out, self.line = nn.ModuleList(t.out for t in tuned), nn.ModuleList(t.line for t in tuned); self.mix = tuned[0].mix if tuned else 0.

    def forward(self, x):
        h = [self.patch(x.float() / 127.5 - 1).flatten(2).transpose(1, 2) + self.pos]
        for l in self.early: h = l(h)
        f = self.tail(h + [Second.merged(h[0][:2])] * len(self.out)); pair = f[0][:2].reshape(1, 3072)
        return (f[0][:, :768], *((1 - self.mix) * o(8 * a.reshape(1, 3072)) + self.mix * l(pair) for a, o, l in zip(f[1:], self.out, self.line)))

    def tail(self, xs):
        """The last four layers and the overall vectors, for the unchanged part and the tuned ones."""
        for l in self.late: xs = l(xs)
        xs = [n(x) for n, x in zip(self.post, xs)]; y = self.o([attend(q.expand(b.shape[0], -1, -1), b, c) for q, b, c in zip(self.ask, self.k(xs), self.v(xs))]); y = [a + b for a, b in zip(y, self.fc2([F.gelu(z, approximate="tanh") for z in self.fc1([n(a) for n, a in zip(self.norm, y)])]))]
        return [torch.cat([F.normalize(a[:, 0], dim=1), F.normalize(x.mean(1), dim=1)], 1) for a, x in zip(y, xs)]


@torch.no_grad()
def listen(net, ends, views, mid):
    """The largest number in every input channel of every matrix, for the example pictures."""
    loud, hooks = {}, []
    for b in [*net.early, *(l for e in ends for l in e.layers)]:
        loud[b] = {}
        for k in ("q", "o", "fc1", "fc2"): hooks.append(getattr(b, k).register_forward_pre_hook(lambda m, i, b=b, k=k: loud[b].__setitem__(k, torch.maximum(loud[b].get(k, torch.zeros(())), i[0].abs().flatten(0, -2).amax(0)))))
    for x in views.split(8): net.end(net.start(x))
    for e in ends[1:]:
        for h in mid[:64].split(16): End.forward(e, h.flatten(0, 1).float())
    [h.remove() for h in hooks]; return loud


def examples(count=24):
    """Views of training pictures, clean and distorted, and middles."""
    d = LOOK / "pairs"; r = json.loads((d / "train.json").read_text()); first = np.cumsum([0] + [q[5] for q in r]); i = [j for j, q in enumerate(r) if q[1] == "naiwa" and q[5] > 2]; i = i[::len(i) // count][:count]; x = np.load(d / "train_x.npy", mmap_mode="r")
    return torch.from_numpy(np.concatenate([x[first[j] + (2 if n % 3 == 0 else 0)] for n, j in enumerate(i)])), clean_middles(300)


@torch.no_grad()
def level(m, tuned, mid):
    """The cut corrections make the tuned layers' answers a little smaller. A slope and an offset for each answer, fitted on the examples, put that right."""
    many = [[] for _ in tuned]
    for h in mid.split(16):
        xs = [h[:1].float().flatten(0, 1).repeat(1, 4, 1)] + [h.flatten(0, 1).float()] * len(tuned)          # the unchanged part is not needed here: anything of the right shape
        for a, f in zip(many, m.tail(xs)[1:]): a.append(8 * f.reshape(-1, 3072))
    for i, t in enumerate(tuned):
        a = m.out[i](torch.cat(many[i])); b = torch.cat([t.out(8 * End.forward(t, h.flatten(0, 1).float()).reshape(-1, 3072)) for h in mid.split(16)]); k = ((a - a.mean(0)) * (b - b.mean(0))).sum(0) / (a - a.mean(0)).square().sum(0); c = b.mean(0) - k * a.mean(0); print(f"answers of the tuned layers: slope {float(k.min()):.3f} to {float(k.max()):.3f}, offset {float(c.min()):.3f} to {float(c.max()):.3f}, middle error {float((a - b).square().mean() ** .5):.3f} -> {float((k * a + c - b).square().mean() ** .5):.3f}")
        m.out[i] = copy.deepcopy(m.out[i]); m.out[i].weight.data = m.out[i].weight * k[:, None]; m.out[i].bias.data = m.out[i].bias * k + c


@torch.no_grad()
def make(a):
    from student_eight import slim
    from student_export import export
    torch.set_num_threads(3); torch.manual_seed(0); out, teachers, rank, only = a.out, a.teachers, a.rank, a.only; out.parent.mkdir(parents=True, exist_ok=True); s = {k: torch.load(Path(teachers) / f"{f}.pt", map_location="cpu", weights_only=True) for k, f in (("tags", "tags"), ("titles", "collections")) if only in (None, k)}; net = Second(s.get("tags"), s.get("titles")).eval(); views, mid = examples(); m = Small(net, views, mid, rank).eval(); tuned = [t for t in (net.tags, net.titles) if t is not None]; del net
    if rank: level(m, tuned, mid)
    export(m, (torch.randint(0, 255, (4, 3, 224, 224), dtype=torch.uint8),), out, ("x",), ("vectors", *s), {"x": {0: "n"}, "vectors": {0: "n"}}, 16)
    b = out.read_bytes(); n, note = slim(b, [SEVEN]); out.write_bytes(n); print(f"made smaller: {len(b):,} -> {len(n):,} bytes, {note}")
    keep = {f"{k}_{n}": v[n].numpy().astype(np.float16 if n == "hint_text" else v[n].numpy().dtype) for k, v in s.items() for n in ("hint_text", "hint_owner", "hint_mean", "hint_std")}; np.savez(out.with_suffix(".npz"), **{f"{k}_words": np.array(v["words"]) for k, v in s.items()}, **{f"{k}_weight": v.get("hint", 1.) for k, v in s.items()}, **keep)


# ---------------------------------------------------------------- honest answers of both networks

def halves(model, d, i, dev):
    """What the tuned half and the unchanged half of a teacher say about the pictures i."""
    top, (W, b, mean, std) = model; i = torch.tensor(i)
    with torch.no_grad(): return torch.cat([top(d["mid"][0, k].to(dev).float()).cpu() for k in i.split(64)]), (d["flat"][0][i] - mean) / std @ W + b


def folds(a):
    """The cross-validation of the teachers once more, on the same folds, but everything is kept that a joint answer needs: what both halves say about each picture, by a teacher that had not learned from it."""
    import train_collections as tc, train_tags as tt
    from tag import hint_scores, siglip
    what, meta, dev = a.what, read(DATA / "meta.json"), device(); end = time.time() + 60 * a.minutes; out = HERE / "cv"; teacher = torch.load(TEST / f"{what}.pt", map_location="cpu", weights_only=True); words = teacher["words"]; labels = read(ROOT / ("data/site_tags.json" if what == "tags" else "data/site_collections.json")); names = list(labels)
    key = {meta[n]["group"]: n for n in names}; files = [n for n, m in meta.items() if m["group"] in key and m["kind"].startswith("naiwa")]; owner = np.array([key[meta[n]["group"]] for n in files]); row = np.array([files.index(n) for n in names]); at = {n: i for i, n in enumerate(names)}; known = np.array([meta[n]["split"] != "test" for n in names]); k_ = torch.tensor(known)
    if what == "tags": Y = torch.tensor([[float(w in labels[o]) for w in words] for o in owner])
    else: J = torch.tensor([[[1. if v[0] == t else .5 if t in v else 0. for t in words] for v in labels[n]] for n in names]); Y = J.mean(1)[[at[o] for o in owner]]
    mine = np.array([meta[o]["split"] != "test" for o in owner]); d = torch.load(ROOT / "runs/student/cache" / ("siglip_views.pt" if what == "tags" else "siglip_views_c.pt"), mmap=True); assert d["mid"].shape[1] == len(files); d = dict(mid=d["mid"], flat=d["flat"].clone(), parts=d["parts"].clone())
    groups = np.random.default_rng(0).permutation(sorted(set(owner[mine])) if what == "tags" else [n for n, k in zip(names, known) if k]); fold = {n: i % tt.FOLDS for i, n in enumerate(groups)}; f = np.array([fold.get(n, -1) for n in names]); fo = f[[at[o] for o in owner]]; store = out / f"{what}.pt"; vision = siglip().vision_model.to(dev); say(f"{what}: {len(files)} pictures, {known.sum()} labelled ones of train and val")
    got = torch.load(store, weights_only=False) if store.exists() else dict(names=[n for n, k in zip(names, known) if k], words=words, fold=f[known], split=np.array([meta[n]["split"] for n, k in zip(names, known) if k]), top=torch.zeros(len(names), len(words)), plain=torch.zeros(len(names), len(words)), done=[], tile=d["parts"][k_].half(), hint=hint_scores(d["parts"][k_], teacher))
    for k in range(tt.FOLDS):
        if k in got["done"]: continue
        if time.time() > end - 60: stop()
        i = np.where(f == k)[0]; m = tt.learn(vision, d, Y, owner, mine & (fo != k), dev, 14); got["top"][i], got["plain"][i] = halves(m, d, row[i], dev); keep(out / f"{what}_{k}.pt", dict(top={n: v.half().cpu().contiguous().clone() for n, v in m[0].state_dict().items()}, line=m[1])); got["done"].append(k); keep(store, got); del m; say(f"  {k} ready")
        if dev == "mps": torch.mps.empty_cache()
    z = .5 * got["top"][k_] + .5 * got["plain"][k_] + (1. if what == "tags" else tc.HINT) * got["hint"]
    if what == "collections": ok = (J[k_].amax(1) > 0)[torch.arange(int(known.sum())), z.argmax(1)]; say(f"cross-validation: title right for {ok.float().mean():.3f}"); return
    P = z.sigmoid(); y = Y[row[known]]; cross = torch.zeros(P.shape, dtype=torch.bool); half = got["fold"] % 2 == 0
    for h in (half, ~half): cross[h] = tt.given(P[h], tt.limits(P[~h], y[~h], .96))
    y = y > 0; say(f"cross-validation: {float((cross & y).sum() / cross.sum()):.1%} of the given tags right, {float((cross & y).sum() / y.sum()):.1%} found")


def honest(a):
    """Honest answers of the small network. Its own cross-validation (in train_student_look.py) is too good: it copied the finished teachers, and these have learned the labels of the very pictures it is judged on.
    Here every fold has its own teachers, which have not learned from the fold either, and its own student that copies only them. What stays: stage 1 has practised SigLIP's answers (no labels) on the train pictures, so only the val pictures are really new for it.
    The folds are those of the teacher for collections; the teacher for tags is trained once more on them."""
    import train_student_look as T, train_tags as tt
    from tag import Top, siglip
    end = time.time() + 60 * a.minutes; dev = T.dev; out = HERE / "honest"; work = out / "work"; work.mkdir(parents=True, exist_ok=True); C = torch.load(HERE / "cv/collections.pt", weights_only=False); FOLD = dict(zip(C["names"], C["fold"].tolist())); meta = read(DATA / "meta.json"); late = lambda s: time.time() + s > end and stop()
    # the teachers for tags on the folds of the one for collections
    s = torch.load(TEST / "tags.pt", map_location="cpu", weights_only=True); labels = read(ROOT / "data/site_tags.json"); names = list(labels); key = {meta[n]["group"]: n for n in names}; files = [n for n, m in meta.items() if m["group"] in key and m["kind"].startswith("naiwa")]; owner = np.array([key[meta[n]["group"]] for n in files]); row = np.array([files.index(n) for n in names])
    if not all((out / f"teacher_tags_{k}.pt").exists() for k in range(tt.FOLDS)):
        Y = torch.tensor([[float(w in labels[o]) for w in s["words"]] for o in owner]); mine = np.array([meta[o]["split"] != "test" for o in owner]); d = torch.load(ROOT / "runs/student/cache/siglip_views.pt", mmap=True); d = dict(mid=d["mid"], flat=d["flat"].clone()); vision = siglip().vision_model.to(dev); fo, f = (np.array([FOLD.get(n, -1) for n in v]) for v in (owner, names))
        for k in range(tt.FOLDS):
            file = out / f"teacher_tags_{k}.pt"
            if file.exists(): continue
            late(40); i = np.where(f == k)[0]; m = tt.learn(vision, d, Y, owner, mine & (fo != k), dev, 14); p, q = halves(m, d, row[i], dev); keep(file, dict(top={n: v.half().cpu().contiguous().clone() for n, v in m[0].state_dict().items()}, line=m[1], names=[names[j] for j in i], tuned=p, plain=q)); say(f"teacher for tags without fold {k}")
        del vision, d
    # what the student learns from: the same pairs as in stage 2 of train_student_look.py --for test
    late(300); b = SimpleNamespace(name=a.name, out=a.look); parts = ["train", "val", "dream", "words"]; d = T.Pairs(parts); t = T.teach(d.parts, TEST, work, T.HOME / "test"); c = torch.load(TEST / "collections.pt", map_location="cpu", weights_only=True); base = T.place(b, "test") / "general.pt"; net = T.Look(); net.load_state_dict({k: v.float() for k, v in torch.load(base, map_location="cpu", weights_only=True).items()}); net = net.to(dev).eval()
    stamp = [d.n, *(round(f.stat().st_mtime) for f in (base, *(TEST / f"{x}.pt" for x in ("similar", "tags", "collections"))))]; h, G, _, _ = T.student_view(net, d, work, stamp); L = T.Lessons(d, t, h, G, s, c); fine = T.learnable(); near = T.left_out(); known = (L.row >= 0) & np.array([n not in near for n in L.names]); usable = (d.kind != "words") & np.array([p != "val" and fine(r[0]) for p, r in zip(d.of, d.pics)])[d.pic] & ~T.behind(d, fine)
    rows, M, more = T.more_pairs(b, "test", net, d, s, c, TEST, stamp); L.add(rows, M, more); where = (a.look.resolve().parent if a.look else T.HOME) / f"more_{a.name or 'first'}_test"
    # what the teachers of every fold say about all these pairs, next to the finished ones. Their hints know no labels and stay as they are
    file = out / "answers.pt"; got = torch.load(file, weights_only=True) if file.exists() else {}
    if "more" not in got:
        whole = siglip().vision_model; nets = {}
        def one(state, line, n): top = Top(whole, n); top.load_state_dict({k: v.float() for k, v in state.items()}); return T.half(top), tuple(v.float() for v in line)
        for kind, name, q in (("tags", "tags", s), ("titles", "collections", c)):
            nets[kind, "fin"] = one(q["top"], (q["weight"], q["bias"], q["mean"], q["std"]), len(q["words"]))
            for k in range(tt.FOLDS): v = torch.load(out / f"teacher_tags_{k}.pt" if kind == "tags" else HERE / f"cv/collections_{k}.pt", map_location="cpu", weights_only=False); nets[kind, k] = one(v["top"], v["line"], len(q["words"]))
        size = next(nets["tags", 0][0].parameters()).dtype
        @torch.no_grad()
        def say_all(m, f): m = m.to(dev, size); f = f.float().cpu().flatten(1); return {q: .5 * top(m).float().cpu() + .5 * ((f - mean) / std @ W + b_) for q, (top, (W, b_, mean, std)) in nets.items()}
        def join(rows): return {kind: torch.stack([torch.cat([r[kind, k] for r in rows]) for k in ["fin", *range(tt.FOLDS)]]).half() for kind in ("tags", "titles")}
        if "old" not in got:
            v = []
            for p in d.parts:
                m, f = (np.load(T.HOME / f"pairs/{p}_{x}.npy", mmap_mode="r") for x in ("mid", "flat")); v += [say_all(torch.from_numpy(np.array(m[i:i + 64])), torch.from_numpy(np.array(f[i:i + 64]))) for i in range(0, len(m), 64)]
            got["old"] = join(v); keep(file, got); say("asked the teachers about the old pairs")
        late(420); x = np.load(where / "more_x.npy", mmap_mode="r"); vision = T.half(whole); v = [say_all(*T.ask(vision, torch.from_numpy(np.array(x[i:i + 32])))) for i in range(0, len(x), 32)]; got["more"] = join(v); keep(file, got); say("asked the teachers about the pairs without labels"); del vision, whole, nets
    if dev == "mps": torch.mps.empty_cache()
    L.ready(); usable = np.concatenate([usable, np.ones(len(rows), bool)]); first = {d.pics[p][0]: int(np.searchsorted(d.pic, p)) for p in range(len(d.pics))}; clean = torch.from_numpy(d.clean); from_ = torch.tensor([first[r[1]] if r[0] == "fresh" else -1 for r in rows]); has = (from_ >= 0)[:, None]; before = {k: L.on[k].clone() for k in ("tags", "titles")}
    fold = np.array([FOLD.get(n, -1) for n in L.names]); fold[~known] = -1; at = np.where(known)[0]
    for k in range(tt.FOLDS):
        file = out / f"student_{k}.pt"
        if file.exists(): continue
        late(1.15 * .17 * a.steps)
        for kind in before:         # the finished teacher's answer, moved by what the fold's teacher says differently. A distorted picture gets the clean one's answer too, as in Lessons
            old, new = ((v[kind][k + 1].float() - v[kind][0].float()) for v in (got["old"], got["more"])); new = torch.where(has, (new + old[from_]) / 2, new); L.on[kind] = before[kind] + torch.cat([(old + old[clean]) / 2, new]).to(dev)
        ok = usable & L.without(np.where(fold == k)[0]); m = T.learn_tasks(net, L, ok, a.steps, f"without fold {k},", seed=1)
        with torch.no_grad(): v = [m.tasks(L.h[torch.from_numpy(i).to(dev)].float(), L.G[i].to(dev)) for i in np.array_split(L.row[at], max(1, len(at) // 64))]; e, p, z = (torch.cat([q[j].float().cpu() for q in v]) for j in range(3))
        keep(file, dict(names=[L.names[i] for i in at], mine=fold[at] == k, theme=e.half(), tags=p, titles=z, ok=int(ok.sum()))); say(f"student without fold {k} ready, learned from {int(ok.sum())} pairs")
    [(work / n).unlink(missing_ok=True) for n in ("h.npy", "view.pt")]


def work(a):
    """The second network as it is at work: 8 bits, tuned layers cut, the boxes of the student's detector. For every fold it is made from teachers that have not learned from the fold, and asked about the pictures of the fold. The small network adds its vectors of 13 parts (no labels in them). -> work/answers.npz"""
    from student_core import load, open_picture, run, tiles, views
    from student_detect import Checker
    end = time.time() + 60 * a.minutes; meta, out = read(DATA / "meta.json"), HERE / "work"; out.mkdir(parents=True, exist_ok=True); C = torch.load(HERE / "cv/collections.pt", weights_only=False); fold = dict(zip(C["names"], C["fold"].tolist())); names = torch.load(HERE / "honest/student_0.pt", weights_only=False)["names"]; f = np.array([fold[n] for n in names]); n_, m_ = (len(torch.load(TEST / f"{k}.pt", map_location="cpu", weights_only=True)["words"]) for k in ("tags", "collections"))
    got = dict(names=np.array(names), vectors=np.zeros((len(names), 2, 768), np.float32), parts=np.zeros((len(names), 13, 768), np.float32), tags=np.zeros((len(names), n_), np.float32), titles=np.zeros((len(names), m_), np.float32)); checker = Checker(); small = str(Path(a.look) / "look.onnx")
    for k in range(5):
        file, done = out / f"second_{k}.onnx", out / f"answers_{k}.npz"; i = np.where(f == k)[0]
        if not done.exists():
            if time.time() > end - 300: stop()
            if not file.exists():
                d = out / "teachers"; d.mkdir(exist_ok=True)
                for what, q in (("tags", HERE / f"honest/teacher_tags_{k}.pt"), ("collections", HERE / f"cv/collections_{k}.pt")): W, b, mean, std = (q := torch.load(q, map_location="cpu", weights_only=False))["line"]; torch.save({**torch.load(TEST / f"{what}.pt", map_location="cpu", weights_only=True), "top": q["top"], "weight": W, "bias": b, "mean": mean, "std": std}, d / f"{what}.pt")
                make(SimpleNamespace(out=out / "new.onnx", teachers=d, rank=64, only=None)); (out / "new.onnx").replace(file); [(d / f"{w}.pt").unlink() for w in ("tags", "collections")]
            s = load(str(file)); v = []
            for n in (names[j] for j in i): p = DATA / "images" / meta[n]["split"] / n; r = checker.check(p); im = open_picture(p, r["frame"]); x, y, z = s.run(None, {"x": views(im, r["boxes"])}); v.append((x, run(small, tiles(im, only=range(1, 14)))[0], y[0], z[0]))
            np.savez(done, **{q: np.stack([w[j] for w in v]) for j, q in enumerate(("vectors", "parts", "tags", "titles"))}); del s; say(f"fold {k} asked")
        with np.load(done) as q: [got[n].__setitem__(i, q[n]) for n in q.files]
    np.savez(out / "answers.npz", **got)


# ---------------------------------------------------------------- the rules

OWN, GOAL, ENOUGH, LEAST = .2, .96, .96, .93        # share of the small network in the joint answers; how often a tag must be right; how often a title called sure must be right (as for the teacher); LEAST: but never sure from less than this. With .87, where 96 of 100 are right, 21 of 100 answers between .87 and .93 were wrong, as many as among the unsure ones


def answers():
    """What both networks say about the labelled pictures of train and val (without near-copies of val or test), each by networks that had not learned from the picture: names, tags and titles of the labels, then the logits of the small and of the second network."""
    from tag import hint_scores
    tags, sorts = read(ROOT / "data/site_tags.json"), read(ROOT / "data/site_collections.json"); q = np.load(HERE / "work/answers.npz"); names = q["names"].tolist(); t, c = (torch.load(TEST / f"{k}.pt", map_location="cpu", weights_only=True) for k in ("tags", "collections")); two, parts = (torch.from_numpy(q[k]).float() for k in ("vectors", "parts"))
    Y = torch.tensor([[float(w in tags[n]) for w in t["words"]] for n in names]); J = torch.tensor([[[1. if v[0] == w else .5 if w in v else 0. for w in c["words"]] for v in sorts[n]] for n in names]); small = dict(tags=torch.zeros(Y.shape), titles=torch.zeros(len(names), len(c["words"]))); large = dict(tags=torch.from_numpy(q["tags"]) + hint_scores(torch.cat([two, parts], 1), t), titles=torch.from_numpy(q["titles"]) + c["hint"] * hint_scores(two, c)); done = np.zeros(len(names), bool)
    for k in range(5): s = torch.load(HERE / f"honest/student_{k}.pt", weights_only=False); assert s["names"] == names; m = s["mine"]; small["tags"][m], small["titles"][m] = s["tags"][m], s["titles"][m]; done |= m
    assert done.all(), "some pictures have no honest answer yet"; return names, t["words"], Y, J, small, large


def rules(a):
    """How to join both answers, and all limits. Every picture is asked twice: on 576 pictures the titles are right as often as with the teacher whatever share the small network has between .1 and .5; the small share is nearer to the teacher, and best for the tags.
    (Before, only pictures whose title the small network was unsure of were asked about: as many right titles, but fewer tags found, 53 instead of 56 of 100.)"""
    import train_tags as tt
    names, words, Y, J, small, large = answers(); fits = J.amax(1) > 0; right = lambda z: fits[torch.arange(len(names)), z.argmax(1)]
    def surely(z, goal):
        """The lowest limit from which on titles are right often enough."""
        q, i = z.sigmoid().amax(1).sort(); share = right(z)[i].float().flip(0).cumsum(0).flip(0) / torch.arange(len(q), 0, -1); fine = (share >= goal).nonzero(); return float(q[fine[0]]) if len(fine) else .999
    both = {k: OWN * small[k] + (1 - OWN) * large[k] for k in small}; own, joint = (tt.limits(s["tags"].sigmoid(), Y, GOAL) for s in (small, both)); alone, sure = max(LEAST, surely(small["titles"], .95)), max(LEAST, surely(both["titles"], ENOUGH))
    named = lambda l, these: np.array([dict(zip(words, l.numpy().tolist()))[str(w)] for w in these], np.float32)        # by name: the version for use has its tags in another order than the one for the test
    for file, new in ((a.folder / "look.npz", lambda s: dict(limits=named(own, s["words"]), sure=alone)), (a.folder / "second.npz", lambda s: dict(own=np.array([OWN, OWN]), limits=named(joint, s["tags_words"]), sure=sure))): s = {k: v for k, v in np.load(file).items() if k not in ("ask", "move")}; s.update(new(s)); part = file.with_name("new.npz"); np.savez(part, **s); part.replace(file)
    for n, z, l in (("small network alone", small, alone), ("both", both, sure)): u = z["titles"].sigmoid().amax(1) >= l; say(f"{n}: {float(right(z['titles']).float().mean()):.1%} of {len(names)} titles right; sure from {l:.3f}: {float(u.float().mean()):.0%} of the pictures, {float(right(z['titles'])[u].float().mean()):.1%} of them right")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); do = p.add_subparsers(dest="do", required=True)
    q = do.add_parser("make"); q.add_argument("out", type=Path); q.add_argument("--teachers", type=Path, default=ROOT / "model"); q.add_argument("--rank", type=int, default=64); q.add_argument("--only", choices=["titles"])
    q = do.add_parser("folds"); q.add_argument("what", choices=["collections", "tags"]); q.add_argument("--minutes", type=float, default=19)
    q = do.add_parser("honest"); q.add_argument("--minutes", type=float, default=28); q.add_argument("--name", default="second", help="the version of train_student_look.py"); q.add_argument("--look", type=lambda v: None if v == "none" else Path(v), default=LOOK / "stage2/final_test", help="its finished folder (--out), or none"); q.add_argument("--steps", type=int, default=1000)
    q = do.add_parser("work"); q.add_argument("--minutes", type=float, default=28); q.add_argument("--look", type=Path, default=LOOK / "stage2/final_test", help="the finished folder of the small network")
    q = do.add_parser("rules"); q.add_argument("folder", type=Path)
    a = p.parse_args(); globals()[a.do](a)
