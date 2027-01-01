"""The last step of the detector student, after train_student_detect.py: it calculates in 8 bits. Nearly the same answers, a fifth less time on slow cores, half of the file and 40 MB less memory.

usage (only the processor is used, and nothing else should run; the size of the pictures comes from model/student/detect.json):
  student_eight_detect.py make FILE.pt OUT.onnx        2 minutes. Learns from training pictures only. OUT.json says how far the answers moved. The installed detect.onnx was made with FILE.pt = runs/student/detect/round2/s_best.pt
  student_eight_detect.py score FILE.onnx...           val, with the scoring of train_student_detect.py, written into runs/student/light/detect (or NAIWA_LIGHT/detect). The first file is the one before.
                                                       FILE.settings.json is what model/student/detect.json has to be for this file: copy both
  student_eight_detect.py compare OLD.onnx NEW.onnx    after score: how many boxes and answers on val differ, and a picture of the worst
  student_eight_detect.py search FILE.pt               how much the answers move when one single layer changes to 8 bits: shows which layers have to stay as they are
A step that was stopped is started again; nothing half finished is left behind.

Why not student_eight.py: it has one range for all channels of a result, and here some channels reach 250 while most of them stay below 8.
On the same training pictures the answers moved ten times as much (`change` 162 against 16), and val fell from .967 to .943 even with better ranges.
A layer (a convolution with its SiLU) is one of these:
  table   everything in whole numbers, one range for all channels. The quickest
  axis    the convolution in whole numbers, SiLU in 32 bits. Every channel has its own range, before and after SiLU
  float   32 bits, its weights are stored in 16
Other tricks:
  * the range before SiLU is chosen by the error after it: far below zero SiLU makes nearly nothing out of a value, so the range can end at about -4
  * every channel of a result can have its own size of a step, because the sizes are worked into the weights behind it. All results have the same zero (12), so that they can be put together without rounding again
  * the exact val numbers move by .003 from one set of calibration pictures to the next: a few boxes near the limit. With these layers 4 of 4 sets were as good as 32 bits, without layer 2 in 32 bits only 1 of 4
  * what counts for the correction of the biases is also the part that SiLU lets through. The plain correction of the mean made everything worse
"""
import argparse, json, os, random, resource, sys, time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace as Bag

os.environ["NAIWA_DEVICE"] = "cpu"; os.environ.setdefault("NAIWA_THREADS", "3")
ROOT = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(ROOT / "scripts"))
import cv2
import numpy as np
import torch
from torch.overrides import TorchFunctionMode

import student_detect as runtime
import student_eight as eight
import train_student_detect as T

FLOAT = "0", "1", "2", "23.cv3.1", "23.cv3.2"                  # the first layers are cheap and everything depends on them; the score heads of the two coarse grids are tiny and have the largest numbers
AXIS = "19.cv1", "19.cv2", "20", "22.cv1", "22.cv2"            # few channels here are ten times as large as the others
OUT = Path(os.environ.get("NAIWA_LIGHT", ROOT / "runs/student/light")) / "detect"; LIST = T.HERE / "lists" / "round2.json"; BINS = 512; ZERO = 12
say = lambda *a: print(*a, flush=True)


class Plain(torch.nn.Module):
    """What the file calculates: from a picture in whole numbers to the votes for the box sides and the scores before the sigmoid."""
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, x): r = T.raw(self.m, x.float() / 255); return r["boxes"], r["scores"]


def network(path): m = T.load(path); m.fuse(verbose=False); return Plain(m).eval()


# ---------------------------------------------------------------- training pictures

def training(n, size, seed=0, square=False):
    """n training pictures as the runtime shows them to the network, without those that are nearly the same as a val or test picture (the list of the second round has left them out). Three in four with 奶蛙."""
    weight = json.load(open(LIST)); r = random.Random(seed); yes, no = [], []
    for f in sorted(weight): (yes if Path(f.replace("/images/", "/labels/")).with_suffix(".txt").read_text().strip() else no).append(f)
    k = [max(weight[f], .01) for f in yes], [max(weight[f], .01) for f in no]; files = r.choices(yes, k[0], k=n * 3 // 4) + r.choices(no, k[1], k=n - n * 3 // 4)
    return [torch.from_numpy(runtime.letterbox(cv2.imread(f)[..., ::-1], size, square)[0].copy()) for f in files]


def bunch(xs, most):
    """Pictures of the same shape together, at most `most` at once."""
    by = defaultdict(list)
    for x in xs: by[tuple(x.shape)].append(x)
    return [torch.cat(v[i:i + most]) for v in by.values() for i in range(0, len(v), most)]


# ---------------------------------------------------------------- how much an answer changed

GRID = {}
def boxes(sides, h, w):
    """Boxes of all grid points, in pixels, as runtime.decode makes them."""
    if (h, w) not in GRID: GRID[h, w] = torch.from_numpy(np.concatenate([np.stack([*np.meshgrid(np.arange(w // s) + .5, np.arange(h // s) + .5), np.full((h // s, w // s), s)], -1).reshape(-1, 3) for s in runtime.STEPS]).astype(np.float32))
    at = GRID[h, w]; d = (sides.reshape(len(sides), 4, 16, -1).softmax(2) * torch.arange(16.).view(1, 1, -1, 1)).sum(2).transpose(1, 2); return torch.cat([at[:, :2] - d[..., :2], at[:, :2] + d[..., 2:]], -1) * at[:, 2:]


def change(old, new, h, w):
    """For each picture: change of the highest score, mean change of the scores where one of the two sees something, and of the boxes there (1 - overlap)."""
    p, q = old[1][:, 0].sigmoid(), new[1][:, 0].sigmoid(); k = torch.maximum(p, q); k = torch.where(k > .02, k, 0 * k); a, b = boxes(old[0], h, w), boxes(new[0], h, w)
    i = (torch.minimum(a[..., 2:], b[..., 2:]) - torch.maximum(a[..., :2], b[..., :2])).clamp(min=0).prod(-1); area = lambda v: (v[..., 2:] - v[..., :2]).clamp(min=0).prod(-1); iou = i / (area(a) + area(b) - i).clamp(min=1e-6); s = k.sum(1).clamp(min=.5)
    return torch.stack([(p.amax(1) - q.amax(1)).abs(), (k * (p - q).abs()).sum(1) / s, (k * (1 - iou)).sum(1) / s], 1)


def judge(f, tests, raw):
    """The three changes, mean over all pictures, in thousandths: smaller is better."""
    with torch.no_grad(): v = torch.cat([change(r, f(x), *x.shape[2:]) for x, r in zip(tests, raw)])
    return (1000 * v.mean(0)).tolist()


words = lambda v: f"top {v[0]:6.2f}  scores {v[1]:6.2f}  boxes {v[2]:6.2f}  sum {sum(v):7.2f}"


# ---------------------------------------------------------------- the steps of the file. forward calculates what onnxruntime calculates, symbolic writes it down

def op(name, forward, symbolic): return type(name, (torch.autograd.Function,), dict(forward=staticmethod(forward), symbolic=staticmethod(symbolic)))
shaped = lambda v, y: v.view(1, -1, 1, 1) if v.ndim else v
u8 = lambda v: v.round().clamp(0, 255).to(torch.uint8)


def flat(g, x): return g.op("Reshape", x, g.op("Constant", value_t=torch.tensor([0, 0, -1])))     # onnxruntime would turn the picture so that the channels come last, and then walk through it number by number
def rows(g, x, s, f):       # one size per channel
    return f(x) if s.type().dim() in (0, None) else g.op("Reshape", f(flat(g, x)), g.op("Shape", x))


Round = op("Round", lambda ctx, x, s, z: u8(x / shaped(s, x) + shaped(z.float(), x)), lambda g, x, s, z: rows(g, x, s, lambda v: g.op("QuantizeLinear", v, s, z, axis_i=1)))
Real = op("Real", lambda ctx, x, s, z: (x.float() - shaped(z.float(), x)) * shaped(s, x), lambda g, x, s, z: rows(g, x, s, lambda v: g.op("DequantizeLinear", v, s, z, axis_i=1)))
Still = op("Still", lambda ctx, x: x.clone(), lambda g, x: g.op("Reshape", x, g.op("Shape", x)))      # changes nothing, but onnxruntime does not turn the picture across it: enlarging is ten times slower with the channels last
Soft = op("Soft", lambda ctx, x: x * x.sigmoid(), lambda g, x: g.op("com.microsoft::QuickGelu", x, alpha_f=1.))


def conv_forward(ctx, x, xz, w, ws, yz, b, one, stride, padding, dilation, groups):
    y = torch.nn.functional.conv2d(x.float() - xz.float(), w.float(), None, stride, padding, dilation, groups) + b.view(1, -1, 1, 1); return u8(y * ws.view(1, -1, 1, 1) + yz.float())


def conv_symbolic(g, x, xz, w, ws, yz, b, one, stride, padding, dilation, groups):
    return g.op("QLinearConv", x, one, xz, w, ws, g.op("Constant", value_t=torch.zeros(w.type().sizes()[0], dtype=torch.int8)), one, yz, b, dilations_i=dilation, strides_i=stride, pads_i=padding * 2, group_i=groups, kernel_shape_i=list(w.type().sizes()[2:]))


Conv = op("Conv", conv_forward, conv_symbolic)
def table_forward(ctx, y, s, z, o, oz):
    v = u8(((y.float() - z.float()) * s).sigmoid() * 255); return u8((y.float() - z.float()) * s * v.float() / 255 / o + oz.float())


def table_symbolic(g, y, s, z, o, oz):
    k = g.op("Constant", value_t=torch.tensor(1 / 255)), g.op("Constant", value_t=torch.tensor(0, dtype=torch.uint8)); return g.op("com.microsoft::QLinearMul", y, s, z, g.op("com.microsoft::QLinearSigmoid", y, s, z, *k), *k, o, oz)


Table = op("Table", table_forward, table_symbolic)        # SiLU without leaving the whole numbers
Sum = op("Sum", lambda ctx, a, sa, b, sb, s, z: u8(((a.float() - z.float()) * sa + (b.float() - z.float()) * sb) / s + z.float()), lambda g, a, sa, b, sb, s, z: g.op("com.microsoft::QLinearAdd", a, sa, z, b, sb, z, s, z))


# ---------------------------------------------------------------- ranges

soft = lambda x: x / (1 + torch.exp(-x.clamp(-60, 60)))
def bins(q): return q.lo[:, None] + (torch.arange(BINS) + .5) * ((q.hi - q.lo) / BINS)[:, None]        # the middle of every bin, for each channel


def best(errors): return torch.stack(errors).argmin(0)


def before_soft(q, joined=False):
    """Smallest and largest value for a result that only goes into SiLU, for each channel (or for all together): with the smallest squared error after SiLU."""
    at, n = bins(q), q.n; slope = at.sigmoid(); slope = (slope + at * slope * (1 - slope)) ** 2 + .01; y = soft(at); lo, hi = (q.lo, q.hi) if not joined else (q.lo.min().expand(len(q.lo)), q.hi.max().expand(len(q.hi))); err, pairs_ = [], []
    lows = [lo] + [torch.maximum(lo, torch.full_like(lo, v)) for v in (-14., -12., -10., -9., -8., -7., -6.5, -6., -5.5, -5., -4.5, -4., -3.5, -3., -2.5, -2., -1.5)]
    for l in lows:
        l = l.clamp(max=0)
        for k in np.concatenate([np.linspace(1, .5, 21), np.linspace(.45, .1, 8)]):
            h = torch.maximum((hi * k).clamp(min=0), l + 1e-3); size = (h - l) / 255; out = (at < l[:, None]) | (at > h[:, None]); e = (n * torch.where(out, (soft(torch.minimum(torch.maximum(at, l[:, None]), h[:, None])) - y) ** 2, slope * (size ** 2 / 12)[:, None])).sum(1)
            err.append(e.sum().expand(len(e)) if joined else e); pairs_.append((l, h))
    i = best(err); L, H = (torch.stack([p[j] for p in pairs_]) for j in (0, 1)); c = torch.arange(len(lo)); return L[i, c], H[i, c]


def after(q, zero, joined=False):
    """Size of a step for values of which `zero` steps lie below zero and 255 - zero above."""
    at, n = bins(q), q.n; top = torch.maximum(q.hi / (255 - zero), -q.lo / max(zero, 1)).clamp(min=1e-6) if zero else (q.hi / 255).clamp(min=1e-6); top = top.max().expand(len(top)) if joined else top; err, sizes = [], []
    for k in np.concatenate([np.linspace(1, .5, 41), np.geomspace(.48, .01, 60)]):
        s = top * k; l, h = -zero * s, (255 - zero) * s; out = (at < l[:, None]) | (at > h[:, None]); e = (n * torch.where(out, (torch.minimum(torch.maximum(at, l[:, None]), h[:, None]) - at) ** 2, (s ** 2 / 12)[:, None])).sum(1); err.append(e.sum().expand(len(e)) if joined else e); sizes.append(s)
    return torch.stack(sizes)[best(err), torch.arange(len(top))]


# ---------------------------------------------------------------- the network

class Run(TorchFunctionMode):
    """Stands between the network and PyTorch. how: "span" and "count" look at the values, "keep" remembers the result of every convolution, "move" compares with it and moves the biases, "eight" calculates as the file does.
    Every tensor has whole(): itself in 8 bits, with one size per channel. Steps that only move numbers (split, concatenation, resize, largest of a window) move the 8-bit numbers instead of rounding again."""

    def __init__(self, d, how): super().__init__(); self.d, self.how, self.i, self.rounds = d, how, 0, how in ("eight", "move")

    def __torch_function__(self, func, types, args=(), kw=None):
        kw = dict(kw or {}); name = getattr(func, "__name__", str(func)); name = getattr(getattr(func, "__self__", None), "__name__", name) if name in ("__get__", "__set__") else name; name = name.strip("_") if name.startswith("__") else name; name = eight.SAME.get(name, name)
        if name == "conv2d": return self.conv(func, *args, **kw)
        if name == "silu": return self.silu(args[0])
        y = func(*args, **kw)
        if name in eight.SKIP: return y
        if name == "float" and args[0].dtype == torch.uint8: y.raw = args[0]
        if name == "div" and hasattr(args[0], "raw"): y.whole = lambda: (args[0].raw, torch.tensor(1 / args[1]), torch.tensor(0, dtype=torch.uint8))     # the picture itself
        if name == "cat" and (kw.get("dim", args[1] if len(args) > 1 else 0)) in (1, -3) and y.ndim == 4 and self.rounds:
            def whole(xs=args[0]): v = [x.whole() for x in xs]; assert len({int(q[2]) for q in v}) == 1; return func([q[0] for q in v], 1), torch.cat([q[1].expand(x.shape[1]) for q, x in zip(v, xs)]), v[0][2]
            y.whole = whole
        elif name in ("chunk", "split") and self.rounds:
            x = args[0]
            if x.ndim == 4:
                def part(j): v = x.whole(); s = v[1] if not v[1].ndim else func(v[1].view(1, -1, 1, 1), *args[1:], **kw)[j].flatten(); return func(v[0], *args[1:], **kw)[j], s, v[2]
                for j, t in enumerate(y): t.whole = lambda j=j: part(j); t.native = getattr(x, "native", False)
        elif name in ("max_pool2d", "interpolate") and self.rounds and isinstance(y, torch.Tensor):
            x = args[0]; y.native = getattr(x, "native", False)
            def whole():        # onnxruntime finds the largest of whole numbers quickly only if the channels come last; the largest of the rounded values is the rounded largest value
                if name == "max_pool2d" and not y.native: s, z = x.sizes(); return Round.apply(y, s, z.expand(len(s)) if s.ndim else z), s, z
                v = x.whole(); return (Still.apply(func(Still.apply(v[0]), *args[1:], **kw)) if name == "interpolate" else func(v[0], *args[1:], **kw)), *v[1:]
            y.whole = whole; y.sizes = getattr(x, "sizes", None)
        elif name == "add" and y.ndim == 4:
            self.i += 1; key = f"add{self.i}"; a, b = args[:2]; self.see(key, y)
            if self.rounds and key in self.d.seen:
                if getattr(a, "native", 0) and getattr(b, "native", 0): (p, sp, z), (q, sq, _), s = a.whole(), b.whole(), self.d.step(key, True); r = Sum.apply(p, sp, q, sq, s, z); y = Real.apply(r, s, z); y.whole = lambda: (r, s, z); y.native = True
                else: self.source(y, key)
        return y

    def source(self, y, key, joined=False):
        """A result in 32 bits; it is rounded only if somebody asks for it."""
        keep = []
        def whole():
            if not keep: s, z = self.d.step(key, joined), self.d.zero; keep.append((Round.apply(y, s, z.expand(len(s)) if s.ndim else z), s, z))
            return keep[0]
        y.whole = whole; y.sizes = lambda: (self.d.step(key, joined), self.d.zero)

    def see(self, key, y):
        if self.how not in ("span", "count"): return
        v = y.transpose(0, 1).flatten(1); q = self.d.seen.get(key)
        if self.how == "span":
            lo, hi = v.amin(1), v.amax(1)
            if q is None: self.d.seen[key] = Bag(lo=lo, hi=hi, n=None)
            else: q.lo, q.hi = torch.minimum(q.lo, lo), torch.maximum(q.hi, hi)
        else:
            if q.n is None: q.hi = torch.maximum(q.hi, q.lo + 1e-6); q.n = torch.zeros(len(v), BINS)
            k = ((v - q.lo[:, None]) / (q.hi - q.lo)[:, None] * BINS).long().clamp(0, BINS - 1); q.n.scatter_add_(1, k, torch.ones_like(v))

    def conv(self, func, x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        L = self.d.layers[self.d.names[id(weight)]]; more = [list(v) if isinstance(v, (tuple, list)) else [v, v] for v in (stride, padding, dilation)] + [groups]
        if not self.rounds: y = func(x, weight, bias, *more)
        elif L.how == "float": self.d.prepare(L); y = func(x, getattr(self.d, L.key).float(), getattr(self.d, L.key + "b"), *more)
        else:
            u, s, z = x.whole(); self.d.prepare(L, s); g = lambda k: getattr(self.d, L.key + k); r = Conv.apply(u, z, g(""), g("k"), g("z"), g("b"), torch.tensor(1.), *more); y = Real.apply(r, g("s"), g("o")); y.eight = r
        if self.how == "keep": L.before = y
        if self.how == "move" and bias is not None: y = self.move(L, y)
        self.see(L.name, y); y.layer = L; return y

    def move(self, L, y):
        """What this convolution's result has to be multiplied with, and what has to be added, to be nearest to the exact one. What is far below zero hardly counts, because SiLU makes nearly nothing out of it."""
        t, v = (q.transpose(0, 1).flatten(1).double() for q in (L.before, y)); del L.before; e = t.sigmoid(); k = (e + t * e * (1 - e)) ** 2 + .01 if L.soft else torch.ones_like(t); n = k.sum(1); mt, mv = (k * t).sum(1) / n, (k * v).sum(1) / n
        c, q = (k * (t - mt[:, None]) * (v - mv[:, None])).sum(1) / n, (k * (v - mv[:, None]) ** 2).sum(1) / n; g = torch.where(q > 1e-6, ((c + .01 * q) / (1.01 * q).clamp(min=1e-9)).clamp(.9, 1.1), 1.) if L.how != "float" else torch.ones_like(n); o = mt - g * mv; L.want.append((g, o, n)); y2 = y * g.float().view(1, -1, 1, 1) + o.float().view(1, -1, 1, 1)
        if hasattr(y, "eight"): y2.eight = y.eight
        return y2

    def silu(self, x):
        L = x.layer
        if self.rounds and L.how == "table" and self.how == "eight": s, z = self.d.step(L.name + "+", True), self.d.zero; r = Table.apply(x.eight, getattr(self.d, L.key + "s"), getattr(self.d, L.key + "o"), s, z); y = Real.apply(r, s, z); y.whole = lambda: (r, s, z); y.native = True; return y
        y = Soft.apply(x); self.see(L.name + "+", y)
        if self.rounds and L.name + "+" in self.d.seen: self.source(y, L.name + "+", L.how == "table"); y.native = L.how == "table"
        return y


class Detector(torch.nn.Module):
    """The network with everything that is needed to calculate in 8 bits. how of a layer: "float", "axis" (8 bits, SiLU in 32 bits, one size per channel) or "table" (8 bits throughout, one size for all channels)."""

    def __init__(self, net, zero=ZERO, safe=True):
        super().__init__(); self.net, self.safe, self.how, self.seen, self.done = net, safe, "raw", {}, {}; self.names = {id(p): n.removesuffix(".weight").removeprefix("m.model.").removesuffix(".conv") for n, p in net.named_parameters()}; self.layers = {}; self.register_buffer("zero", torch.tensor(zero, dtype=torch.uint8))
        for n, c in net.named_modules():
            if isinstance(c, torch.nn.Conv2d): k = self.names[id(c.weight)]; self.layers[k] = Bag(name=k, conv=c, key=f"w{len(self.layers)}", how="float", soft=False, want=[])
        for n, c in net.named_modules():
            if isinstance(getattr(c, "act", None), torch.nn.SiLU): self.layers[self.names[id(c.conv.weight)]].soft = True

    def forward(self, x):
        if self.how == "raw": return self.net(x)
        with Run(self, self.how): return self.net(x)

    @torch.no_grad()
    def learn(self, data):
        for self.how in ("span", "count"):
            for x in data: self(x)
        self.how = "raw"; return self

    def step(self, key, joined):
        """The size of a step for the values of this place, for each channel or one for all."""
        if (key, joined) not in self.done: v = after(self.seen[key], int(self.zero), joined); self.done[key, joined] = v[0].clone() if joined else v
        return self.done[key, joined]

    def set(self, how, least=True):
        """how: {layer: "float", "axis" or "table"}, or a function of the name."""
        for L in self.layers.values(): L.how = how(L.name) if callable(how) else how.get(L.name, "float"); L.how = L.how if L.soft else "float"; L.ready = False; L.want = []; L.gain = L.shift = None
        self.how, self.least = "eight", least; return self

    def put(self, key, v): self.register_buffer(key, v)

    def prepare(self, L, s=None):
        """The numbers of one convolution as the file stores them. s: the sizes of its input's channels, they are worked into the weights."""
        if L.ready: return
        L.ready = True; w, b = L.conv.weight.detach(), L.conv.bias.detach().double(); K = L.key
        if L.how == "float":
            self.put(K, w.half() if w.numel() >= 256 else w); self.put(K + "b", (b if L.shift is None else b + L.shift).float()); return
        if (L.name, "in") not in self.done or not torch.equal(self.done[L.name, "in"][0], s): w = w * (s.view(1, -1, 1, 1) if s.ndim and L.conv.groups == 1 else s.view(-1, 1, 1, 1) if s.ndim else s); self.done[L.name, "in"] = s, *eight.to_whole(w, 8, self.least, self.safe)
        _, w8, ws = self.done[L.name, "in"]; ws = ws.double(); joined = L.how == "table"
        if (L.name, joined) not in self.done: self.done[L.name, joined] = before_soft(self.seen[L.name], joined)
        lo, hi = (v.double() for v in self.done[L.name, joined]); size = ((hi - lo) / 255).clamp(min=1e-7); o = (-lo / size).round().clamp(0, 255)
        if L.gain is not None: ws, b = ws * L.gain, b * L.gain + L.shift
        self.put(K, w8); self.put(K + "k", (ws / size).float()); self.put(K + "b", ((b + (0 if joined else o * size)) / ws).round().clamp(-2 ** 31 + 1, 2 ** 31 - 1).to(torch.int32)); size, o = size.float(), o.to(torch.uint8)
        self.put(K + "s", size[0].clone() if joined else size); self.put(K + "o", o[0].clone() if joined else o); self.put(K + "z", o[0].clone() if joined else torch.tensor(0, dtype=torch.uint8))

    @torch.no_grad()
    def settle(self, data):
        """Moves the biases and stretches the weights a little, so that the result of every convolution is as near as possible to the exact one. Each bunch of pictures says on its own what it wants; the mean counts."""
        for L in self.layers.values(): L.want, L.gain, L.shift, L.ready = [], None, None, False
        for x in data:
            for self.how in ("keep", "move"): self(x)
        for L in self.layers.values():
            if L.want: n = torch.stack([v[2] for v in L.want]).sum(0).clamp(min=1e-9); L.gain, L.shift = (sum(v[j] * v[2] for v in L.want) / n for j in (0, 1)); L.want = []; L.ready = False
        self.how = "eight"; return self


def write(d, out, example=None):
    """The file, as the runtime wants it: any number of pictures of any size."""
    import warnings
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
    onnx_proto_utils._add_onnxscript_fn = lambda b, _: b; x = example if example is not None else torch.randint(0, 255, (1, 3, 480, 384), dtype=torch.uint8); free = {0: "n", 2: "h", 3: "w"}; Path(out).parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(), torch.no_grad(): warnings.simplefilter("ignore"); d(x); torch.onnx.export(d, (x,), str(out), dynamo=False, input_names=["picture"], output_names=["sides", "scores"], dynamic_axes=dict(picture=free, sides={0: "n", 2: "p"}, scores={0: "n", 2: "p"}), opset_version=17, do_constant_folding=False, custom_opsets={"com.microsoft": 1})
    return Path(out)


def against(d, file, xs):
    """Largest and typical difference between the file and what was calculated here."""
    s = eight.session(file, 3); out = []
    with torch.no_grad():
        for x in xs: out.append([float((a - torch.from_numpy(b)).abs().max()) for a, b in zip(d(x), s.run(None, {"picture": x.numpy()}))] + [float((d(x)[1].sigmoid() - torch.from_numpy(s.run(None, {"picture": x.numpy()})[1]).sigmoid()).abs().max())])
    return np.round(np.max(out, 0), 4).tolist()


# ---------------------------------------------------------------- val

def score(file, size, square=False, given=None):
    """The scores of train_student_detect.py on val, written into this folder. Also with the limits of the network before (given), and the order of all answers, which moves less by chance."""
    import contextlib, io
    T.HERE = OUT; (OUT / "scores").mkdir(parents=True, exist_ok=True); near = OUT / "near_copies.json"
    if not near.exists(): near.write_text((ROOT / "runs/student/detect/near_copies.json").read_text())
    with contextlib.redirect_stdout(io.StringIO()) as text: r = T.score(file, "val", size, square=square)
    (OUT / "scores" / f"{Path(file).stem}_{size}.txt").write_text(text.getvalue()); name = f"{Path(file).stem}_{size}{'_square' if square else ''}"
    if given:
        with contextlib.redirect_stdout(io.StringIO()): g = T.score(file, "val", size, given=given, square=square)
    else: g = r
    found = {n: {f: q for f, _, q, _ in json.load(open(OUT / "scores" / "seen" / f"{name}_val_{n}.json"))} for n in T.SETS}; order, tops, wide = [], [], []
    for n in T.SETS:
        out = []
        for f, m, yes in T.listing(n, "val"):
            q = found[n][f.name]
            if n != "gallery": w, h = T.Image.open(f).size; out.append((f.name, T.labels(T.SETS[n], "val", f, w, h), q))
            if n != "hard" and (n != "animals" or m.get("kind") == "animal_only"): tops.append((q[0][0] if q else 0., yes))
        if out: order.append(T.precision(*T.ranked(out)))
        if out: wide.append(np.mean([T.count(c / 100, out)[0] for c in range(25, 76)]))
    order.append(T.precision(tops, sum(y for _, y in tops))); wide.append(np.mean([T.yes_no([(y, c) for c, y in tops], c / 100)[0] for c in range(25, 76)])); return dict(name=name, own=r, fixed=g, order=order, wide=[float(v) for v in wide])


def row(s):
    f = lambda r: " ".join(f"{r[n]['F1']:.4f}" for n in ("normal", "hard", "animals", "yes_no")) + f"  mean {r['mean']:.4f}"; b, h = s["own"]["band"]["all but hard"], s["own"]["band"]["hard"]
    return f"{s['name']:<26} own limits {f(s['own'])} | limits of before {f(s['fixed'])} | order {' '.join(f'{v:.4f}' for v in s['order'])}  mean {np.mean(s['order']):.4f} | all limits from .25 to .75 mean {np.mean(s['wide']):.4f} | to a person {b['person']} wrong {b['accepted']}+{b['refused']} (hard {h['person']} {h['accepted']}+{h['refused']})"


# ---------------------------------------------------------------- commands

inside = lambda name, these: any((name + ".").startswith(k + ".") for k in these)
def before(): c = json.load(open(ROOT / "model/student/detect.json")); return c["size"], c.get("square", False), {k: c[k] for k in ("box", "yes", "low", "high")}


class File:
    """An .onnx file, to be called like the network."""
    def __init__(self, f): self.s = eight.session(f, 3)
    def __call__(self, x): return [torch.from_numpy(v) for v in self.s.run(None, {"picture": x.numpy()})]


def report(out, **more): r = dict(file=str(out), MB=round(Path(out).stat().st_size / 1e6, 2), **more, memory=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20); Path(out).with_suffix(".made.json").write_text(json.dumps(r, indent=1)); say(json.dumps(r))


def make(a):
    t = time.time(); size, square, _ = before(); net = network(a.file); tests = bunch(training(a.tests, size, 5, square), 4)
    with torch.no_grad(): raw = [net(x) for x in tests]
    d = Detector(net).learn(bunch(training(a.learn, size, a.seed + 1, square), 4)); say(f"learned from {a.learn} pictures, {time.time() - t:.0f} s"); fl, ax = ((d_ if v is None else [k for k in v.split(",") if k]) for v, d_ in ((a.float, FLOAT), (a.axis, AXIS))); d.set(lambda n: "float" if inside(n, fl) else "axis" if inside(n, ax) else "table"); first = judge(d, tests, raw); say("rounded          ", words(first), f"{time.time() - t:.0f} s")
    d.settle(bunch(training(a.settle, size, a.seed + 3, square), 4)); moved = judge(d, tests, raw); say("biases moved     ", words(moved), f"{time.time() - t:.0f} s")
    write(d, a.out); file = judge(File(a.out), tests, raw); say("the finished file", words(file)); report(a.out, frm=str(a.file), size=size, square=square, seed=a.seed, float=list(fl), axis=list(ax), change=dict(rounded=first, moved=moved, file=file), layers=dict(Counter(L.how for L in d.layers.values())), seconds=round(time.time() - t))
    if sum(file) > 25: say("WARNING: the answers moved more than for the network this was made for (16). Look with `search` which layers need 32 bits, and change FLOAT and AXIS")


def search(a):
    t = time.time(); size, square, _ = before(); net = network(a.file); tests = bunch(training(24, size, 5, square), 6); rows = {}
    with torch.no_grad(): raw = [net(x) for x in tests]
    d = Detector(net).learn(bunch(training(48, size, 1, square), 6))
    for n, c in net.named_modules():
        if not isinstance(c, torch.nn.Conv2d): continue
        k = n.removeprefix("m.model.").removesuffix(".conv")
        if not d.layers[k].soft: continue
        v = [judge(d.set({k: "table"}), tests, raw)]
        if sum(v[0]) > 3: v.append(judge(d.set({k: "axis"}), tests, raw))
        rows[k] = v; say(f"{k:18s} {c.weight.numel() / 1e6:6.3f} million weights", " | ".join(words(q) for q in v), f"{time.time() - t:.0f} s")
    OUT.mkdir(parents=True, exist_ok=True); (OUT / "search.json").write_text(json.dumps(rows))


def scores(a):
    size, square, given = before(); log = OUT / "val.jsonl"
    for f in a.files:
        t = time.time(); s = score(f, a.size or size, square, given); say(row(s), f"{time.time() - t:.0f} s")
        (OUT / f"{Path(f).stem}.settings.json").write_text(json.dumps(dict(file="detect", size=a.size or size, square=square, flip=False, **s["own"]["settings"])))       # what model/student/detect.json has to be for this file
        with open(log, "a") as o: o.write(json.dumps(dict(name=s["name"], own=[s["own"][n]["F1"] for n in ("normal", "hard", "animals", "yes_no")] + [s["own"]["mean"]], fixed=[s["fixed"][n]["F1"] for n in ("normal", "hard", "animals", "yes_no")] + [s["fixed"]["mean"]], order=s["order"], wide=s["wide"], settings=s["own"]["settings"])) + "\n")


def compare(a):
    """Boxes from .25 on that have no partner in the other list, how far the partners are apart, and which pictures get another answer (yes, no, unsure) with the limits of the old file."""
    size, square, _ = before(); tail = f"_{size}{'_square' if square else ''}"; read = lambda f, n: json.load(open(OUT / "scores" / "seen" / f"{Path(f).stem}{tail}_val_{n}.json")); limit = json.load(open(OUT / "scores" / f"{Path(a.old).stem}{tail}_val.json"))["settings"]
    lost = many = 0; iou, off, tops, other, worst = [], [], [], [], []
    for n in T.SETS:
        for (f, _, p, u), (g, _, q, v) in zip(read(a.old, n), read(a.new, n), strict=True):
            assert f == g; w = [runtime.gallery_check.answer(-1. if x is None else x, limit["low"], limit["high"]) for x in (u, v)]; d = 0.
            for one, two in ((p, q), (q, p)):
                for c, b in one:
                    if c < .25: continue
                    many += 1; k = max(two, key=lambda x: T.overlap(x[1], b), default=None)
                    if k is None or T.overlap(k[1], b) < .5: lost += 1; d = max(d, c)
                    else: iou.append(T.overlap(k[1], b)); off.append(abs(k[0] - c)); d = max(d, off[-1])
            tops.append(abs((p[0][0] if p else 0) - (q[0][0] if q else 0))); worst.append((d, n, f, p, q, w)); other += [(n, f, *w, round(u or 0, 2), round(v or 0, 2))] if w[0] != w[1] else []
    say(f"{Path(a.new).name} against {Path(a.old).name}: {many // 2} boxes from .25 on, {lost} without a partner; partners overlap {np.mean(iou):.4f} on average (1 in 100 below {np.quantile(iou, .01):.3f}), their scores differ by {np.mean(off):.4f} (1 in 100 more than {np.quantile(off, .99):.3f}); the highest score of a picture by {np.mean(tops):.4f} (largest {max(tops):.3f})"); say(f"{len(other)} of {len(tops)} pictures get another answer with the same limits:"); [say("  ", *o) for o in other]
    cells = []
    for d, n, f, p, q, w in sorted(worst, key=lambda x: -x[0])[:12]:
        im = cv2.imread(str(T.SETS[n] / "images" / "val" / f)); pair = []
        for v in (p, q):
            k = im.copy(); z = max(k.shape[:2]) / 400
            for c, b in v:
                if c >= .25: x = [round(e) for e in b]; cv2.rectangle(k, x[:2], x[2:], (0, 0, 255), max(1, round(2 * z))); cv2.putText(k, f"{c:.2f}", (x[0], max(x[1] + round(16 * z), 12)), cv2.FONT_HERSHEY_SIMPLEX, .6 * z, (255, 0, 0), max(1, round(1.6 * z)))
            r = 300 / max(k.shape[:2]); k = cv2.resize(k, None, fx=r, fy=r, interpolation=cv2.INTER_AREA); pair.append(np.pad(k[:300, :300], ((0, 304 - k.shape[0]), (0, 304 - k.shape[1]), (0, 0)), constant_values=255))
        cells.append(np.concatenate(pair, 1))
    cv2.imwrite(str(OUT / f"worst_{Path(a.new).stem}.jpg"), np.concatenate([np.concatenate(cells[i:i + 2], 1) for i in range(0, 12, 2)]), [cv2.IMWRITE_JPEG_QUALITY, 88]); say("left the old answer, right the new one:", OUT / f"worst_{Path(a.new).stem}.jpg")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); do = p.add_subparsers(dest="do", required=True)
    m = do.add_parser("make"); m.add_argument("file"); m.add_argument("out"); m.add_argument("--tests", type=int, default=64); m.add_argument("--learn", type=int, default=96); m.add_argument("--settle", type=int, default=64); m.add_argument("--seed", type=int, default=0, help="which training pictures (0, 10, 20 ...; the pictures of the check are always the same)"); m.add_argument("--float", help="names of the layers in 32 bits"); m.add_argument("--axis", help="names of the layers with one range for each channel")
    m = do.add_parser("search"); m.add_argument("file"); m = do.add_parser("score"); m.add_argument("files", nargs="+"); m.add_argument("--size", type=int); m = do.add_parser("compare"); m.add_argument("old"); m.add_argument("new")
    a = p.parse_args(); torch.set_num_threads(3); dict(make=make, search=search, score=scores, compare=compare)[a.do](a)
