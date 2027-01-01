"""Makes a trained network calculate in 8 bits on a processor, and writes it as an .onnx file whose weights are stored as 8-bit whole numbers. Without the onnx package.

usage from another program:   import student_eight as eight; eight.make(net, calibration_inputs, example, out, inputs=("x",), outputs=("y",), free=None, keep=("last",), ends=2)
                              A network with a sum that runs through many units (x = x + unit(x)) mostly needs keep=["add*"] too: see student_eight_restore.py for an example
usage from the shell:         student_eight.py cost FILE.onnx SHAPE...     which steps take the time, and which ones stayed in 32 bits (no PyTorch: use it with taskpolicy -b)
                              student_eight.py slim IN.onnx OUT.onnx [PATTERN ...]     only makes the file smaller, the network stays the same: see slim(). The installed second.onnx was made with the pattern "early.[0-3].[qkv].main.w"
The installed restore_grow2.onnx and restore_grow4.onnx come from here (student_eight_restore.py). The detector needs other tricks: student_eight_detect.py. The other networks calculate in 32 bits, only their weights are stored in 8 (student_export.py).

How it works: the network runs as it is, and every step it calls (convolution, sum, activation ...) passes through Steps, which writes them down in the order they come.
So it does not matter how the network is written, only that it takes the same steps for every input. Then
  0. even     channels with small values are made larger and the weights behind them smaller (nothing changes in the result), because all channels of a step share one range.
              Works between convolutions with only ReLU, LeakyReLU, sums, concatenation, resize or pixel shuffle between them; elsewhere nothing is done
  1. learn    the smallest and the largest value after every step, and how often each value comes, with a few TRAINING inputs
  2. range    either smallest..largest ("plain"), or the range with the smallest squared error ("least"); the one that is closer to the 32-bit network on inputs kept aside wins
  3. settle   the biases are moved so that the mean of every convolution's result stays the same (tried with and without)
  4. write    QuantizeLinear / DequantizeLinear around every step, int8 weights with one size per channel, int32 bias. onnxruntime makes QLinearConv and so on out of it
Known steps: convolution, linear layer, product of two results (attention too), sum, product, concatenation, average pool, Sigmoid, SiLU (as x * sigmoid(x)), LeakyReLU, ReLU, softmax.
Steps that only move numbers (split, reshape, pixel shuffle, resize, largest of a window ...) keep the range they got. BatchNorm is worked into the convolution before it.
All others (LayerNorm, GroupNorm, GELU, transposed convolution ...) are calculated in 32 bits between the 8-bit steps; their large weights are stored in 16 bits.
"""
import copy, fnmatch, json, os, struct, sys, tempfile, time, warnings
from pathlib import Path
from types import SimpleNamespace as Bag

import numpy as np


# ---------------------------------------------------------------- reads and writes .onnx files without the onnx package

def var(b, i):
    r = s = 0
    while True:
        c = b[i]; i += 1; r |= (c & 127) << s; s += 7
        if c < 128: return r, i


def fields(b):
    """The parts of a message: (number, kind, value)."""
    i, out = 0, []
    while i < len(b):
        t, i = var(b, i); f, k = t >> 3, t & 7
        if k == 0: v, i = var(b, i)
        elif k == 1: v, i = b[i:i + 8], i + 8
        elif k == 5: v, i = b[i:i + 4], i + 4
        else: n, i = var(b, i); v, i = b[i:i + n], i + n
        out.append((f, k, v))
    return out


def enc(n):
    o = b""
    while True:
        c = n & 127; n >>= 7
        if n: o += bytes([c | 128])
        else: return o + bytes([c])


def pack(fs): return b"".join(enc(f << 3 | k) + (enc(v) if k == 0 else v if k in (1, 5) else enc(len(v)) + v) for f, k, v in fs)


DT = {1: "<f4", 2: "u1", 3: "i1", 6: "<i4", 7: "<i8", 9: "?", 10: "<f2", 11: "<f8"}


def tensor(b):
    """Name and numbers of a table."""
    d, t, name, raw, dims = {}, 1, "", None, []; fl = []
    for f, k, v in fields(b):
        if f == 1: dims += [v] if k == 0 else unpack(v)
        elif f == 2: t = v
        elif f == 8: name = v.decode()
        elif f == 9: raw = v
        elif f in (4, 5, 7): fl.append((f, k, v))
    if raw is None: a = np.concatenate([np.frombuffer(v, "<f4") if f == 4 and k == 2 else np.array(unpack(v) if k == 2 else [v]) for f, k, v in fl]).astype(DT[t]) if fl else np.zeros(0, DT[t])
    else: a = np.frombuffer(raw, DT[t])
    return name, a.reshape(dims)


def unpack(v):
    i, o = 0, []
    while i < len(v): x, i = var(v, i); o.append(x)
    return o


def attr(b):
    n, v = None, None
    for f, k, x in fields(b):
        if f == 1: n = x.decode()
        elif f == 2: v = struct.unpack("<f", x)[0]
        elif f == 3: v = x
        elif f == 4: v = x
        elif f == 5: v = tensor(x)[1]
        elif f == 8: v = (v or []) + ([x] if k == 0 else unpack(x))
    return n, v


def graph(file): return next(v for f, k, v in fields(Path(file).read_bytes()) if f == 7)


def nodes(file):
    """The steps of a file: what goes in and comes out, name, kind and options."""
    out = []
    for f, k, v in fields(graph(file)):
        if f != 1: continue
        q = fields(v); out.append(dict(i=[x.decode() for a, _, x in q if a == 1], o=[x.decode() for a, _, x in q if a == 2], name="".join(x.decode() for a, _, x in q if a == 3), op="".join(x.decode() for a, _, x in q if a == 4), dom="".join(x.decode() for a, _, x in q if a == 7), a=dict(attr(x) for a, _, x in q if a == 5)))
    return out


def weights(file):
    """The tables of a file: name -> numbers."""
    w = dict(tensor(v) for f, k, v in fields(graph(file)) if f == 5)
    for n in nodes(file):
        if n["op"] == "Constant" and "value" in n["a"]: w[n["o"][0]] = n["a"]["value"]
        if n["op"] == "Identity" and n["i"][0] in w: w[n["o"][0]] = w[n["i"][0]]
    return w


# ---------------------------------------------------------------- smaller files, and where the time goes

text = lambda x: x.encode()


def short(i):
    s = ""
    while True:
        i, r = divmod(i, 52); s = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"[r] + s
        if not i: return s
        i -= 1


def bare(v):
    """A tensor without its name and notes."""
    return pack([f for f in fields(v) if f[0] not in (8, 12)])


def seven(a):
    """Eight numbers in seven bytes: seven eighths of the rows take 7 bits each, and the bits of the last eighth fill the highest places. 63 is added, so that no number is below zero; the steps that use the table know it."""
    v = (a.astype(np.int16) + 63).astype(np.uint8).reshape(8, -1); return v[:7] | (v[7] >> np.arange(7, dtype=np.uint8)[:, None] & 1) << 7


def slim(data, tight=()):
    """The bytes of the same network in a smaller file, and a note. Steps that do the same with the same inputs are kept once, steps nobody needs go away, and every table and step gets a short name.
    tight: tables of 8-bit whole numbers from -63 to 63 whose names fit one of these patterns are stored in 7 bits: eight numbers in seven bytes. They are unpacked once, when the file is loaded, and then are exactly the same."""
    top = fields(data); graph = fields(next(v for f, k, v in top if f == 7)); ends = [next(x for h, _, x in fields(v) if h == 1).decode() for f, k, v in graph if f in (11, 12)]; outs = {next(x for h, _, x in fields(v) if h == 1).decode() for f, k, v in graph if f == 12}
    tables = [(fields(v)) for f, k, v in graph if f == 5]; same = {}; known = {}; steps = []
    for f, k, v in graph:
        if f != 1: continue
        q = fields(v); i = [same.get(x.decode(), x.decode()) for a, _, x in q if a == 1]; o = [x.decode() for a, _, x in q if a == 2]; op = next(x for a, _, x in q if a == 4).decode(); dom = b"".join(x for a, _, x in q if a == 7); at = []
        for a, _, x in q:
            if a == 5: at.append(pack([(h, kk, bare(y) if h == 5 else y) for h, kk, y in fields(x) if h != 13]))
        if op == "Identity" and o[0] not in outs: same[o[0]] = i[0]; continue
        key = op, dom, tuple(i), tuple(sorted(at)), len(o)
        if key in known and not outs & set(o): same.update(zip(o, known[key])); continue
        known.setdefault(key, o); steps.append((op, dom, i, o, at))
    need = set(outs); kept = []
    for s in reversed(steps):       # only what leads to an answer
        if need & set(s[3]): kept.append(s); need |= set(s[2])
    kept.reverse(); names = {n: n for n in ends}; free = (n for n in map(short, range(10 ** 7)) if n not in names); first = []; body = []; packed = []; fixed = set()
    def name(n):
        if n and n not in names: names[n] = next(free)
        return names.get(n, "")
    for q in tables:
        n = next(x for a, _, x in q if a == 8).decode()
        if n not in need: continue
        _, a = tensor(pack(q))
        if a.dtype == np.int8 and a.ndim == 2 and len(a) % 8 == 0 and np.abs(a.astype(np.int16)).max() <= 63 and any(fnmatch.fnmatch(n, p) for p in tight) and all(s[0] == "MatMulInteger" and s[2][1] == n and len(s[2]) == 3 for s in kept if n in s[2]):
            b = seven(a); k = len(a) // 8; t = [next(free) for _ in range(7)]; packed.append(n); body.append(pack([(1, 0, 7 * k), (1, 0, a.shape[1]), (2, 0, 2), (8, 2, text(t[0])), (9, 2, b.tobytes())]))
            def step(op, i, o, **k): first.append(pack([*((1, 2, text(x)) for x in i), (2, 2, text(o)), (4, 2, text(op)), *((5, 2, pack([(1, 2, text(q)), *([(3, 0, v), (20, 0, 2)] if isinstance(v, int) else [(4, 2, text(v)), (20, 0, 3)])])) for q, v in k.items())]))
            def small(q, v): v = np.asarray(v); name_ = f"_{q}"; q in fixed or (fixed.add(q), body.append(pack([*((1, 0, d) for d in v.shape), (2, 0, {"uint8": 2, "int64": 7}[str(v.dtype)]), (8, 2, text(name_)), (9, 2, v.tobytes())]))); return name_
            step("Mod", [t[0], small("128", np.uint8(128))], t[1]); step("BitShift", [t[0], small("seven", np.uint8(7))], t[2], direction="RIGHT"); step("Reshape", [t[2], small("rows", np.int64([7, -1]))], t[3])
            step("MatMulInteger", [small("bits", np.uint8([[1, 2, 4, 8, 16, 32, 64]])), t[3]], t[4]); step("Cast", [t[4]], t[5], to=2); step("Reshape", [t[5], small(f"wide{a.shape[1]}", np.int64([-1, a.shape[1]]))], t[6]); step("Concat", [t[1], t[6]], name(n), axis=0)
            for s in kept:
                if n in s[2]: s[2].append("_63"); names["_63"] = small("63", np.uint8(63))
        else: body.append(pack([(8, 2, text(name(n))) if x[0] == 8 else x for x in q if x[0] != 12]))
    for op, dom, i, o, at in kept: first.append(pack([*((1, 2, text(name(n))) for n in i), *((2, 2, text(name(n))) for n in o), (4, 2, text(op)), *((5, 2, a) for a in at), *([(7, 2, dom)] if dom else [])]))
    g = pack([*((1, 2, s) for s in first), (2, 2, b"g"), *((5, 2, t) for t in body), *(x for x in graph if x[0] in (11, 12))]); note = f"{len([1 for x in graph if x[0] == 1])} steps -> {len(first)}, {len(packed)} tables in 7 bits"
    return b"".join(pack([(f, k, g if f == 7 else v)]) for f, k, v in top), note


def session(file, threads=2, cost=None, more=None):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = threads; o.inter_op_num_threads = 1; o.log_severity_level = 3; o.enable_cpu_mem_arena = False; o.enable_mem_pattern = False; o.add_session_config_entry("session.intra_op.allow_spinning", "0")
    for k, v in (more or {}).items(): o.add_session_config_entry(k, v)
    if cost: o.enable_profiling = True; o.profile_file_prefix = cost
    return ort.InferenceSession(str(file), o, providers=["CPUExecutionProvider"])


def cost(file, shapes, threads=2, times=3, more=None, show=12):
    """Time of each kind of step in the file as onnxruntime really runs it. A step whose name starts with QLinear, or that works on whole numbers, is an 8-bit one."""
    with tempfile.TemporaryDirectory() as d:
        s = session(file, threads, str(Path(d) / "p"), more); x = {i.name: (np.random.rand(*shape).astype(np.float32) if "float" in i.type else (np.random.rand(*shape) * 255).astype(np.uint8)) for i, shape in zip(s.get_inputs(), shapes)}
        for _ in range(times + 1): s.run(None, x)
        rows = [e for e in json.load(open(s.end_profiling())) if e.get("cat") == "Node" and e["name"].endswith("_kernel_time")]
    n = len(rows) // (times + 1); rows = rows[n:]; kinds = {}; single = {}
    for e in rows:
        a = e["args"]; t = [k for q in a.get("input_type_shape", []) for k in q]; whole = "uint8" in t or "int8" in t; k = a["op_name"], "8" if a["op_name"].startswith(("QLinear", "QGemm")) or whole and not any(k == "float" for k in t) else "8->32" if whole else "32"
        v = kinds.setdefault(k, [0, 0]); v[0] += e["dur"] / 1000 / times; v[1] += 1 / times; q = single.setdefault(e["name"][:-12], [0, k, a.get("output_type_shape")]); q[0] += e["dur"] / 1000 / times
    all_ = sum(v[0] for v in kinds.values()); print(f"{file}: {all_:.0f} ms in {n} steps, {sum(v[0] for k, v in kinds.items() if k[1] == '8') / all_:.0%} of the time in 8 bits")
    for (k, b), v in sorted(kinds.items(), key=lambda q: -q[1][0]): print(f"  {k:28s} {b:6s} {v[1]:4.0f} x {v[0]:8.1f} ms {v[0] / all_:6.1%}")
    for k, v in sorted(single.items(), key=lambda q: -q[1][0])[:show]: print(f"    {v[0]:7.1f} ms  {v[1][0]:22s} {str(v[2])[:60]:60s} {k[-70:]}")
    return kinds


if __name__ == "__main__":       # before PyTorch is loaded
    if sys.argv[1:2] == ["slim"] and len(sys.argv) > 3: d = Path(sys.argv[2]).read_bytes(); n, note = slim(d, sys.argv[4:]); Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True); Path(sys.argv[3]).write_bytes(n); print(f"{len(d):,} -> {len(n):,} bytes, {note}")
    elif sys.argv[1:2] == ["cost"] and len(sys.argv) > 3: cost(sys.argv[2], [tuple(map(int, a.split(","))) for a in sys.argv[3:]], int(os.environ.get("NAIWA_THREADS", 2)))
    else: print(__doc__)
    sys.exit()

import torch
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode

MOVE = set("reshape view flatten permute transpose pixel_shuffle pixel_unshuffle chunk split split_with_sizes tensor_split unbind getitem max_pool2d unsqueeze squeeze contiguous expand expand_as repeat T mT t unflatten movedim swapaxes clone detach narrow select".split())
LIGHT = set("add mul cat sigmoid leaky_relu softmax matmul avg_pool2d adaptive_avg_pool2d".split())
SAME = {"add_": "add", "mul_": "mul", "div_": "div", "radd": "add", "iadd": "add", "rmul": "mul", "imul": "mul", "multiply": "mul", "concat": "cat", "concatenate": "cat", "bmm": "matmul", "truediv": "div", "divide": "div", "true_divide": "div", "_softmax": "softmax", "special_softmax": "softmax", "relu_": "relu", "leaky_relu_": "leaky_relu", "silu_": "silu", "sigmoid_": "sigmoid", "max_pool2d_with_indices": "max_pool2d", "boolean_dispatch": "max_pool2d", "_max_pool2d": "max_pool2d"}
SKIP = set("size dim numel is_floating_point len shape dtype device ndim requires_grad is_cuda layout type is_complex grad names is_sparse is_quantized is_nested hash repr".split())
BINS = 2048


def tensors(v):
    """All tensors with numbers after the comma in the arguments of a step, and inputs of the network with whole numbers."""
    if isinstance(v, torch.Tensor): return [v] if v.is_floating_point() or hasattr(v, "_at") else []
    if isinstance(v, dict): v = list(v.values())
    return [t for q in v for t in tensors(q)] if isinstance(v, (tuple, list)) else []


def swap(v, f):
    """The same arguments with every tensor t replaced by f(t)."""
    if isinstance(v, torch.Tensor): return f(v)
    if isinstance(v, dict): return {k: swap(q, f) for k, q in v.items()}
    return type(v)(swap(q, f) for q in v) if type(v) in (tuple, list) else v


class Stored(torch.autograd.Function):
    """Whole numbers of a file, unpacked: w * size. In the file: DequantizeLinear."""
    @staticmethod
    def forward(ctx, w, size, zero, axis): return w.float() * size.view([-1 if i == axis else 1 for i in range(w.ndim)])

    @staticmethod
    def symbolic(g, w, size, zero, axis): return g.op("DequantizeLinear", w, size, zero, axis_i=axis)


def pairs(w):
    """The largest sum of two neighbours with the same sign, for each channel, in both orders in which onnxruntime can lay them out. Old x86 processors (without VNNI) add such pairs in 16 bits: 255 * (a + b) must stay below 32768."""
    v = w.flatten(1), *([w.permute(0, 2, 3, 1).flatten(1)] if w.ndim == 4 else []); return torch.stack([(p[:, :p.shape[1] // 2 * 2].reshape(len(p), -1, 2).clamp(min=0).sum(2)).amax(1) for q in v for p in (q, -q) if q.shape[1] > 1] or [w.flatten(1).abs().amax(1)]).amax(0)


def to_whole(w, bits, least=True, safe=True):
    """Weights as whole numbers with one size per output channel. least: of 40 sizes the one with the smallest squared error. safe: sizes with which two neighbours can never overflow, see pairs()."""
    top = 2 ** (bits - 1) - 1; v = w.detach().float().flatten(1); size = v.abs().amax(1).clamp(min=1e-9) / top; low = pairs(w) / 127 if safe else size * 0; best = None
    for k in (torch.linspace(1, .7, 40) if least else [1.]):
        s = torch.maximum(size * k, low); e = ((v / s[:, None]).round().clamp(-top, top) * s[:, None] - v).square().sum(1)
        if best is None: best, keep = e, s
        else: better = e < best; best = torch.where(better, e, best); keep = torch.where(better, s, keep)
    return (w / keep.view(-1, *[1] * (w.ndim - 1))).round().clamp(-top, top).to(torch.int8), keep


class Steps(TorchFunctionMode):
    """Stands between the network and PyTorch. how: "look" writes the steps down, "wide" measures every channel, "learn" measures the values, "count" how often each comes, "eight" rounds.
    "middle" keeps the mean of every convolution's result, "settle" rounds and moves each bias until the mean is the same again."""

    def __init__(self, plan, how): super().__init__(); self.plan, self.how, self.rounds, self.i, self.done = plan, how, how in ("eight", "settle"), 0, {}

    def __torch_function__(self, func, types, args=(), kwargs=None):
        name = getattr(func, "__name__", str(func)); name = getattr(getattr(func, "__self__", None), "__name__", name) if name in ("__get__", "__set__") else name; name = name.strip("_") if name.startswith("__") else name; name = SAME.get(name, name)
        return self.step(name, func, args, kwargs or {})

    def step(self, name, func, args, kw):
        P = self.plan
        if name in SKIP or not any(hasattr(t, "_at") for t in tensors((args, kw))): return func(*args, **kw)
        # steps that are written as smaller ones
        if name == "silu": x = args[0] if args else kw["input"]; return self.step("mul", torch.mul, (x, self.step("sigmoid", torch.sigmoid, (x,), {})), {})
        if name == "div" and len(args) == 2 and isinstance(args[1], (int, float)): return self.step("mul", torch.mul, (args[0], 1 / args[1]), {})
        if name == "scaled_dot_product_attention":
            q, k, v = args[:3]; mask = args[3] if len(args) > 3 else kw.get("attn_mask"); assert not kw.get("is_causal"), "is_causal is not made for this"
            a = self.step("matmul", torch.matmul, (q, self.step("transpose", torch.transpose, (k, -2, -1), {})), {}); a = self.step("mul", torch.mul, (a, kw.get("scale") or q.shape[-1] ** -.5), {})
            if mask is not None: a = self.step("mask", torch.add, (a, mask), {})
            return self.step("matmul", torch.matmul, (self.step("softmax", torch.softmax, (a, -1), {}), v), {})
        # never in place: the value before is needed for other steps
        kw.pop("inplace", None); func = {"add": torch.add, "mul": torch.mul, "sigmoid": torch.sigmoid, "relu": torch.relu, "leaky_relu": F.leaky_relu}.get(name, func)
        if name in ("relu", "leaky_relu"): args = args[:1 if name == "relu" else 2]
        i = self.i; self.i += 1
        if self.how == "look": return self.look(i, name, func, args, kw)
        if i >= len(P.steps) or P.steps[i].name != name: raise RuntimeError(f"step {i} is {name}, but it was {P.steps[i].name if i < len(P.steps) else 'nothing'} the first time: the network takes other steps for this input")
        s = P.steps[i]
        if s.kind == "gone": y = args[0] if args else kw["input"]; y._at = s.gives[0]; self.done[y._at] = y; self.measure(y, y._at); return y
        if s.kind == "heavy" or s.weight:
            y = self.heavy(s, func, args, kw)
            if self.how in ("middle", "settle") and s.kind == "heavy":
                d = 1 if s.name == "conv2d" else y.ndim - 1; v = y.mean([q for q in range(y.ndim) if q != d])
                if self.how == "middle": s.middle = v
                elif P.heavy[s.weight].b is not None: off = v - s.middle; b = getattr(P.net, f"_b{s.i}"); b -= (off.double() / getattr(P.net, f"_k{s.i}").double()).round().to(torch.int32) if b.dtype == torch.int32 else off; y = y - off.view([-1 if q == d else 1 for q in range(y.ndim)])
        elif not self.rounds: y = func(*args, **kw)
        elif s.eight: a = swap((args, kw), self.rounded); y = func(*[self.number(q) if s.name in ("add", "mul") and isinstance(q, (int, float)) else q for q in a[0]], **a[1])
        else: y = func(*swap(args, self.half), **swap(kw, self.half))
        return self.mark(s, y)

    def look(self, i, name, func, args, kw):
        P = self.plan; y = func(*args, **kw); ins = [t for t in tensors((args, kw)) if hasattr(t, "_at")]; outs = tensors(y); rest = [t for t in tensors((args, kw)) if not hasattr(t, "_at")]; first = args[0] if args else kw.get("input"); w = args[1] if len(args) > 1 else kw.get("weight"); mode = kw.get("mode", args[3] if len(args) > 3 and name == "interpolate" else "nearest")
        weight = P.names.get(id(w)) if name in ("conv2d", "linear", "conv_transpose2d") else None
        kind = "heavy" if weight and name != "conv_transpose2d" else "move" if name in MOVE or (name == "interpolate" and mode in ("nearest", "bilinear", "nearest-exact", "area")) else "light" if name in LIGHT else "free"
        if kind == "light" and (any(t.numel() > 1 for t in rest) or kw.get("alpha", 1) != 1): kind = "free"        # with a table of numbers of its own: better exactly
        if kind == "light" and name == "adaptive_avg_pool2d" and (args[1] if len(args) > 1 else kw["output_size"]) not in (1, (1, 1), [1, 1]): kind = "free"
        s = Bag(i=i, name=name, kind=kind, weight=weight, called=weight or f"{name}_{i}", takes=[t._at for t in ins], gives=[], eight=False, bare=False, open=False)
        if weight and weight in P.heavy: P.heavy[weight].often = True; s.called = f"{weight}#{i}"
        elif weight: b = args[2] if len(args) > 2 else kw.get("bias"); P.heavy[weight] = Bag(often=False, fused=False, w=w.detach().clone(), b=None if b is None else b.detach().clone(), axis=1 if name == "conv_transpose2d" else 0, groups=kw.get("groups", args[6] if len(args) > 6 else 1) if name == "conv2d" else 1)
        s.dim = args[1] if name in ("cat", "softmax") and len(args) > 1 else args[2] if name in ("chunk", "split") and len(args) > 2 else kw.get("dim", 0)
        if name == "batch_norm":        # into the convolution before it
            before = P.places[s.takes[0]].maker; c = P.steps[before] if before is not None else None
            if c and c.weight and c.name != "linear" and len(P.places[s.takes[0]].users) == 0:
                h = P.heavy[c.weight]; _, mean, var, g, b, _, _, eps = [*args, *[None] * 8][:8]; mean, var, g, b, eps = (kw.get(k, v) for k, v in zip(("running_mean", "running_var", "weight", "bias", "eps"), (mean, var, g, b, eps))); k = (1 if g is None else g) / (var + eps).sqrt()
                h.w = h.w * k.view([-1 if d == h.axis else 1 for d in range(4)]); h.b = ((0 if h.b is None else h.b) - mean) * k + (0 if b is None else b); h.fused = True; s.kind = "gone"
        for p in s.takes: P.places[p].users.append(i)
        P.steps.append(s)
        for t in outs: t._at = len(P.places); s.gives.append(t._at); P.places.append(Bag(maker=i, users=[], root=P.places[s.takes[0]].root if s.kind in ("move", "gone") else t._at, lo=0., hi=0., n=None, size=None, zero=None, mean=[0., 0], shape=tuple(t.shape)))
        return y

    def mark(self, s, y):
        """Names the results, and measures or rounds them."""
        P, out = self.plan, tensors(y); new = {}
        for t, p in zip(out, s.gives):
            if self.rounds:
                full = p in P.full; r = t
                if full: r = self.round(t, p); self.done[p] = r
                r._at = p; new[id(t)] = r
            else: t._at = p; self.measure(t, p); new[id(t)] = t
        for p in [*s.takes, *s.gives]:      # nobody needs it any more
            if max(P.places[p].users, default=-1) <= s.i: self.done.pop(p, None)
        return swap(y, lambda t: new.get(id(t), t)) if out else y

    def measure(self, t, p):
        q = self.plan.places[p]
        if self.how == "wide" and t.ndim == 4: v = t.detach().float().abs().transpose(0, 1).flatten(1); v = v.kthvalue(max(int(v.shape[1] * self.plan.part), 1), 1)[0]; q.__dict__.setdefault("wide", []).append(v)
        if self.how == "count" and p in self.plan.means: c = t.detach().mean([d for d in range(t.ndim) if d != self.plan.means[p] % t.ndim]).double(); m = q.mean; m[0], m[1] = m[0] + c, m[1] + 1
        if q.root != p or p not in self.plan.need: return
        if self.how == "learn": q.lo, q.hi = min(q.lo, float(t.min())), max(q.hi, float(t.max()))
        elif self.how == "count":
            h = torch.histc(t.detach().float(), BINS, q.lo, q.hi) if q.hi > q.lo else torch.zeros(BINS); q.n = h.double() if q.n is None else q.n + h

    def round(self, t, p):
        q = self.plan.places[self.plan.places[p].root]; lo = -128 if self.plan.signed else 0; return torch.fake_quantize_per_tensor_affine(t, q.size, q.zero + lo, lo, lo + 255)

    def rounded(self, t):
        """The input of an 8-bit step: rounded already, or rounded now."""
        p = getattr(t, "_at", None)
        if p is None or not t.is_floating_point(): return t if not t.is_floating_point() or t.numel() > 1 else self.number(float(t))
        if p not in self.done: self.done[p] = self.round(t, p)
        return self.done[p]

    def number(self, c):
        """One number as an 8-bit value: exact, because its range ends there."""
        k, lo = max(abs(c), 1e-12) / 255, -128 if self.plan.signed else 0; return torch.fake_quantize_per_tensor_affine(torch.tensor([float(c)]), k, lo + (0 if c >= 0 else 255), lo, lo + 255)

    def half(self, t):
        """Large weights of the steps in 32 bits are stored in 16."""
        return self.plan.halves[id(t)].float() if id(t) in self.plan.halves else t

    def heavy(self, s, func, args, kw):
        P, n = self.plan, self.plan.net; h = P.heavy[s.weight]; x = args[0] if args else kw["input"]; more = [*args[3:]], {k: v for k, v in kw.items() if k not in ("input", "weight", "bias")}
        if not self.rounds: return func(x, h.w, h.b, *more[0], **more[1])
        w, b = getattr(n, h.key), None if h.b is None else getattr(n, f"_b{s.i}")
        if not s.eight: return func(x, w.float(), b, *more[0], **more[1])
        if s.open:
            two = lambda v: [v, v] if isinstance(v, int) else list(v); q = P.places[P.places[s.takes[0]].root]; size = getattr(n, h.key + "s"); extra = [*more[0], *[None] * 4][:4]; st, pad, dil, gr = (more[1].get(k, v if v is not None else d) for k, v, d in zip(("stride", "padding", "dilation", "groups"), extra, (1, 0, 1, 1)))
            return Open.apply(self.done.get(x._at, x), getattr(n, h.key + "u"), size, (torch.zeros(len(size)) if b is None else b).view(-1, 1, 1), torch.tensor(q.size, dtype=torch.float32), torch.tensor(q.zero, dtype=torch.uint8), two(st), two(pad), two(dil), gr)
        x = self.rounded(x); size, k = getattr(n, h.key + "s"), None if b is None else getattr(n, f"_k{s.i}"); b = None if b is None else Stored.apply(b, k, torch.zeros(len(k), dtype=torch.int32), 0); zero = torch.zeros(len(size), dtype=torch.int8)
        if s.name == "conv2d": return func(x, Stored.apply(w, size, zero, 0), b, *more[0], **more[1])
        # a linear layer as Gemm on a table: only so its bias can be a whole number too
        y = x.reshape(-1, x.shape[-1]) if x.ndim != 2 else x; w = Stored.apply(w, size, zero, 1); y = torch.addmm(b, y, w) if b is not None else y @ w; return y.reshape(*x.shape[:-1], w.shape[1]) if x.ndim != 2 else y


class Open(torch.autograd.Function):
    """A convolution that calculates in 8 bits (it rounds its input itself), but whose result is not rounded. In the file: ConvInteger, then the sizes and the bias in 32 bits. w: 0 to 255 with 128 as zero, because onnxruntime before 1.24 cannot use ConvInteger with weights below zero."""
    @staticmethod
    def forward(ctx, x, w, size, b, xs, xz, stride, padding, dilation, groups): return F.conv2d(torch.fake_quantize_per_tensor_affine(x, float(xs), int(xz), 0, 255), (w.float() - 128) * size.view(-1, 1, 1, 1), b.view(-1), stride, padding, dilation, groups)

    @staticmethod
    def symbolic(g, x, w, size, b, xs, xz, stride, padding, dilation, groups):
        q = g.op("QuantizeLinear", x, xs, xz); y = g.op("ConvInteger", q, w, xz, g.op("Constant", value_t=torch.tensor(128, dtype=torch.uint8)), dilations_i=dilation, strides_i=stride, pads_i=padding * 2, group_i=groups, kernel_shape_i=list(w.type().sizes()[2:]))
        return g.op("Add", g.op("Mul", g.op("Cast", y, to_i=1), g.op("Mul", g.op("Unsqueeze", size, g.op("Constant", value_t=torch.tensor([1, 2]))), xs)), b)


class Eight(torch.nn.Module):
    """The network with its plan. After learn() and ranges() it answers as the 8-bit file does."""

    def __init__(self, net, example, keep=(), ends=1, bits=8, signed=False, least=True, fix=True, open=(), safe=True):
        super().__init__(); self.net = copy.deepcopy(net).cpu().float().eval(); P = self.plan = Bag(steps=[], places=[], heavy={}, names={id(p): n[:-7] if n.endswith(".weight") else n for n, p in self.net.named_parameters()}, need=set(), full=set(), halves={}, means={}, net=self, signed=signed); self.bits, self.least, self.fix, self.safe, self.how = bits, least, fix, safe, "look"
        P.names.update({id(p): n[:-7] if n.endswith(".weight") else n for n, p in self.net.named_buffers() if p.is_floating_point()})
        with torch.no_grad(): self(*example)
        self.choose(keep, ends, open)

    def forward(self, *xs):
        if self.how == "raw": return self.net(*xs)
        P, S = self.plan, Steps(self.plan, self.how)
        for i, x in enumerate(xs):
            if self.how == "look": x._at = len(P.places); P.places.append(Bag(maker=None, users=[], root=x._at, lo=0., hi=0., n=None, size=None, zero=None, mean=[0., 0], shape=tuple(x.shape))); P.__dict__.setdefault("ins", {})[i] = x._at
            else: x._at = P.ins[i]; S.measure(x, x._at)
        with S: y = self.net(*xs)
        if self.how == "look": P.outs = {t._at for t in tensors(y) if hasattr(t, "_at")}
        return y

    def choose(self, keep, ends, open=()):
        """Which steps calculate in 8 bits. ends=1: small steps after the last convolution stay in 32 bits, ends=2: the last convolution too, 0: nothing stays."""
        P = self.plan; keep = [keep] if isinstance(keep, str) else list(keep); named = lambda s, these: any(fnmatch.fnmatch(n, k) for k in these for n in (s.called, s.name, f"{s.name}@{([*P.places[s.gives[0]].shape, 0, 0])[1]}" if s.gives else ""))
        for s in P.steps: s.eight = s.kind in ("heavy", "light") and not named(s, keep)
        if ends:        # a result that reaches the output without another heavy step is calculated exactly
            free = set(P.outs)
            for s in reversed(P.steps):
                if not free & set(s.gives): continue
                if s.kind == "heavy": s.eight = s.eight and ends < 2; continue
                s.eight = False; free |= set(s.takes)
        for s in P.steps:
            s.open = s.eight and s.name == "conv2d" and s.kind == "heavy" and named(s, open)
            m = P.places[P.places[s.takes[0]].root].maker if s.takes else None
            if s.name == "leaky_relu" and m is not None and (not P.steps[m].eight or P.steps[m].open): s.eight = False       # its input is not rounded: then it is quicker and better to round only its result
        def users(p): return [v for u in P.places[p].users for v in (users(P.steps[u].gives[0]) if P.steps[u].kind == "gone" else [P.steps[u]])]
        for h in P.heavy.values(): assert not (h.often and h.fused), "a convolution with BatchNorm that is used twice is not made for this"
        for s in P.steps:       # a ReLU right after a convolution is only another range
            u = users(s.gives[0]) if s.eight and s.name == "conv2d" and not s.open else []
            if len(u) == 1 and u[0].name == "relu": s.bare = u[0].after = True
        full = P.full
        for s in P.steps:
            if s.eight and not s.bare and not s.open and not (s.name in ("linear", "matmul") and not any(u.eight or u.kind == "move" for u in users(s.gives[0]))): full |= set(s.gives)
            if getattr(s, "after", False): full |= set(s.gives)
            if s.kind in ("move", "gone") and s.takes[0] in full: full |= set(s.gives)
        P.need = {P.places[p].root for p in full} | {P.places[p].root for s in P.steps if s.eight for p in s.takes}
        for s in P.steps:
            if s.kind == "heavy" and s.eight: P.means[s.takes[0]] = 1 if s.name == "conv2d" else -1

    def even(self, data, part=.999, most=32, way="max"):
        """Makes the channels of a result equally wide. part: this part of the values has to fit in."""
        P = self.plan; P.part, self.how = part, "wide"
        with torch.no_grad(): [self(*x) for x in data[:6]]
        n = 0; four = lambda p: len(P.places[p].shape) == 4
        for q in P.places:
            if len(q.shape) == 4: q.at = np.arange(n, n + q.shape[1]); n += q.shape[1]
        boss = np.arange(n); fixed = np.zeros(n, bool)
        def root(a):
            while (boss[a] != a).any(): boss[a] = boss[boss[a]]; a = boss[a]
            return a
        def tie(a, b):
            for x, y in zip(a, b): x, y = root(np.array([x]))[0], root(np.array([y]))[0]; boss[max(x, y)] = min(x, y)
        def hold(ps):
            for p in ps:
                if four(p): fixed[P.places[p].at] = True
        hold(P.ins.values()); hold(P.outs)
        for s in P.steps:
            i, o = ([P.places[p] for p in v] for v in (s.takes, s.gives)); ok = i and o and all(map(four, s.takes + s.gives)); up = o[0].shape[1] if ok else 0
            if ok and s.name == "conv2d" and s.weight and not P.heavy[s.weight].often: continue       # its weights take up any size, before and behind it
            if ok and s.kind == "gone" or ok and s.name in ("relu", "leaky_relu", "max_pool2d", "avg_pool2d", "adaptive_avg_pool2d", "interpolate", "contiguous", "clone", "detach") and s.kind != "free" or ok and s.name == "relu": tie(i[0].at, o[0].at)
            elif ok and s.name == "add" and s.kind == "light" and all(q.shape[1] == up for q in i) and len(i) == 2: tie(i[0].at, o[0].at); tie(i[1].at, o[0].at)
            elif ok and s.name == "pixel_shuffle": tie(i[0].at, np.repeat(o[0].at, i[0].shape[1] // up))
            elif ok and s.name == "pixel_unshuffle": tie(np.repeat(i[0].at, up // i[0].shape[1]), o[0].at)
            elif ok and s.name == "cat" and s.dim in (1, -3) and sum(q.shape[1] for q in i) == up: tie(np.concatenate([q.at for q in i]), o[0].at)
            elif ok and s.name in ("chunk", "split") and s.dim in (1, -3): tie(i[0].at, np.concatenate([q.at for q in o]))
            else: hold(s.takes + s.gives)
        r = root(np.arange(n)); held = np.zeros(n, bool); np.logical_or.at(held, r, fixed); size = np.zeros(n); times = np.zeros(n)
        for p, q in enumerate(P.places):
            if len(q.shape) != 4: continue
            v = torch.stack(q.__dict__.pop("wide")).amax(0).numpy(); v = v / max(v.max(), 1e-12); k = r[q.at]
            if way == "max": np.maximum.at(size, k, v)
            else: np.add.at(size, k, np.log(np.maximum(v, 1e-6))); np.add.at(times, k, 1)
        if way != "max": size = np.exp(size / np.maximum(times, 1))
        k = np.where(held | (size < 1e-5), 1, 1 / np.maximum(size, 1 / most))[r]; changed = 0
        for s in P.steps:
            if s.name != "conv2d" or not s.weight or P.heavy[s.weight].often: continue
            h = P.heavy[s.weight]; a, b = (torch.from_numpy(k[P.places[p].at]).float() for p in (s.takes[0], s.gives[0])); g = h.groups; c = len(a) // g; j = torch.arange(len(b))[:, None] // (len(b) // g) * c + torch.arange(c)
            h.w = h.w * b.view(-1, 1, 1, 1) / a[j][:, :, None, None]; h.b = None if h.b is None else h.b * b; changed += int((b != 1).sum())
        self.how = "learn"; return changed

    def learn(self, data):
        with torch.no_grad():
            for self.how in ("learn", "count"):
                for x in data: self(*x)
        self.how = "raw"

    def settle(self, data, most=12 * 2 ** 20):
        """Rounding moves the mean of a result a little, most of all where a picture has one flat color: move it back, step after step, with a few inputs at once.
        most: numbers in the widest result, so that it stays below 2 GB."""
        wide = max(int(np.prod(q.shape)) for q in self.plan.places) / max(sum(int(np.prod(self.plan.places[p].shape)) for p in self.plan.ins.values()), 1)
        same = [x for x in data if [v.shape for v in x] == [v.shape for v in data[0]]]; n = max(1, int(most / wide / max(sum(v.numel() for v in data[0]), 1))); x = [torch.cat(v) for v in zip(*same[:n])] if data[0][0].ndim > 1 else data[0]
        with torch.no_grad():
            for self.how in ("middle", "settle"): self(*x)
        self.how = "eight"

    def ranges(self, way):
        """Sets the size of a step and the zero of every place, then the whole numbers of the weights."""
        P = self.plan
        for p in P.need:
            q = P.places[p]; lo, hi = q.lo, q.hi
            if way == "least" and q.n is not None and hi > lo: lo, hi = least(q.n.numpy(), lo, hi)
            q.size = max((hi - lo) / 255, 1e-8); q.zero = int(np.clip(round(-lo / q.size), 0, 255))
        for n, h in enumerate(P.heavy.values()): h.key = f"_w{n}"; h.ready = None
        for s in P.steps:
            if not s.weight: continue
            h = P.heavy[s.weight]; b = h.b; assert h.ready in (None, s.eight), f"{s.weight} is used twice: keep both in 32 bits, or none"
            if h.ready is None:
                if s.eight: h.w8, h.size = to_whole(h.w, self.bits, self.least, self.safe); self.register_buffer(h.key + "s", h.size); self.register_buffer(h.key, h.w8 if s.name == "conv2d" else h.w8.t().contiguous())
                else: self.register_buffer(h.key, h.w.half() if h.w.numel() >= 256 else h.w)
                if s.eight and s.open: self.register_buffer(h.key + "u", (h.w8.to(torch.int16) + 128).to(torch.uint8))
                h.ready = s.eight
            if b is None: continue
            if s.eight:
                m = P.places[s.takes[0]].mean
                if self.fix and m[1] and h.groups == 1:      # rounded weights move the mean of the result a little: move it back
                    off = (h.w8.float() * h.size.view(-1, *[1] * (h.w.ndim - 1)) - h.w).double().flatten(2 if h.w.ndim > 2 else 1); off = off.sum(2) if h.w.ndim > 2 else off; b = b - (off @ (m[0] / m[1])).float()
                k = (P.places[P.places[s.takes[0]].root].size * h.size.double()).float(); self.register_buffer(f"_k{s.i}", k); b = (b.double() / k.double()).round().clamp(-2 ** 31 + 1, 2 ** 31 - 1).to(torch.int32)
            if s.open: b = (b.double() * k.double()).float()
            self.register_buffer(f"_b{s.i}", b.clone())
        P.halves = {}
        for n, (name, p) in enumerate(self.net.named_parameters()):
            if p.numel() >= 4096 and name.removesuffix(".weight") not in P.heavy: self.register_buffer(f"_half{n}", p.detach().half()); P.halves[id(p)] = getattr(self, f"_half{n}")
        self.how = "eight"; return self


def least(n, lo, hi):
    """The range whose rounding and cutting together make the smallest squared error, for values that come n times in each of BINS equal parts of lo..hi."""
    at = lo + (np.arange(BINS) + .5) * (hi - lo) / BINS; tries = np.concatenate([np.linspace(0, .5, 26), np.linspace(.55, .95, 9)]); best = (np.inf, lo, hi)
    for a in tries if lo < 0 else [0]:
        for b in tries if hi > 0 else [0]:
            l, h = lo * (1 - a), hi * (1 - b); k = max((h - l) / 255, 1e-12); out = np.maximum(l - at, 0) + np.maximum(at - h, 0); e = (n * out * out).sum() + n[out == 0].sum() * k * k / 12
            if e < best[0]: best = e, l, h
    return best[1:]


def aslist(y): return [y] if not isinstance(y, (tuple, list, dict)) else tensors(y)


def db(a, b):
    """How far b is from a, against the spread of a. 40 dB: the error is a hundredth of the spread."""
    return float(10 * torch.log10((a - a.mean()).square().mean().clamp(min=1e-12) / (a - b).square().mean().clamp(min=1e-12)))


@torch.no_grad()
def net_out(m, x): how, m.how = m.how, "raw"; y = m(*x); m.how = how; return y


def distance(m, data, raw): return float(np.mean([np.mean([db(a, b) for a, b in zip(r, aslist(m(*x)))]) for x, r in zip(data, raw)]))


def write(m, example, out, inputs, outputs, free):
    """An Eight (or any network) as an .onnx file."""
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
    onnx_proto_utils._add_onnxscript_fn = lambda b, _: b        # would ask for the onnx package
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(), torch.no_grad(): warnings.simplefilter("ignore"); torch.onnx.export(m, tuple(example), str(out), dynamo=False, input_names=list(inputs), output_names=list(outputs), dynamic_axes=free, opset_version=17, do_constant_folding=False)


def make(net, calibration_inputs, example, out, inputs=("x",), outputs=("y",), free=None, keep=(), ends=1, bits=8, signed=False, ranges="best", judge=None, fix=True, check=None, say=print, even=True, settle="best", open=(), safe=True):
    """calibration_inputs: a list of tensors, or of tuples of tensors, from TRAINING pictures; every fourth one is kept aside to choose the ranges. example: a tuple of tensors, for the export.
    keep: names of steps that stay in 32 bits, with * (eight.places shows the names); "add@64" is every sum with 64 channels. ends: see Eight.choose.
    signed: values from -128 to 127 between the steps, 5 to 10% quicker on ARM; on x86 onnxruntime turns them into 0 to 255 itself. safe: weights that cannot overflow on old x86 processors, see pairs(); bits=7 would do the same less exactly.
    ranges: "plain", "least" or "best" (tries both). settle: also move the biases (True, False or "best"), see Eight.settle.
    open: names of convolutions whose result is not rounded, because its error would reach the output directly: they still calculate in 8 bits, but cost a little more.
    judge(f): your own score of a network f(*inputs), higher is better; without it the distance to the 32-bit network counts. check: more inputs to compare the file with. Returns the Eight and a report."""
    tup = lambda x: tuple(x) if isinstance(x, (tuple, list)) else (x,); data = [tup(x) for x in calibration_inputs]; example = tup(example); aside = data[3::4] or data; data = [x for i, x in enumerate(data) if i % 4 != 3] or data; t = time.time()
    m = Eight(net, example, keep, ends, bits, signed, fix=fix, open=open, safe=safe); raw = [[v.clone() for v in aslist(net_out(m, x))] for x in aside]
    if even: m.even(data)
    m.learn(data)
    with torch.no_grad():
        seen = {}
        def set_(way, move): m.ranges(way); m.settle(data) if move else None
        for way in ("plain", "least") if ranges == "best" else (ranges,):
            for move in (False, True) if settle == "best" else (settle,): set_(way, move); seen[way, move] = judge(m) if judge else distance(m, aside, raw)
        way = max(seen, key=seen.get); set_(*way); write(m, example, out, inputs, outputs, free); s = session(out, 3); off = []
        for x in [example, *aside[:2], *[tup(c) for c in check or []]]:
            try: got = s.run(None, {k: v.numpy() for k, v in zip(inputs, x)})
            except Exception as e:
                if x is example: raise
                continue        # an input of another size, and the file has a fixed one
            off.append([db(a.float(), torch.from_numpy(b).float()) for a, b in zip(aslist(m(*x)), got)])
    n = sum(s.eight for s in m.plan.steps); report = dict(file=str(out), MB=round(Path(out).stat().st_size / 1e6, 2), ranges=way[0], settled=way[1], seen={f"{k[0]}{' settled' if k[1] else ''}": round(v, 2) for k, v in seen.items()}, steps8=n, steps=len(m.plan.steps), file_against_torch_db=[[round(v, 1) for v in q] for q in off], seconds=round(time.time() - t))
    if say: say(json.dumps(report))
    return m, report


def places(net, example, keep=(), ends=1):
    """Prints every step with its name, and whether it will calculate in 8 bits."""
    for s in Eight(net, example if isinstance(example, (tuple, list)) else (example,), keep, ends).plan.steps: print(f"{s.i:4d} {'8 bits ' if s.eight else '       '} {s.kind:6s} {s.name:20s} {s.called}")
