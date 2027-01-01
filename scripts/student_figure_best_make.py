"""Makes the ten files that student_figure.py --best needs, from the networks of splat.py: with weights in 8 bits (a part of them in 4), for onnxruntime. Needs PyTorch. The finished files do not.

usage: student_figure_best_make.py [--to model/student/best] [step see dino vae places looks noise]

First do what guide 8 (docs/splat.md) says under "Get ready": install the packages, and python scripts/splat.py get (4.5 GB in model/splat; its editor is not needed).
Without names it makes what is missing or broken. On an Apple M5 all ten files took 50 seconds and 9 GB of memory, without the graphics chip. They need 1.5 GB of disk. You can stop it: finished files are not made again.

With the packages that we used (PyTorch 2.16, transformers 5.27) the files come out byte for byte the same each time. With others they can differ a little. Then their sizes and sha256 go into made.json beside them, so that student_figure.py knows them.
The files contain other people's networks: model/student/best_LICENSE.txt says under which licenses.
"""
import argparse, gc, json, math, os, sys, time, warnings
from pathlib import Path

os.environ.setdefault("TORCH_CPP_LOG_LEVEL", "ERROR")       # otherwise a warning for every layer, because PyTorch does not know the layers in few bits
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import splat_nets as nets
import student_export
import student_figure_best_nets as best
from gallery_check import ROOT

FROM, SIDE, BLOCK = ROOT / "model" / "splat", 768, 32       # the size of the picture, as in student_figure_best.py; so many weights share one size


# ---------------------------------------------------------------- weights in few bits, and steps that onnxruntime has as one piece

def few(w, bits):
    """w: (out, in). Whole numbers (out, blocks, BLOCK) from 0 to 2^bits - 1 (the middle is zero) and their sizes, as MatMulNBits of onnxruntime stores them. Each block tries a few sizes and keeps the one with the smallest squared error."""
    n, k = w.shape; w = F.pad(w.detach().float(), (0, -k % BLOCK)).view(n, -1, BLOCK); half = 2 ** (bits - 1); top = w.gather(-1, w.abs().argmax(-1, keepdim=True)); base = -top / half; base = torch.where(base.abs() < 1e-12, torch.full_like(base, 1e-12), base); best = None
    for f in (torch.linspace(1.05, .75, 16) if bits < 8 else [1., 1 / .996]):
        s = base * float(f); q = (w / s).round().clamp(-half, half - 1); e = ((q * s - w) ** 2).sum(-1, keepdim=True)
        if best is None: best, keep = e, s
        else: b = e < best; best, keep = torch.where(b, e, best), torch.where(b, s, keep)
    return ((w / keep).round().clamp(-half, half - 1) + half).to(torch.uint8), keep[..., 0]


class Mul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, q, s, b, k, n, bits): q = q if bits == 8 else torch.stack([q & 15, q >> 4], -1).flatten(2); return F.linear(x.float(), ((q.float() - 2 ** (bits - 1)) * s[..., None]).flatten(1)[:, :k], b)

    @staticmethod
    def symbolic(g, x, q, s, b, k, n, bits): none = g.op("prim::Constant"); none.setType(torch._C.OptionalType.ofTensor()); y = g.op("com.microsoft::MatMulNBits", x, q, s, none, none, b, K_i=k, N_i=n, bits_i=bits, block_size_i=BLOCK, accuracy_level_i=4); return y.setType(x.type().with_sizes([*x.type().sizes()[:-1], n])) if x.type().sizes() else y


class Few(nn.Module):
    """A layer in few bits."""
    def __init__(self, m, bits):
        super().__init__(); q, s = few(m.weight, bits); self.k, self.n, self.bits = m.in_features, m.out_features, bits
        self.register_buffer("q", q if bits == 8 else q[..., ::2] | q[..., 1::2] << 4); self.register_buffer("s", s); self.register_buffer("b", torch.zeros(self.n) if m.bias is None else m.bias.detach().float())

    def forward(self, x): return Mul.apply(x, self.q, self.s, self.b, self.k, self.n, self.bits)


def packed(net, bits, where=lambda k: True):
    """The network with its large layers in few bits."""
    for k, m in list(net.named_modules()):
        for c, l in list(m.named_children()):
            if isinstance(l, nn.Linear) and l.weight.numel() > 20000 and where(f"{k}.{c}"): setattr(m, c, Few(l, bits))
    return net


class Heads(torch.autograd.Function):
    """Attention as one step of the file: it works in small pieces and so needs little memory. more: each question (1) and each key (the logarithm of its weight) has one number more, so that a key can count for many."""
    @staticmethod
    def forward(ctx, q, k, v, heads, more): cut = lambda t: t.unflatten(-1, (heads, -1)).transpose(1, 2); q, k, v = cut(q), cut(k), cut(v); return F.scaled_dot_product_attention(q * .125 * q.shape[-1] ** .5 if more else q, k, v).transpose(1, 2).flatten(2)

    @staticmethod
    def symbolic(g, q, k, v, heads, more): return g.op("com.microsoft::MultiHeadAttention", q, k, v, num_heads_i=heads, scale_f=.125).setType(v.type().with_sizes([1, None, 1024])) if more else g.op("com.microsoft::MultiHeadAttention", q, k, v, num_heads_i=heads).setType(q.type())


def heads(q, k, v): return Heads.apply(q.flatten(2), k.flatten(2), v.flatten(2), int(q.shape[2]), False)     # q: (B, n, heads, each)


nets.look = heads


class Bend(torch.autograd.Function):
    """GELU with tanh as one step of the file. In single steps it needs six times the memory."""
    @staticmethod
    def forward(ctx, x): return F.gelu(x, approximate="tanh")

    @staticmethod
    def symbolic(g, x): return g.op("com.microsoft::FastGelu", x).setType(x.type())


# ---------------------------------------------------------------- the networks, without the detours that only the training or half the bits need

class Norm(nn.Module):
    def __init__(self, m): super().__init__(); self.g = nn.Parameter((m.gamma * m.scale).float())
    def forward(self, x): return x / (x * x).sum(-1, keepdim=True).clamp(min=1e-12).sqrt() * self.g


def plain(net):
    """Everything in 32 bits."""
    for m in net.modules():
        for k, c in list(m.named_children()):
            if isinstance(c, nets.Rms): setattr(m, k, Norm(c))
            elif isinstance(c, nets.Norm): n = nn.LayerNorm(c.normalized_shape, c.eps, c.elementwise_affine); n.load_state_dict(c.state_dict()); setattr(m, k, n)
    return net.float()


class Turn(nn.Module):
    """The learned turning of splat_nets.Turn."""
    def __init__(self, m): super().__init__(); self.m = m
    def forward(self, h): m = self.m; h = m.norm(h); p = m.final_map(F.silu(m.gate_map(h)) * m.content_map(h)).unflatten(-1, (m.heads, 3)); a = torch.cat([p[..., i:i + 1] * f for i, f in enumerate((m.freqs_0, m.freqs_1, m.freqs_2))], -1) * math.pi; return a.cos(), a.sin()


class Extra(nn.Module):
    """A layer and its small quick addition. on[0]: how much of that is added."""
    def __init__(self, m, on): super().__init__(); self.base, self.on = m.base, on; self.register_buffer("a", m.fast_A.detach().T.half()); self.register_buffer("b", m.fast_B.detach().T.half())
    def forward(self, x): return self.base(x) + (x @ self.a.float()) @ self.b.float() * self.on[0]


def denoiser(blocks=24):
    """The network that makes the words, careful and quick in one: also returns the list that says how much of the quick layers is added."""
    from safetensors.torch import load_file
    d = nets.load(nets.Denoiser, FROM / "denoiser.safetensors", torch.float32); nets.add_small(d); w = {k: v for k, v in load_file(FROM / "turbo_lora.safetensors").items() if "fast_" in k}; assert not d.load_state_dict(w, strict=False).unexpected_keys; d.requires_grad_(False); on = [None]
    for b in (*d.noise_refiner, *d.context_refiner, *d.blocks):
        for m, k in ((b.attn, "qkv"), (b.attn, "out"), (b.mlp.mlp, "0"), (b.mlp.mlp, "2")): setattr(m, k, Extra(getattr(m, k), on))
    d.blocks, d.repo_layers = d.blocks[:blocks], d.repo_layers[:blocks]
    for name in ("noise_repo_layers", "context_repo_layers", "repo_layers"): setattr(d, name, nn.ModuleList(Turn(m) for m in getattr(d, name)))
    d = plain(d)
    for m in d.modules():
        if isinstance(m, Extra): m.a, m.b = m.a.half(), m.b.half()
    return d, on


def waves(x, steps, dim): a = x[..., None] * steps; a = torch.cat([a.sin(), a.cos()], -1).flatten(-2); return F.pad(a, (0, dim - 6 * len(steps)))


def mlp(m, x): n = x.shape[1] // 3; return torch.cat([m.mlp[2](Bend.apply(m.mlp[0](v))) for v in (x[:, :n], x[:, n:2 * n], x[:, 2 * n:])], 1)      # in pieces, because in between it is four times as wide


class Step(nn.Module):
    """One step from noise to words. It takes any number of words (the network learned with 8192) and of words of the picture; each of those can stand for many (the question without a picture is one word for all).
    What the picture's words said in each block comes out as well ("kept"). Given back in the next step ("old") instead of the picture, it saves a third of the time."""
    def __init__(self, d, on): super().__init__(); self.d, self.on = d, on; self.register_buffer("steps", nets.word_steps(d.dim) * 2 * math.pi); self.register_buffer("w", 1000 * torch.exp(-math.log(10000) * torch.arange(128) / 128))

    def attend(self, a, x, by, log=None, n=0, old=None):
        q, k, v = a.qkv(x).unflatten(-1, (3, a.heads, 64)).unbind(2); q, k = a.q_norm(nets.turned(q, by)), a.k_norm(nets.turned(k, by))
        if log is None: return a.out(Heads.apply(q.flatten(2), k.flatten(2), v.flatten(2), a.heads, False))
        i = len(self.kept); self.kept += [k[:, n:-1].half(), v[:, n:-1].half()]; k, v = (torch.cat([x[:, :n], self.kept[j].float(), old[j:j + 1].float(), x[:, -1:]], 1) for x, j in ((k, i), (v, i + 1)))      # used again right here, so that onnxruntime makes them now and does not hold on to all of k and v until the end
        one = torch.tensor([1., 0, 0, 0]); more = lambda t, m: torch.cat([t, m.expand(1, -1, a.heads, 4)], -1); return a.out(Heads.apply(torch.cat([q, q[..., :4] * 0 + one], -1).flatten(2), more(k, (log * 8 * one)[:, :, None]).flatten(2), v.flatten(2), a.heads, True))

    def block(self, b, h, by, time_, *more): s1, m1, g1, s2, m2, g2 = (time_ + b.shift_table).chunk(6, 1); h = h + self.attend(b.attn, nets.shifted(h, b.norm1, s1, m1), by, *more) * g1[:, None]; return h + mlp(b.mlp, nets.shifted(h, b.norm2, s2, m2)) * g2[:, None]

    def forward(self, z, cam, t, picture, log, old, much):
        """picture: (1, p, 1024). old: (48, o, 16, 64), what "kept" was in an earlier step, instead of the picture. log: (1, p + o, 1), the logarithm of how many places each one stands for. much: 0 careful, 4 quick."""
        d = self.d; self.on[0] = much; self.kept = []; n = z.shape[1]; a = t[:, None] * self.w; e = d.t_embedder.mlp(torch.cat([a.cos(), a.sin()], -1)); time_ = d.adaLN_modulation(e); h = d.input_layer(z) + waves(d.pos_pe[:, :n], self.steps, d.dim)
        for turn, b in zip(d.noise_repo_layers, d.noise_refiner): h = self.block(b, h, turn(h), time_)
        h = torch.cat([h, picture, d.cam_refiner(cam)], 1); log = torch.cat([z[:, :, :1] * 0, log, cam[:, :, :1] * 0], 1)
        for turn, b in zip(d.repo_layers, d.blocks): h = self.block(b, h, turn(h), time_, log, n, old)
        shift, scale = (d.shift_table + e[:, None]).chunk(2, 1); end = lambda x: F.layer_norm(x, (d.dim,)) * (1 + scale) + shift; return d.out_layer(end(h[:, :n])), d.cam_out_layer(end(h[:, -1:])), torch.cat(self.kept)


class See(nn.Module):
    """What the picture says, worked out once."""
    def __init__(self, d, on): super().__init__(); self.d, self.on = d, on
    def forward(self, what, how, much): self.on[0] = much; return self.d.picture(what, how)


class Dino(nn.Module):
    """DINOv3 ViT-H+ as splat_nets.Eyes uses it, written short, for one size of picture."""
    def __init__(self, m, side):
        super().__init__(); self.m = m; n = side // 16; self.keep = 5; c = (torch.arange(n) + .5) / n * 2 - 1; at = torch.stack(torch.meshgrid(c, c, indexing="ij"), -1).flatten(0, 1); a = (2 * math.pi * at[:, :, None] * m.rotary_emb.inv_freq[None, None]).flatten(1, 2)
        a = a.tile(2); self.register_buffer("c", a.cos()[None, :, None]); self.register_buffer("s", a.sin()[None, :, None]); self.register_buffer("mean", torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)); self.register_buffer("wide", torch.tensor([.229, .224, .225]).view(1, 3, 1, 1))

    def turn(self, x): p, h = x[:, :self.keep], x[:, self.keep:]; a, b = h.chunk(2, -1); return torch.cat([p, h * self.c + torch.cat([-b, a], -1) * self.s], 1)

    def forward(self, x):
        m = self.m; e = m.embeddings; p = e.patch_embeddings((x - self.mean) / self.wide).flatten(2).transpose(1, 2); h = torch.cat([e.cls_token, e.register_tokens, p], 1); layers = m.model.layer if hasattr(m, "model") else m.layer
        for l in layers:
            a = l.attention; y = l.norm1(h); q, k, v = (f(y).unflatten(-1, (20, 64)) for f in (a.q_proj, a.k_proj, a.v_proj)); h = h + a.o_proj(heads(self.turn(q), self.turn(k), v)) * l.layer_scale1.lambda1
            y = l.norm2(h); h = h + l.mlp.down_proj(F.silu(l.mlp.gate_proj(y)) * l.mlp.up_proj(y)) * l.layer_scale2.lambda1
        return F.layer_norm(m.norm(h), (1280,))


class How(nn.Module):
    """The encoder of the FLUX.2 VAE, as splat_nets.Eyes uses it."""
    def __init__(self, e): super().__init__(); self.e = e
    def forward(self, x): e = self.e; h = e.quant(e.vae(x * 2 - 1))[:, :32]; h = (F.pixel_unshuffle(h, 2) - e.mean) / e.wide; h = h.flatten(2).transpose(1, 2); return torch.cat([torch.zeros(1, 5, 128), h], 1)


class PlacesStep(nn.Module):
    """One level of splat_nets.Places: how the points divide over the 8 parts of a cube."""
    def __init__(self, p): super().__init__(); self.p = p; self.register_buffer("w", 2 * math.pi * torch.exp(-math.log(1024) * torch.arange(128) / 128)); self.register_buffer("steps", nets.point_steps(p.dim) * math.pi)
    def forward(self, x, level, z):
        p = self.p; a = level[:, None] * self.w; time_ = p.adaLN_modulation(p.l_embedder.mlp(torch.cat([a.cos(), a.sin()], -1))); h = p.input_layer(p.in_proj(x) + waves(x, self.steps, p.dim))
        for b in p.blocks: h = b(h, time_, z)
        return p.out_proj(F.layer_norm(h, (p.dim,))).softmax(-1)


class LooksAll(nn.Module):
    """From places to splats: place, size, turn, colour, solid. As splat_nets.Looks."""
    def __init__(self, m): super().__init__(); self.m = m; self.register_buffer("steps", nets.point_steps(m.dim) * math.pi)
    def forward(self, x, z):
        m = self.m; h = m.input_layer(m.in_proj(x) + waves(x, self.steps, m.dim)); E = m.EACH
        for b in m.blocks: h = b(h, z)
        o = m.out_proj(F.layer_norm(h, (m.dim,))).split([E * n for n in m.PARTS.values()], -1); place, colour, size, turn, solid, spread = (v.reshape(-1, E, n) for v, n in zip(o, m.PARTS.values())); inv = math.log(math.expm1(.004)); place = x.reshape(-1, 1, 3) + torch.tanh(place + m.points_offset_perturbation) * .75 * F.softplus(spread + m.base_offset_scale); size = (F.softplus(size + inv) ** 2 + .0009 ** 2) ** .5; turn = .1 * turn + torch.tensor([1., 0, 0, 0]); turn = turn / (turn * turn).sum(-1, keepdim=True).sqrt()
        return (place - .5).reshape(-1, 3), size.reshape(-1, 3), turn.reshape(-1, 4), (.5 + .28209479177387814 * colour).clamp(0, 1).reshape(-1, 3), torch.sigmoid(solid - math.log(9)).reshape(-1)


# ---------------------------------------------------------------- the files

def write(net, example, out, inputs, outputs, free=None):
    from torch.onnx._internal.torchscript_exporter import onnx_proto_utils
    onnx_proto_utils._add_onnxscript_fn = lambda b, _: b        # only needed for custom functions, and would ask for the onnx package
    with warnings.catch_warnings(), torch.no_grad(): warnings.simplefilter("ignore"); torch.onnx.export(net.eval(), example, str(out), dynamo=False, input_names=list(inputs), output_names=list(outputs), dynamic_axes=free, opset_version=17, do_constant_folding=False, custom_opsets={"com.microsoft": 1})


def step(out): d, on = denoiser(); del d.context_refiner, d.context_repo_layers, d.cond_embedder, d.cond_embedder2; packed(d, 8); write(Step(d, on), (torch.randn(1, 6144, 16), torch.randn(1, 1, 5), torch.tensor([.7]), torch.randn(1, 7, 1024), torch.zeros(1, 12, 1), torch.randn(48, 5, 16, 64).half(), torch.tensor([4.])), out, ("z", "cam", "t", "picture", "log", "old", "much"), ("dz", "dcam", "kept"), dict(z={1: "n"}, picture={1: "p"}, log={1: "k"}, old={1: "o"}, dz={1: "n"}, kept={1: "p"}))
def see(out): d, on = denoiser(0); packed(d.context_refiner, 8); packed(d.context_repo_layers, 8); nets.Denoiser.kind = torch.float32; write(See(d, on), (torch.randn(1, 7, 1280), torch.randn(1, 7, 128), torch.tensor([4.])), out, ("what", "how", "much"), ("picture",), dict(what={1: "p"}, how={1: "p"}, picture={1: "p"}))


def dino(out):
    """The last 11 of the 32 layers have 8 bits: there 4 bits do most of the harm. With all layers in 8 bits the file would have 940 MB."""
    m = plain(nets.Eyes(FROM).dino); layer = lambda k: int(next((p for p in k.split(".") if p.isdigit()), -1)); packed(m, 8, lambda k: layer(k) >= 21); packed(m, 4); write(Dino(m, SIDE), (torch.rand(1, 3, SIDE, SIDE),), out, ("x",), ("what",))


def vae(out): e = nets.Eyes(FROM); del e.dino; write(student_export.pack(How(e.float()), 8), (torch.rand(1, 3, SIDE, SIDE),), out, ("x",), ("how",))
def places(out): p = packed(plain(nets.load(nets.Places, FROM / "decoder.safetensors", torch.float32)), 8); write(PlacesStep(p), (torch.rand(1, 2048, 3), torch.tensor([8.]), torch.randn(1, 2048, 16)), out, ("x", "level", "z"), ("p",), dict(x={1: "n"}, p={1: "n"}, z={1: "w"}))
def looks(out): p = packed(plain(nets.load(nets.Looks, FROM / "decoder_gs.safetensors", torch.float32)), 8); names = ("place", "size", "turn", "colour", "solid"); write(LooksAll(p), (torch.rand(1, 2048, 3), torch.randn(1, 2048, 16)), out, ("x", "z"), names, dict(x={1: "n"}, z={1: "w"}, **{k: {0: "s"} for k in names}))
def noise(out): g = torch.Generator().manual_seed(int(out.name[6])); np.savez(out, z=torch.randn(1, nets.WORDS, nets.WORD, generator=g).numpy(), c=torch.randn(1, 1, nets.CAM, generator=g).numpy())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("parts", nargs="*", metavar="part"); p.add_argument("--to", type=Path, default=best.FILES); a = p.parse_args(); makers = dict(step=step, see=see, dino=dino, vae=vae, places=places, looks=looks, noise=noise)
    if set(a.parts) - set(makers): p.error("the parts are " + " ".join(makers))
    if not (FROM / "denoiser.safetensors").exists(): raise SystemExit(f"{FROM} is empty. First: python scripts/splat.py get")
    a.to.mkdir(parents=True, exist_ok=True); own = a.to / "made.json"; torch.set_num_threads(4)
    for k in best.wrong(a.to):
        who = k.split("_")[0]
        if a.parts and who not in a.parts: continue
        t = time.time(); part = a.to / f"{k[:-4] if who == 'noise' else k}.part{'.npz' if who == 'noise' else ''}"; makers[who](part); os.replace(part, a.to / k); gc.collect(); size, code = (a.to / k).stat().st_size, best.sha(a.to / k); same = (size, code) == best.SIZES[k]; new = best.made(a.to); new.pop(k, None)
        if not same: new[k] = [size, code]
        if new: own.write_text(json.dumps(new, indent=1), encoding="utf-8")
        else: own.unlink(missing_ok=True)
        print(f"{k}: {size / 1e6:.1f} MB, {time.time() - t:.0f} s" + ("" if same else ", not byte for byte the same as ours"), flush=True)
    left = best.wrong(a.to); print("All ten files are there." if not left else "Still missing: " + ", ".join(left))


if __name__ == "__main__": main()
