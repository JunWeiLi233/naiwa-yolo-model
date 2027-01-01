"""The networks of splat.py: one picture in, Gaussian splats out. The layers follow Idol (Speri Labs, Apache-2.0), which builds on TripoSplat (MIT), so its weights fit.

Picture -> DINOv3 (what is it) and FLUX.2 VAE (how does it look) -> Denoiser: 8192 words that describe the object, and the camera -> Places: where the surface is -> Looks: 32 splats around each place."""
import json, math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

WORDS, WORD, CAM, SIDE = 8192, 16, 5, 1024


class Norm(nn.LayerNorm):
    def forward(self, x): return super().forward(x.float()).to(x.dtype)


class Rms(nn.Module):
    def __init__(self, dim, heads): super().__init__(); self.gamma = nn.Parameter(torch.ones(heads, dim)); self.scale = dim ** .5

    def forward(self, x): return (F.normalize(x.float(), dim=-1) * self.gamma * self.scale).to(x.dtype)


class Mlp(nn.Module):
    def __init__(self, *sizes):
        super().__init__(); parts = []
        for a, b in zip(sizes, sizes[1:]): parts += [nn.Linear(a, b), nn.GELU(approximate="tanh")]
        self.mlp = nn.Sequential(*parts[:-1])

    def forward(self, x): return self.mlp(x)


class Clock(nn.Module):
    """Time, or the level of the octree, as a vector."""

    def __init__(self, dim, longest=10000, circle=1.): super().__init__(); self.mlp = nn.Sequential(nn.Linear(256, dim), nn.SiLU(), nn.Linear(dim, dim)); self.longest, self.circle = longest, circle

    def forward(self, t): a = t[:, None].float() * self.circle * torch.exp(-math.log(self.longest) * torch.arange(128, device=t.device) / 128); return self.mlp(torch.cat([a.cos(), a.sin()], -1))


def waves(x, dim, steps, turns):
    """Points in 0..1 as sines and cosines."""
    a = (x[..., None] * steps.to(x.device) * turns * math.pi); a = torch.cat([a.sin(), a.cos()], -1).flatten(-2); return F.pad(a, (0, dim - a.shape[-1]))


def word_steps(dim, top=16): n = dim // 6; return 2 ** torch.cat([torch.arange(top).float(), torch.arange(n - top).float() / (n - top) * top])[:n]
def point_steps(dim, top=10): return 2 ** torch.linspace(0, top, dim // 6)
def look(q, k, v): return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).flatten(2)


class Turn(nn.Module):
    """Every word chooses its own place in space, and attention is turned by it (learned rotary positions)."""

    def __init__(self, dim, heads, each):
        super().__init__(); self.heads = heads; self.norm = Norm(dim); self.gate_map, self.content_map, self.final_map = nn.Linear(dim, dim // 8, bias=False), nn.Linear(dim, dim // 8, bias=False), nn.Linear(dim // 8, 3 * heads, bias=False)
        n = each // 6; self.freqs_0, self.freqs_1, self.freqs_2 = (nn.Parameter(torch.linspace(1, 16, m)) for m in (n, n, each // 2 - 2 * n))

    def forward(self, h):
        h = self.norm(h.float()); p = self.final_map(F.silu(self.gate_map(h)) * self.content_map(h)).unflatten(-1, (self.heads, 3)); a = []
        for i, f in enumerate((self.freqs_0, self.freqs_1, self.freqs_2)): x = p[..., i:i + 1]; t = f.tanh(); a.append(x * t + x.detach() * (f - t))
        a = torch.cat(a, -1) * math.pi; return a.cos(), a.sin()


def turned(x, by): a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1); c, s = by; return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2).to(x.dtype)


class SelfTurned(nn.Module):
    def __init__(self, dim, heads): super().__init__(); self.heads = heads; self.qkv, self.out = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim); self.q_norm, self.k_norm = Rms(dim // heads, heads), Rms(dim // heads, heads)

    def forward(self, x, by): q, k, v = self.qkv(x).unflatten(-1, (3, self.heads, -1)).unbind(2); return self.out(look(self.q_norm(turned(q, by)), self.k_norm(turned(k, by)), v))


class Attend(nn.Module):
    def __init__(self, dim, heads, other=None):
        super().__init__(); self.heads = heads; self.to_out = nn.Linear(dim, dim); self.q_rms_norm, self.k_rms_norm = Rms(dim // heads, heads), Rms(dim // heads, heads)
        if other: self.to_q, self.to_kv = nn.Linear(dim, dim), nn.Linear(other, 2 * dim)
        else: self.to_qkv = nn.Linear(dim, 3 * dim)

    def forward(self, x, other=None):
        cut = lambda y, n: y.unflatten(-1, (n, self.heads, -1)).unbind(2)
        q, k, v = cut(self.to_qkv(x), 3) if other is None else (*cut(self.to_q(x), 1), *cut(self.to_kv(other), 2)); return self.to_out(look(self.q_rms_norm(q), self.k_rms_norm(k), v))


def shifted(x, norm, shift, scale): return norm(x) * (1 + scale[:, None]) + shift[:, None]


class Block(nn.Module):
    """timed: steered by the time. The blocks that only read the picture are not."""

    def __init__(self, dim, heads, timed=True):
        super().__init__(); self.norm1, self.norm2 = Norm(dim, 1e-6, not timed), Norm(dim, 1e-6, not timed); self.attn, self.mlp = SelfTurned(dim, heads), Mlp(dim, 4 * dim, dim)
        if timed: self.shift_table = nn.Parameter(torch.zeros(1, 6 * dim))

    def forward(self, x, by, time=None):
        if time is None: x = x + self.attn(self.norm1(x), by); return x + self.mlp(self.norm2(x))
        a, b, c, d, e, f = (time + self.shift_table.to(time.dtype)).chunk(6, 1); x = x + self.attn(shifted(x, self.norm1, a, b), by) * c[:, None]; return x + self.mlp(shifted(x, self.norm2, d, e)) * f[:, None]


class Denoiser(nn.Module):
    def __init__(self, dim=1024, heads=16, blocks=24, first=2):
        super().__init__(); turns = lambda n: nn.ModuleList(Turn(dim, heads, dim // heads) for _ in range(n)); some = lambda n, timed=True: nn.ModuleList(Block(dim, heads, timed) for _ in range(n))
        self.t_embedder, self.adaLN_modulation = Clock(dim), nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim)); self.input_layer, self.cond_embedder, self.cond_embedder2 = nn.Linear(WORD, dim), nn.Linear(1280, dim), nn.Linear(128, dim)
        self.register_buffer("pos_pe", torch.zeros(1, WORDS, 3)); self.noise_repo_layers, self.context_repo_layers, self.repo_layers = turns(first), turns(first), turns(blocks); self.noise_refiner, self.context_refiner, self.blocks = some(first), some(first, False), some(blocks)
        self.cam_refiner = Mlp(CAM, dim, dim); self.shift_table = nn.Parameter(torch.zeros(1, 2, dim)); self.out_layer, self.cam_out_layer = nn.Linear(dim, WORD), nn.Linear(dim, CAM); self.dim, self.save = dim, False

    @property
    def kind(self): m = self.blocks[0].attn.qkv; return getattr(m, "base", m).weight.dtype

    def picture(self, what, how):
        """What the picture says. The same at every step, so it is worked out once. what: DINOv3, how: VAE."""
        h = (self.cond_embedder(what) + self.cond_embedder2(how)).to(self.kind)
        for turn, block in zip(self.context_repo_layers, self.context_refiner): h = block(h, turn(h))
        return h

    def forward(self, z, cam, t, picture):
        """z: (B, 8192, 16), cam: (B, 1, 5), t: (B,) from 1 (noise) to 0. Returns the speed of both."""
        e = self.t_embedder(1000 * t); time = self.adaLN_modulation(e).to(self.kind); h = self.input_layer(z).to(self.kind) + waves(self.pos_pe, self.dim, word_steps(self.dim), 2).to(self.kind)
        for turn, block in zip(self.noise_repo_layers, self.noise_refiner): h = block(h, turn(h), time)
        h = torch.cat([h, picture.expand(len(z), -1, -1), self.cam_refiner(cam).to(self.kind)], 1)
        for turn, block in zip(self.repo_layers, self.blocks): h = torch.utils.checkpoint.checkpoint(lambda h, turn=turn, block=block: block(h, turn(h), time), h, use_reentrant=False) if self.save else block(h, turn(h), time)
        shift, scale = (self.shift_table + e[:, None]).chunk(2, 1); end = lambda x: F.layer_norm(x.float(), x.shape[-1:]) * (1 + scale) + shift; return self.out_layer(end(h[:, :WORDS])), self.cam_out_layer(end(h[:, -1:]))


class PlaceBlock(nn.Module):
    def __init__(self, dim, heads): super().__init__(); self.norm1, self.norm2 = Norm(dim, 1e-6, False), Norm(dim, 1e-6, False); self.cross_attn, self.mlp = Attend(dim, heads, WORD), Mlp(dim, 4 * dim, dim)

    def forward(self, x, time, z): a, b, c, d, e, f = time.chunk(6, 1); x = x + self.cross_attn(shifted(x, self.norm1, a, b), z) * c[:, None]; return x + self.mlp(shifted(x, self.norm2, d, e)) * f[:, None]


class Places(nn.Module):
    """Where is the surface? Cuts space into 8 parts, again and again, and says how the points divide over them."""

    def __init__(self, dim=1024, heads=16, blocks=4):
        super().__init__(); self.in_proj, self.input_layer, self.out_proj = nn.Linear(3, dim), nn.Linear(dim, dim), nn.Linear(dim, 8); self.l_embedder, self.adaLN_modulation = Clock(dim, 1024, 2 * math.pi), nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim)); self.blocks = nn.ModuleList(PlaceBlock(dim, heads) for _ in range(blocks)); self.dim = dim

    def forward(self, x, level, z):
        kind = self.blocks[0].mlp.mlp[0].weight.dtype; h = self.input_layer(self.in_proj(x) + waves(x, self.dim, point_steps(self.dim), 1)).to(kind); time = self.adaLN_modulation(self.l_embedder(level)).to(kind); z = z.to(kind)
        for b in self.blocks: h = b(h, time, z)
        return self.out_proj(F.layer_norm(h.float(), h.shape[-1:]))

    @torch.no_grad()
    def find(self, z, n, levels=8, seed=0):
        """n points on the surface, (1, n, 3) in 0..1."""
        dev = z.device; g = torch.Generator().manual_seed(seed); at, count = torch.zeros(1, 3, dtype=torch.long), torch.tensor([n]); child = torch.tensor([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)])
        for l in range(1, levels + 1):
            p = self(((at.float() + .5) / 2 ** (l - 1))[None].to(dev), torch.tensor([2. ** l], device=dev), z)[0].float().softmax(-1).cpu().cumsum(-1)
            who = torch.repeat_interleave(torch.arange(len(at)), count); i = torch.arange(n) - (count.cumsum(0) - count)[who]; u = (torch.rand(len(at), generator=g)[who] + i) / count[who]; which = (p[who] < u[:, None]).sum(-1).clamp(max=7)
            new = torch.bincount(8 * who + which, minlength=8 * len(at)); at = (2 * at[:, None] + child).flatten(0, 1)[new > 0]; count = new[new > 0]
        at = torch.repeat_interleave(at, count, 0).float(); return ((at + torch.rand(at.shape, generator=g)) / 2 ** levels)[None].to(dev)


class LookBlock(nn.Module):
    def __init__(self, dim, heads): super().__init__(); self.norm1, self.norm2, self.norm3 = Norm(dim, 1e-6, False), Norm(dim, 1e-6), Norm(dim, 1e-6, False); self.self_attn, self.cross_attn, self.mlp = Attend(dim, heads), Attend(dim, heads, WORD), Mlp(dim, 4 * dim, dim)

    def forward(self, x, z): x = x + self.self_attn(self.norm1(x)); x = x + self.cross_attn(self.norm2(x), z); return x + self.mlp(self.norm3(x))


class Looks(nn.Module):
    """32 splats around each point: where exactly, what colour, how large, turned how, how solid."""
    EACH, PARTS = 32, dict(place=3, colour=3, size=3, turn=4, solid=1, spread=1)

    def __init__(self, dim=1024, heads=16, blocks=16):
        super().__init__(); self.in_proj, self.input_layer, self.out_proj = nn.Linear(3, dim), nn.Linear(dim, dim), nn.Linear(dim, self.EACH * sum(self.PARTS.values())); self.blocks = nn.ModuleList(LookBlock(dim, heads) for _ in range(blocks)); self.dim = dim
        self.register_buffer("points_offset_perturbation", torch.zeros(self.EACH, 3)); self.register_buffer("base_offset_scale", torch.zeros(()))

    def forward(self, x, z):
        """x: (1, n, 3) from Places. Returns a scene for splat_draw: the object stands on z, inside -.5 to .5."""
        kind = self.blocks[0].mlp.mlp[0].weight.dtype; h = self.input_layer(self.in_proj(x) + waves(x, self.dim, point_steps(self.dim), 1)).to(kind); z = z.to(kind)
        for b in self.blocks: h = b(h, z)
        o = self.out_proj(F.layer_norm(h.float(), h.shape[-1:]))[0].split([self.EACH * n for n in self.PARTS.values()], -1); o = {k: v.unflatten(-1, (self.EACH, n)) for (k, n), v in zip(self.PARTS.items(), o)}
        place = x[0, :, None] + torch.tanh(o["place"] + self.points_offset_perturbation) * .75 * F.softplus(o["spread"] + self.base_offset_scale); inv = math.log(math.expm1(.004)); size = (F.softplus(o["size"] + inv) ** 2 + .0009 ** 2) ** .5
        turn = F.normalize(.1 * o["turn"] + torch.tensor([1., 0, 0, 0], device=x.device), dim=-1); scene = dict(place=place - .5, size=size, turn=turn, colour=(.5 + .28209479177387814 * o["colour"]).clamp(0, 1), solid=torch.sigmoid(o["solid"] - math.log(9)))
        return {k: v.flatten(0, 1).squeeze(-1) if k == "solid" else v.flatten(0, 1) for k, v in scene.items()}


class Eyes(nn.Module):
    """The two networks that look at the picture: DINOv3 ViT-H+ and the encoder of the FLUX.2 VAE."""

    def __init__(self, folder):
        from safetensors.torch import load_file
        from transformers import DINOv3ViTConfig, DINOv3ViTModel
        from restore_sd import Half
        super().__init__(); folder = Path(folder); w = load_file(folder / "dinov3" / "model.safetensors")
        with torch.device("meta"): self.dino = DINOv3ViTModel(DINOv3ViTConfig(**{k: v for k, v in json.loads((folder / "dinov3" / "config.json").read_text()).items() if k not in ("architectures", "transformers_version", "torch_dtype")}))
        names = set(self.dino.state_dict()); w = {next(n for n in (k, "model." + k) if n in names): v.to(torch.bfloat16) for k, v in w.items()}; missing = names - set(w); assert not missing, missing
        self.dino.load_state_dict(w, assign=True)
        for k, m in self.dino.named_children():
            if "rot" in k or "rope" in k: setattr(self.dino, k, type(m)(self.dino.config))  # it has no weights, only fixed numbers
        v = load_file(folder / "vae" / "model.safetensors"); self.vae = Half(True); self.vae.conv_out, self.quant = nn.Conv2d(512, 64, 3, 1, 1), nn.Conv2d(64, 64, 1); got = {}
        for k, t in v.items():
            if k.endswith((".scales", ".biases")) or k.startswith("bn."): continue
            if t.dtype == torch.uint32: s, b = v[k[:-6] + "scales"].float(), v[k[:-6] + "biases"].float(); t = (t.contiguous().view(torch.uint8).view(len(t), s.shape[1], -1) * s[..., None] + b[..., None]).flatten(1)  # stored in 8 bits
            elif t.ndim == 4: t = t.permute(0, 3, 1, 2)
            got[k.replace(".to_out.", ".to_out.0.")] = t.float()
        self.vae.load_state_dict({k[8:]: t for k, t in got.items() if k.startswith("encoder.")}); self.quant.load_state_dict({k[11:]: t for k, t in got.items() if k.startswith("quant_conv.")})
        self.register_buffer("mean", v["bn.running_mean"].float()[None, :, None, None]); self.register_buffer("wide", (v["bn.running_var"].float() + 1e-4)[None, :, None, None] ** .5)
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, x):
        """x: (B, 3, 1024, 1024) in 0..1. Returns what and how, for Denoiser.picture."""
        m, s = (torch.tensor(v, device=x.device)[None, :, None, None] for v in ((.485, .456, .406), (.229, .224, .225))); what = self.dino(pixel_values=((x.float() - m) / s).to(torch.bfloat16)).last_hidden_state.float()
        how = self.quant(self.vae(x.to(self.quant.weight.dtype) * 2 - 1))[:, :32].float(); how = (F.pixel_unshuffle(how, 2) - self.mean) / self.wide; how = how.flatten(2).transpose(1, 2)
        return F.layer_norm(what, what.shape[-1:]), F.pad(how, (0, 0, what.shape[1] - how.shape[1], 0))


def load(net, file, kind=torch.float16):
    """A network with its weights. The blocks go to kind, the small layers around them stay exact."""
    from safetensors.torch import load_file
    with torch.device("meta"): n = net()
    n.load_state_dict(load_file(file), assign=True)
    for k, m in n.named_modules():
        if isinstance(m, nn.Linear) and any(s in k for s in ("blocks.", "refiner.")) and not k.startswith("cam_"): m.to(kind)
    return n.requires_grad_(False).eval()


class Small(nn.Module):
    """A frozen layer plus a small trained one, for quick steps without guidance. With scale 0 only the frozen layer works."""

    def __init__(self, base, rank):
        super().__init__(); self.base, self.scale = base, 0.; self.fast_A, self.fast_B = nn.Parameter(torch.zeros(rank, base.in_features)), nn.Parameter(torch.zeros(base.out_features, rank))

    def forward(self, x): return self.base(x) + (((x.to(self.fast_A.dtype) @ self.fast_A.T) @ self.fast_B.T).to(x.dtype) * self.scale if self.scale else 0)


def add_small(net, rank=32):
    for block in (*net.noise_refiner, *net.context_refiner, *net.blocks):
        for m, k in ((block.attn, "qkv"), (block.attn, "out"), (block.mlp.mlp, "0"), (block.mlp.mlp, "2")): setattr(m, k, Small(getattr(m, k), rank))
    return net
