"""Stable Diffusion 2.1 (UNet and VAE) as a one-step detail model, with the OSEDiff weights merged in.

The layer names are the ones of the published files, so these load without another library.

usage: restore_sd.py SD_FOLDER osediff.pkl detail.pt      join the published files into one, ready for train_restore.py detail
"""
import math, sys

import torch
import torch.nn as nn
import torch.nn.functional as F

norm = lambda c, eps=1e-5: nn.GroupNorm(32, c, eps)


class Res(nn.Module):
    def __init__(self, a, b, t=1280, eps=1e-5):
        super().__init__()
        self.norm1, self.conv1, self.norm2, self.conv2 = norm(a, eps), nn.Conv2d(a, b, 3, 1, 1), norm(b, eps), nn.Conv2d(b, b, 3, 1, 1)
        if t: self.time_emb_proj = nn.Linear(t, b)
        if a != b: self.conv_shortcut = nn.Conv2d(a, b, 1)

    def forward(self, x, t=None):
        h = self.conv1(F.silu(self.norm1(x)))
        if t is not None: h = h + self.time_emb_proj(F.silu(t))[:, :, None, None]
        return self.conv2(F.silu(self.norm2(h))) + (self.conv_shortcut(x) if hasattr(self, "conv_shortcut") else x)


class Attention(nn.Module):
    def __init__(self, c, ctx=None, heads=1, bias=False):
        super().__init__()
        self.heads = heads; self.to_q, self.to_k, self.to_v = nn.Linear(c, c, bias), nn.Linear(ctx or c, c, bias), nn.Linear(ctx or c, c, bias)
        self.to_out = nn.ModuleList([nn.Linear(c, c)])

    def forward(self, x, ctx=None):
        ctx = x if ctx is None else ctx; q, k, v = (f(z).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f, z in ((self.to_q, x), (self.to_k, ctx), (self.to_v, ctx)))
        return self.to_out[0](F.scaled_dot_product_attention(q.contiguous(), k.contiguous(), v.contiguous()).transpose(1, 2).flatten(2))


class Gate(nn.Module):
    def __init__(self, c): super().__init__(); self.proj = nn.Linear(c, c * 8)

    def forward(self, x): a, b = self.proj(x).chunk(2, -1); return a * F.gelu(b)


class Feed(nn.Module):
    def __init__(self, c): super().__init__(); self.net = nn.ModuleList([Gate(c), nn.Identity(), nn.Linear(c * 4, c)])

    def forward(self, x): return self.net[2](self.net[0](x))


class Layer(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.norm1, self.attn1, self.norm2, self.attn2, self.norm3, self.ff = nn.LayerNorm(c), Attention(c, None, heads), nn.LayerNorm(c), Attention(c, 1024, heads), nn.LayerNorm(c), Feed(c)

    def forward(self, x, ctx):
        x = x + self.attn1(self.norm1(x)); x = x + self.attn2(self.norm2(x), ctx); return x + self.ff(self.norm3(x))


class Transformer(nn.Module):
    def __init__(self, c, heads):
        super().__init__()
        self.norm, self.proj_in, self.transformer_blocks, self.proj_out = norm(c, 1e-6), nn.Linear(c, c), nn.ModuleList([Layer(c, heads)]), nn.Linear(c, c)

    def forward(self, x, ctx):
        h, w = x.shape[2:]; y = self.proj_in(self.norm(x).flatten(2).transpose(1, 2))
        return x + self.proj_out(self.transformer_blocks[0](y, ctx)).transpose(1, 2).unflatten(2, (h, w))


class Sample(nn.Module):
    def __init__(self, c, up, pad=1): super().__init__(); self.up, self.pad = up, pad; self.conv = nn.Conv2d(c, c, 3, 1 if up else 2, 1 if up else pad)

    def forward(self, x):
        if self.up: x = F.interpolate(x, scale_factor=2.0, mode="nearest")
        elif not self.pad: x = F.pad(x, (0, 1, 0, 1))
        return self.conv(x)


class Stage(nn.Module):
    """One block of the UNet or VAE. pairs: (in, out) of each Res."""

    def __init__(self, pairs, heads=0, down=False, up=False, t=1280, eps=1e-5):
        super().__init__(); c = pairs[-1][1]; self.resnets = nn.ModuleList([Res(a, b, t, eps) for a, b in pairs])
        if heads: self.attentions = nn.ModuleList([Transformer(c, heads) for _ in pairs])
        if down: self.downsamplers = nn.ModuleList([Sample(c, False, 1 if t else 0)])
        if up: self.upsamplers = nn.ModuleList([Sample(c, True)])


class Middle(nn.Module):
    def __init__(self, c, heads): super().__init__(); self.resnets = nn.ModuleList([Res(c, c), Res(c, c)]); self.attentions = nn.ModuleList([Transformer(c, heads)])


class Time(nn.Module):
    def __init__(self): super().__init__(); self.linear_1, self.linear_2 = nn.Linear(320, 1280), nn.Linear(1280, 1280)

    def forward(self, t):
        f = torch.exp(-math.log(10000) * torch.arange(160, device=t.device).float() / 160) * t.float()[:, None]
        return self.linear_2(F.silu(self.linear_1(torch.cat([f.cos(), f.sin()], -1).to(self.linear_1.weight.dtype))))


class UNet(nn.Module):
    def __init__(self, ch=(320, 640, 1280, 1280), heads=(5, 10, 20, 0)):
        super().__init__(); n = len(ch); self.conv_in, self.time_embedding = nn.Conv2d(4, ch[0], 3, 1, 1), Time(); skips = [ch[0]]; self.down_blocks = nn.ModuleList(); a = ch[0]
        for i, c in enumerate(ch):
            self.down_blocks.append(Stage([(a, c), (c, c)], heads[i], down=i < n - 1)); skips += [c, c] + ([c] if i < n - 1 else []); a = c
        self.mid_block = Middle(ch[-1], 20); self.up_blocks = nn.ModuleList()
        for i, c in enumerate(ch[::-1]):
            pairs = []
            for _ in range(3): pairs.append((a + skips.pop(), c)); a = c
            self.up_blocks.append(Stage(pairs, heads[::-1][i], up=i < n - 1))
        self.conv_norm_out, self.conv_out = norm(ch[0]), nn.Conv2d(ch[0], 4, 3, 1, 1)

    def forward(self, x, t, ctx):
        t = self.time_embedding(t); x = self.conv_in(x); kept = [x]
        for b in self.down_blocks:
            for i, r in enumerate(b.resnets):
                x = r(x, t); x = b.attentions[i](x, ctx) if hasattr(b, "attentions") else x; kept.append(x)
            if hasattr(b, "downsamplers"): x = b.downsamplers[0](x); kept.append(x)
        m = self.mid_block; x = m.resnets[1](m.attentions[0](m.resnets[0](x, t), ctx), t)
        for b in self.up_blocks:
            for i, r in enumerate(b.resnets):
                x = r(torch.cat([x, kept.pop()], 1), t); x = b.attentions[i](x, ctx) if hasattr(b, "attentions") else x
            if hasattr(b, "upsamplers"): x = b.upsamplers[0](x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class Look(Attention):
    def __init__(self, c): super().__init__(c, None, 1, True); self.group_norm = norm(c, 1e-6)

    def forward(self, x): h, w = x.shape[2:]; return x + super().forward(self.group_norm(x).flatten(2).transpose(1, 2)).transpose(1, 2).unflatten(2, (h, w))


class Core(nn.Module):
    def __init__(self, c): super().__init__(); self.resnets = nn.ModuleList([Res(c, c, 0, 1e-6), Res(c, c, 0, 1e-6)]); self.attentions = nn.ModuleList([Look(c)])

    def forward(self, x): return self.resnets[1](self.attentions[0](self.resnets[0](x)))


class Half(nn.Module):
    """The encoder or the decoder of the VAE."""

    def __init__(self, encode, ch=(128, 256, 512, 512)):
        super().__init__(); self.encode = encode; order = ch if encode else ch[::-1]; a = order[0]; blocks = nn.ModuleList()
        self.conv_in = nn.Conv2d(3 if encode else 4, a, 3, 1, 1)
        for i, c in enumerate(order): blocks.append(Stage([(a, c)] + [(c, c)] * (1 if encode else 2), 0, encode and i < 3, not encode and i < 3, 0, 1e-6)); a = c
        setattr(self, "down_blocks" if encode else "up_blocks", blocks); self.mid_block = Core(512); self.conv_norm_out, self.conv_out = norm(a, 1e-6), nn.Conv2d(a, 8 if encode else 3, 3, 1, 1)

    def forward(self, x):
        x = self.conv_in(x)
        if not self.encode: x = self.mid_block(x)
        for b in self.down_blocks if self.encode else self.up_blocks:
            for r in b.resnets: x = r(x)
            for s in getattr(b, "downsamplers", getattr(b, "upsamplers", [])): x = s(x)
        if self.encode: x = self.mid_block(x)
        return self.conv_out(F.silu(self.conv_norm_out(x)))


class VAE(nn.Module):
    def __init__(self): super().__init__(); self.encoder, self.decoder = Half(True), Half(False); self.quant_conv, self.post_quant_conv = nn.Conv2d(8, 8, 1), nn.Conv2d(4, 4, 1)

    def to_latent(self, x): return self.quant_conv(self.encoder(x))[:, :4] * 0.18215

    def to_picture(self, z): return self.decoder(self.post_quant_conv(z / 0.18215))


ALPHA = torch.cumprod(1 - torch.linspace(0.00085 ** .5, 0.012 ** .5, 1000) ** 2, 0)[-1].item()


class Detail(nn.Module):
    """One step from a blurry picture (0..1) to one with believable detail."""

    def __init__(self): super().__init__(); self.unet, self.vae = UNet(), VAE(); self.register_buffer("words", torch.zeros(1, 77, 1024))

    def forward(self, x): return (one_step(self, x).float() / 2 + .5).clamp(0, 1)


def one_step(net, x, at=None):
    """at: turn only this 32 x 32 part of the latent into a picture (for training). Returns -1..1."""
    z = net.vae.to_latent(x * 2 - 1); e = net.unet(z, torch.full((len(x),), 999, device=x.device), net.words.expand(len(x), -1, -1))
    z = (z - (1 - ALPHA) ** .5 * e) / ALPHA ** .5
    return net.vae.to_picture(z if at is None else z[:, :, at[0]:at[0] + 32, at[1]:at[1] + 32])


def merge(folder, addon, out):
    """folder: stable-diffusion-2-1-base with unet, vae, text_encoder and tokenizer. addon: osediff.pkl of OSEDiff."""
    from safetensors.torch import load_file
    from transformers import CLIPTextModel, CLIPTokenizer

    def add(w, l, skip=()):  # adds the small LoRA layers to the full ones
        w.update({k.replace(".base_layer", ""): v.half() for k, v in l.items() if ".base_layer." in k})
        for k, a in l.items():
            if ".lora_A." not in k: continue
            name, kind = k.split(".lora_A."); kind = kind.split(".")[0]
            if kind in skip: continue
            b, a = l[f"{name}.lora_B.{kind}.weight"].float(), a.float()
            d = torch.einsum("or,rihw->oihw", b[:, :, 0, 0], a) if a.ndim == 4 else b @ a
            w[name + ".weight"] = (w[name + ".weight"].float() + 2 * d).half()  # 2 = alpha 8 / rank 4

    o = torch.load(addon, map_location="cpu", weights_only=True)
    u, v = (load_file(f"{folder}/{k}/diffusion_pytorch_model.fp16.safetensors") for k in ("unet", "vae"))
    new = {"query": "to_q", "key": "to_k", "value": "to_v", "proj_attn": "to_out.0"}
    v = {".".join(new.get(p, p) for p in k.split(".")): t for k, t in v.items()}
    add(u, o["state_dict_unet"]); add(v, o["state_dict_vae"], ("default_decoder",))
    v = {k: t.flatten(1) if ".to_" in k and t.ndim == 4 else t for k, t in v.items()}
    net = Detail(); net.unet.load_state_dict(u); net.vae.load_state_dict(v)
    text = CLIPTextModel.from_pretrained(f"{folder}/text_encoder", variant="fp16", torch_dtype=torch.float32)
    words = CLIPTokenizer.from_pretrained(f"{folder}/tokenizer")("cute yellow cartoon character, 3D render, smooth soft skin, clean, sharp, high quality, high resolution", max_length=77, padding="max_length", truncation=True, return_tensors="pt")
    with torch.no_grad(): net.words.copy_(text(words.input_ids)[0])
    torch.save(net.half().state_dict(), out)


if __name__ == "__main__": merge(*sys.argv[1:4]) if len(sys.argv) == 4 else print(__doc__)
