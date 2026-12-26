"""Stable Diffusion 2.1 that also sees a hint picture and a mask, for transform.py."""
import torch
import torch.nn as nn

from restore_sd import VAE, UNet


def load_vae(folder, dev, kind=torch.float32):
    from safetensors.torch import load_file
    new = {"query": "to_q", "key": "to_k", "value": "to_v", "proj_attn": "to_out.0"}
    v = {".".join(new.get(p, p) for p in k.split(".")): t for k, t in load_file(f"{folder}/vae/diffusion_pytorch_model.fp16.safetensors").items()}
    net = VAE(); net.load_state_dict({k: (t.flatten(1) if ".to_" in k and t.ndim == 4 else t).float() for k, t in v.items()}); return net.to(dev, kind).eval().requires_grad_(False)


def load_unet(folder):
    from safetensors.torch import load_file
    with torch.device("meta"): net = UNet()
    net.load_state_dict(load_file(f"{folder}/unet/diffusion_pytorch_model.fp16.safetensors"), assign=True); return net.requires_grad_(False)


class Lora(nn.Module):
    """A frozen layer plus a small trained one."""

    def __init__(self, layer, rank):
        super().__init__(); self.layer = layer; conv = isinstance(layer, nn.Conv2d); o, i = layer.weight.shape[:2]; self.scale = 1.
        self.a = nn.Conv2d(i, rank, layer.kernel_size, layer.stride, layer.padding, bias=False) if conv else nn.Linear(i, rank, bias=False)
        self.b = nn.Conv2d(rank, o, 1, bias=False) if conv else nn.Linear(rank, o, bias=False)
        nn.init.normal_(self.a.weight, std=1 / rank); nn.init.zeros_(self.b.weight)

    def forward(self, x): return self.layer(x) + self.scale * self.b(self.a(x))


class HintIn(nn.Module):
    """The UNet's first layer, which also takes the hint picture (4 channels) and the mask (1)."""

    def __init__(self, layer): super().__init__(); self.layer = layer; self.more = nn.Conv2d(5, layer.weight.shape[0], 3, 1, 1); nn.init.zeros_(self.more.weight); nn.init.zeros_(self.more.bias)

    def forward(self, x): return self.layer(x[:, :4]) + self.more(x[:, 4:])


def add_parts(unet, rank=32, conv_rank=16):
    """Freezes nothing and trains nothing by itself: adds the new layers. Returns the unet."""
    for name, m in list(unet.named_modules()):
        for k, c in list(m.named_children()):
            if isinstance(m, Lora) or "time_emb" in f"{name}.{k}" or k in ("conv_in", "conv_out"): continue
            if isinstance(c, nn.Linear): setattr(m, k, Lora(c, rank))
            elif isinstance(c, nn.Conv2d): setattr(m, k, Lora(c, conv_rank))
    unet.conv_in = HintIn(unet.conv_in); return unet


@torch.no_grad()
def merge_parts(unet):
    """Adds the small trained layers into the big ones: the same pictures, drawn faster."""
    for m in list(unet.modules()):
        for k, c in list(m.named_children()):
            if not isinstance(c, Lora): continue
            w = c.layer.weight; a, b = c.a.weight.float(), c.b.weight.float()
            w.data = (w.float() + (torch.einsum("or,rihw->oihw", b[:, :, 0, 0], a) if a.ndim == 4 else b @ a)).to(w.dtype); setattr(m, k, c.layer)
    return unet


def new_state(unet): return {k: v for k, v in unet.state_dict().items() if ".a." in k or ".b." in k or ".more." in k}
