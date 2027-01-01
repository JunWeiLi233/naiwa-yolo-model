"""The networks of the transform student. Cut2 finds the subject (cut.onnx, trained by train_student_cut.py), Paint3 paints it as 奶蛙 (paint.onnx, train_student_paint.py). The finished .onnx files do not need this.

The painter grew in three steps, and each begins with the weights of the one before: Paint is the first, hazy one (train_student_transform.py paint), Paint2 is crisp (train_student_paint.py train and mix), Paint3 is also told what the subject is (train_student_paint.py more). Judge, Sees, Judges and the helpers of Paint3 (Dino, Again) are only for training.
"""
import os
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------- finding

class Layer(nn.Module):
    """One block of DINOv2 (the same names and the same work as similar.Block). away: how often it is left out for a picture while learning."""
    def __init__(self, d=384, heads=6, away=0.):
        super().__init__(); L = nn.Linear; self.heads, self.away, self.norm1, self.norm2 = heads, away, nn.LayerNorm(d, 1e-6), nn.LayerNorm(d, 1e-6); self.q, self.k, self.v, self.o, self.fc1, self.fc2 = L(d, d), L(d, d), L(d, d), L(d, d), L(d, 4 * d), L(4 * d, d); self.scale1, self.scale2 = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))

    def rest(self, x): return x if not self.training or not self.away else x * (torch.rand(x.shape[0], 1, 1, device=x.device) >= self.away).to(x.dtype) / (1 - self.away)

    def forward(self, x):
        b, n, d = x.shape; y = self.norm1(x); q, k, v = (f(y).view(b, n, self.heads, d // self.heads).transpose(1, 2) for f in (self.q, self.k, self.v))
        x = x + self.rest(self.scale1 * self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))); return x + self.rest(self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x)))))


def known(blocks, places):
    """The weights of DINOv2-small for `blocks` blocks and places x places patches of 16 pixels. Its own patches have 14 pixels: the new ones give exactly what the old ones would see in the picture made smaller to 14/16."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    from transformers import AutoModel
    old = AutoModel.from_pretrained("facebook/dinov2-small").state_dict(); new = {}
    for k, v in old.items():
        if "mask_token" in k or k.startswith("encoder.layer.") and int(k.split(".")[2]) >= blocks: continue
        for a, b in (("embeddings.cls_token", "cls"), ("embeddings.position_embeddings", "pos"), ("embeddings.patch_embeddings.projection", "patch"), ("encoder.layer.", "blocks."), ("attention.", ""), ("_proj", ""), ("layer_scale1.lambda1", "scale1"), ("layer_scale2.lambda1", "scale2"), ("mlp.", ""), ("layernorm", "norm")): k = k.replace(a, b)
        new[k] = v
    R = F.interpolate(torch.eye(16)[None], size=14, mode="linear", align_corners=False)[0].T     # (14, 16): how 16 pixels become 14
    w = torch.einsum("ocij,iy,jx->ocyx", new["patch.weight"], R, R); new["patch.weight"] = torch.cat([w, torch.zeros_like(w[:, :1])], 1)       # the fourth channel, the box, begins without a say
    p = new["pos"]; g = p[:, 1:].reshape(1, 37, 37, -1).permute(0, 3, 1, 2); new["pos"] = torch.cat([p[:, :1], F.interpolate(g, size=(places, places), mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)], 1); return new


class Cut2(nn.Module):
    """Where the subject is. Two bodies look at the picture: the first 9 blocks of DINOv2-small, which know what belongs together, at 24 x 24 places; and the first 5 layers of YOLO11s, which see fine edges. A small U-Net joins them.

    x: RGB 0..1 and a fourth channel that says which part is asked for: 1 inside the box, -1 outside, 0 everywhere = the whole picture.
    Gives the mask (as large as the picture), and at a quarter of the size maps of eyes, noses and heads, their widths and heights (log, in parts of the picture's side), glass and wheels of a car; and what the subject is, one of the words.
    The mask is made twice: roughly, from what DINOv2 knows (at a quarter of the size), and then changed by the fine part. all=True gives the rough one too, for learning.
    """
    KEEP = {0: 32, 2: 128, 4: 256}      # YOLO layer: channels, at 1/2, 1/4 and 1/8 of the size

    def __init__(self, words, weights="yolo11s.pt", blocks=9, tap=(3, 6, 9), side=384, c=(48, 64, 128), away=.1, learned=True):
        super().__init__()
        from ultralytics import YOLO
        self.places, self.tap = side // 16, tap; self.cls = nn.Parameter(torch.zeros(1, 1, 384)); self.pos = nn.Parameter(torch.zeros(1, 1 + self.places ** 2, 384)); self.patch = nn.Conv2d(4, 384, 16, 16); self.blocks = nn.ModuleList(Layer(away=away * i / max(1, blocks - 1)) for i in range(blocks)); self.norm = nn.LayerNorm(384, 1e-6)
        if learned: self.load_state_dict(known(blocks, self.places), strict=False)
        self.register_buffer("mean", torch.tensor([.485, .456, .406, 0.]).view(1, 4, 1, 1), False); self.register_buffer("std", torch.tensor([.229, .224, .225, 1.]).view(1, 4, 1, 1), False)
        self.body = YOLO(weights).model.float().model[:5].requires_grad_(True); first = self.body[0].conv; more = nn.Conv2d(4, first.out_channels, 3, 2, 1, bias=False)     # the file has its weights locked: without requires_grad_ they would never learn, and nothing would say so
        with torch.no_grad(): more.weight.zero_(); more.weight[:, :3] = first.weight
        self.body[0].conv = more; pair = lambda a, b, k=1: nn.Sequential(nn.Conv2d(a, b, k, 1, k // 2, bias=False), nn.BatchNorm2d(b), nn.SiLU()); two = lambda a, b: nn.Sequential(pair(a, b, 3), pair(b, b, 3))
        self.taps = nn.ModuleList(nn.LayerNorm(384, 1e-6) for _ in tap); self.s16, self.j16 = pair(384 * len(tap), c[2]), two(c[2], c[2]); self.rough = nn.Conv2d(c[2], 16, 1)
        self.s8, self.j8 = pair(256, c[1]), two(c[1] + c[2], c[1]); self.s4, self.j4 = pair(128, c[0]), two(c[0] + c[1], c[0]); self.fine = pair(32 + c[0], 32, 3); self.mask = nn.Conv2d(32, 4, 3, 1, 1); nn.init.zeros_(self.mask.weight); nn.init.zeros_(self.mask.bias)
        self.find = nn.Sequential(pair(c[0], c[0], 3), nn.Conv2d(c[0], 10, 1)); self.what = nn.Sequential(nn.Dropout(.2), nn.Linear(2 * 384 + c[2], words))
        nn.init.constant_(self.find[-1].bias[:3], -4.); nn.init.constant_(self.find[-1].bias[3:9], -2.); self.register_buffer("limit", torch.zeros(3))     # limit: set after training, so that .5 is the best limit for eye, nose and head
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d): m.eps, m.momentum = 1e-3, .03
            if isinstance(m, nn.SiLU): m.inplace = False

    def groups(self, lr, slow=.08, less=.85, decay=.05):
        """What learns how fast: new parts at full speed, YOLO at a quarter, DINOv2 very slowly, and its first blocks slowest: it knows more than our few pictures can teach. Norms, biases and scales are not pulled to zero."""
        out = {}; n = len(self.blocks)
        for k, p in self.named_parameters():
            speed = slow * less ** (n - 1 - int(k.split(".")[1])) if k.startswith("blocks.") else slow * less ** n if k.split(".")[0] in ("cls", "pos", "patch") else slow if k.startswith("norm.") else .25 if k.startswith("body.") else 1.; pull = decay if p.ndim > 1 and k not in ("cls", "pos") else 0.
            out.setdefault((speed, pull), []).append(p)
        return [dict(params=v, k=s, lr=lr * s, weight_decay=w) for (s, w), v in out.items()]

    def forward(self, x, all=False):
        b, n = x.shape[0], self.places; h = torch.cat([self.cls.expand(b, -1, -1), self.patch((x - self.mean) / self.std).flatten(2).transpose(1, 2)], 1) + self.pos; seen = []
        for i, block in enumerate(self.blocks):
            h = block(h)
            if i + 1 in self.tap: seen.append(self.taps[len(seen)](h[:, 1:]))
        h = self.norm(h); t = h[:, 1:].transpose(1, 2).reshape(b, 384, n, n); kept = []; f = x
        for i, layer in enumerate(self.body):
            f = layer(f)
            if i in self.KEEP: kept.append(f)
        up = lambda a: F.interpolate(a, scale_factor=2., mode="nearest"); e = self.j16(self.s16(torch.cat(seen, 2).transpose(1, 2).reshape(b, -1, n, n))); rough = F.pixel_shuffle(self.rough(e), 4)
        w = F.avg_pool2d(rough.sigmoid(), 4).detach(); mean = lambda a: (a * w).sum((2, 3)) / (w.sum((2, 3)) + .02 * n * n); say = self.what(torch.cat([h[:, 0], mean(t), mean(e)], 1))
        e = self.j8(torch.cat([self.s8(kept[2]), up(e)], 1)); e = self.j4(torch.cat([self.s4(kept[1]), up(e)], 1)); f = self.find(e); m = F.interpolate(rough, scale_factor=4., mode="bilinear", align_corners=False) + F.pixel_shuffle(self.mask(self.fine(torch.cat([kept[0], up(e)], 1))), 2)
        out = m, f[:, :3] - self.limit.view(1, 3, 1, 1), f[:, 3:9], f[:, 9:], say; return (*out, rough) if all else out


class CutOut(nn.Module):
    """Cut2 as it is stored in the file: every answer from 0 to 1."""
    def __init__(self, net): super().__init__(); self.net = net

    def forward(self, x): m, at, size, glass, what = self.net(x); return m.sigmoid(), at.sigmoid(), size.exp(), glass.sigmoid(), what.softmax(-1)


# ---------------------------------------------------------------- painting

class Block(nn.Module):
    """Two layers that change a picture a little. The norms make it learn faster and keep it calm: in a short trial it was a tenth closer to the teacher than without them."""
    def __init__(self, c, d=1): super().__init__(); self.n, self.m, self.a, self.b = nn.GroupNorm(8, c), nn.GroupNorm(8, c), nn.Conv2d(c, c, 3, 1, d, d), nn.Conv2d(c, c, 3, 1, 1); nn.init.zeros_(self.b.weight); nn.init.zeros_(self.b.bias)

    def forward(self, x): return x + self.b(F.silu(self.m(self.a(F.silu(self.n(x))))))


class Around(nn.Module):
    """Lets every place see all others: is this leg the left one, where is the belly?"""
    def __init__(self, c, heads=6): super().__init__(); self.norm = nn.GroupNorm(1, c); self.ask, self.out, self.heads = nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads; nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):
        b, c, h, w = x.shape; q, k, v = self.ask(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, h * w).transpose(-1, -2).unbind(1)
        return x + self.out(F.scaled_dot_product_attention(q, k, v).transpose(-1, -2).reshape(b, c, h, w))


class Paint(nn.Module):
    """The first painter. One look, one picture. x: the painted start, the hint, the original (RGB 0..1 each) and the mask, 10 channels, sides that divide by 32. Gives the start plus a learned change.

    The first 7 layers of YOLO11s look at the original and tell the painter what is an ear, a leg or a belly: a thousand examples are too few to learn that from nothing.
    """
    KNOWS = {2: 128, 4: 256, 6: 256}        # YOLO layer: channels, at 1/4, 1/8 and 1/16 of the size

    def __init__(self, weights="yolo11s.pt", ch=(48, 96, 192, 288), down=(1, 1, 2), middle=3, up=(1, 2, 2)):
        super().__init__()
        from ultralytics import YOLO
        self.body = YOLO(weights).model.float().model[:7].requires_grad_(True); self.know = nn.ModuleList(nn.Conv2d(a, b, 1) for a, b in zip(self.KNOWS.values(), ch[1:]))
        for m in self.know: nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        for m in self.body.modules():
            if isinstance(m, nn.SiLU): m.inplace = False
        self.first = nn.Conv2d(40, ch[0], 3, 1, 1); self.down = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(k)]) for c, k in zip(ch, down)); self.shrink = nn.ModuleList(nn.Conv2d(a, b, 2, 2) for a, b in zip(ch, ch[1:]))
        self.middle = nn.Sequential(*[m for i in range(middle) for m in ([Block(ch[-1], (1, 2)[i % 2])] + [Around(ch[-1])] * (i % 2))])
        self.grow = nn.ModuleList(nn.Conv2d(b, a * 4, 1) for a, b in zip(ch, ch[1:])); self.up = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(k)]) for c, k in zip(ch, up)); self.last = nn.Conv2d(ch[0], 12, 3, 1, 1); nn.init.zeros_(self.last.weight); nn.init.zeros_(self.last.bias); self.train()

    def train(self, on=True):
        """The averages inside YOLO stay as they are: a few pictures at a time would spoil them."""
        super().train(on); self.body.eval(); return self

    def way_down(self, x):
        """Up to the middle: the picture at 1/16 of its size, and what each size on the way looked like."""
        h, kept, seen, f = self.first(F.pixel_unshuffle(x, 2) * 2 - 1), [], [], x[:, 6:9]
        for i, layer in enumerate(self.body):
            f = layer(f)
            if i in self.KNOWS: seen.append(f)
        for block, shrink, know, s in zip(self.down, self.shrink, self.know, seen): h = block(h); kept.append(h); h = shrink(h) + know(s)
        return h, kept

    def forward(self, x):
        h, kept = self.way_down(x); h = self.middle(h)
        for grow, block, k in zip(self.grow[::-1], self.up[::-1], kept[::-1]): h = block(F.pixel_shuffle(grow(h), 2) + k)
        return x[:, :3] + F.pixel_shuffle(self.last(F.silu(h)), 2)


def bands(p):
    """The fine lines of a picture in two sizes: up to about 2 pixels, and up to about 5."""
    c = int(p.shape[1]); k = torch.tensor([1., 4., 6., 4., 1.], device=p.device, dtype=p.dtype); k = (k[:, None] * k[None] / 256)[None, None].repeat(c, 1, 1, 1)
    a = F.conv2d(F.pad(p, (2,) * 4, mode="replicate"), k, groups=c); b = F.conv2d(F.pad(a, (4,) * 4, mode="replicate"), k, groups=c, dilation=2); return p - a, a - b


def twice(h):
    """Twice as large, without a grid: pixel_shuffle alone may give the four pixels of a place four different values, and that is a pattern of 2 pixels on smooth skin (Paint has it). This filter lets everything through but that pattern."""
    h = F.pixel_shuffle(h, 2); c = int(h.shape[1]); k = torch.tensor([1., 2., 1.], device=h.device, dtype=h.dtype); return F.conv2d(F.pad(h, (1,) * 4, mode="replicate"), (k[:, None] * k[None] / 16)[None, None].repeat(c, 1, 1, 1), groups=c)


class Paint2(Paint):
    """The second painter. Paint with two more parts at the end, and with twice() for every pixel_shuffle.
    1. Four maps say, place by place, how much of the fine lines of the painted start and of the original comes back. Paint has to paint fur and spots anew from memory, and leaves them out.
    2. Two small layers at full size put the edges right. Paint ends at half size, which leaves a faint grid.
    """
    def __init__(self, weights="yolo11s.pt", ch=(48, 96, 192, 288), wide=24, **k):
        super().__init__(weights, ch, **k); self.keep = nn.Conv2d(ch[0], 4, 3, 1, 1); self.fine = nn.Sequential(nn.Conv2d(ch[0] // 4 + 14, wide, 3, 1, 1), nn.SiLU(), nn.Conv2d(wide, wide, 3, 1, 1), nn.SiLU(), nn.Conv2d(wide, 3, 3, 1, 1)); self.register_buffer("tint", torch.tensor([1., .82, .35]).view(1, 3, 1, 1), persistent=False)
        nn.init.zeros_(self.keep.weight); nn.init.zeros_(self.fine[-1].weight); nn.init.zeros_(self.fine[-1].bias)
        with torch.no_grad(): self.keep.bias.copy_(torch.tensor([.5, .4, 0., 0.]))

    def picture(self, h, x):
        """The painting with the fine lines put back (1), and the finest lines of the original for the two layers at the end (2)."""
        y = x[:, :3] + twice(self.last(h)); grey = x[:, 6:9].mean(1, keepdim=True); a, b = bands(torch.cat([x[:, :3], grey], 1)); g = F.interpolate(self.keep(h), scale_factor=2., mode="bilinear", align_corners=False)
        return y + (g[:, :1] * a[:, :3] + g[:, 1:2] * b[:, :3] + (g[:, 2:3] * a[:, 3:] + g[:, 3:] * b[:, 3:]) * self.tint) * x[:, 9:10], a[:, 3:]

    def sharp(self, h, y, x, lines): return y + self.fine(torch.cat([twice(h), y * 2 - 1, x * 2 - 1, lines * 4], 1))

    def forward(self, x):
        h, kept = self.way_down(x); h = self.middle(h)
        for grow, block, k in zip(self.grow[::-1], self.up[::-1], kept[::-1]): h = block(twice(grow(h)) + k)
        h = F.silu(h); y, lines = self.picture(h, x); return self.sharp(h, y, x, lines)


def apart(v, m, n=5):
    """The picture v taken apart by size, inside m only: what lies outside does not count, so the edge of the subject is no pattern. Layer i has 1/2^i of the size and holds spots and stripes of about 2 * 2^i pixels."""
    k = torch.tensor([1., 4., 6., 4., 1.], device=v.device, dtype=v.dtype); k = (k[:, None] * k[None] / 256)[None, None]; soft = lambda q: F.conv2d(F.pad(q, (2,) * 4, mode="replicate"), k.repeat(int(q.shape[1]), 1, 1, 1), groups=int(q.shape[1])); out, a, w = [], v * m, m
    for _ in range(n): b, u = soft(a), soft(w); out.append((a / (w + 1e-3) - b / (u + 1e-3)) * w); a, w = F.avg_pool2d(b, 2), F.avg_pool2d(u, 2)
    return out


class Tell(nn.Module):
    """The word makes channels stronger or weaker. Begins without a say."""
    def __init__(self, c, n=128): super().__init__(); self.say = nn.Linear(n, 2 * c); nn.init.zeros_(self.say.weight); nn.init.zeros_(self.say.bias)

    def forward(self, h, w): a, b = self.say(w)[:, :, None, None].chunk(2, 1); return h * (1 + a) + b


class Dino(nn.Module):
    """Only for training: the first blocks of DINOv2-small. x: the original 0..1 and the mask, sides that divide by 32. Gives some of its layers side by side, at 1/16 of the size."""
    def __init__(self, blocks=9, tap=(3, 6, 9)):
        super().__init__(); self.tap = tap; self.cls = nn.Parameter(torch.zeros(1, 1, 384)); self.pos = nn.Parameter(torch.zeros(1, 1 + 37 ** 2, 384)); self.patch = nn.Conv2d(4, 384, 16, 16); self.blocks = nn.ModuleList(Layer() for _ in range(blocks)); self.taps = nn.ModuleList(nn.LayerNorm(384, 1e-6) for _ in tap)
        self.register_buffer("mean", torch.tensor([.485, .456, .406, 0.]).view(1, 4, 1, 1), False); self.register_buffer("std", torch.tensor([.229, .224, .225, 1.]).view(1, 4, 1, 1), False); self.load_state_dict({k: v for k, v in known(blocks, 37).items() if not k.startswith("norm.")}, strict=False)

    def forward(self, x):
        p = self.patch((x - self.mean) / self.std); b, c, h, w = p.shape; at = F.interpolate(self.pos[:, 1:].transpose(1, 2).reshape(1, 384, 37, 37), size=(h, w), mode="bilinear", align_corners=False); t = torch.cat([(self.cls + self.pos[:, :1]).expand(b, -1, -1), (p + at).flatten(2).transpose(1, 2)], 1); seen = []
        for i, block in enumerate(self.blocks):
            t = block(t)
            if i + 1 in self.tap: seen.append(self.taps[len(seen)](t[:, 1:]))
        return torch.cat(seen, 2).transpose(1, 2).reshape(b, -1, h, w)


class Again(nn.Module):
    """Only for training: a second U-Net at half size that corrects the first painting. It sees that painting, everything the first one saw, and the patterns."""
    def __init__(self, seen, ch=(48, 96, 192, 320), down=(1, 2, 2), middle=4, up=(1, 2, 2), dino=1152):
        super().__init__(); self.first = nn.Conv2d(seen, ch[0], 3, 1, 1); self.down = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(k)]) for c, k in zip(ch, down)); self.shrink = nn.ModuleList(nn.Conv2d(a, b, 2, 2) for a, b in zip(ch, ch[1:]))
        self.know = nn.Conv2d(dino, ch[-1], 1); self.middle = nn.Sequential(*[m for i in range(middle) for m in ([Block(ch[-1], (1, 2)[i % 2])] + [Around(ch[-1], 8)] * (i % 2))])
        self.grow = nn.ModuleList(nn.Conv2d(b, a * 4, 1) for a, b in zip(ch, ch[1:])); self.up = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(k)]) for c, k in zip(ch, up)); self.tells = nn.ModuleList(Tell(c) for c in ch)

    def forward(self, x, d, w):
        h, kept = self.first(x), []
        for block, shrink in zip(self.down, self.shrink): h = block(h); kept.append(h); h = shrink(h)
        h = self.middle(self.tells[-1](h + self.know(d), w))
        for i, (grow, block, k) in enumerate(zip(self.grow[::-1], self.up[::-1], kept[::-1])): h = block(self.tells[-2 - i](twice(grow(h)) + k, w))
        return F.silu(h)


class Paint3(Paint2):
    """The painter of the installed file: Paint2 that is also told what the subject is, by the 146 numbers of the cutter (w). The teacher is told the word too, and it decides half of the question which spots stay: a leopard keeps them, a horse does not.

    help=True: as it learned, with three more parts (40.5 instead of 10.3 million weights). Nothing of them is in the file: with the main part alone the measures of check() differed by at most .04, and the hue by .3 degrees, on held-back pictures, in a quarter of the size.
    - dino: DINOv2-small looks at the original too. It knows what is an arm and what is a belly.
    - again: the second U-Net.
    - back: spots, stripes and folds of 4 to 32 pixels are taken from the grey forms and from the original, and the network says place by place how much of each comes back, and in which colour.
    All new parts begin without a say: before the training Paint3 gives exactly the picture of Paint2.
    """
    SIZES = 4      # layers 1 to 4 of apart(): about 4, 8, 16 and 32 pixels

    def __init__(self, weights="yolo11s.pt", help=False, ch=(48, 96, 192, 288), **k):
        super().__init__(weights, ch, **k); self.help = help; n = 4 * self.SIZES      # grey forms and original, light and dark parts apart: dark spots come back brown, light ones cream
        if help:
            self.dino = Dino(); self.tell = nn.Conv2d(1152, ch[-1], 1); self.again = Again(ch[0] + 12 + 40 + n); self.change = nn.Conv2d(48, 12, 3, 1, 1); self.back = nn.Sequential(nn.Conv2d(48, 64, 3, 1, 1), nn.SiLU(), nn.Conv2d(64, 3 * n, 3, 1, 1))
            for m in (self.tell, self.change, self.back[-1]): nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.word = nn.Sequential(nn.Linear(146, 128), nn.SiLU()); self.tells = nn.ModuleList(Tell(c) for c in (*ch, 64)[:5 if help else 4])      # the fifth belongs to back

    def patterns(self, x):
        """The patterns of the grey forms and of the original at half size, light and dark apart."""
        up = lambda v, k: v if k == 1 else F.interpolate(v, scale_factor=float(k), mode="bilinear", align_corners=False); v = apart(torch.cat([x[:, 3:6].mean(1, keepdim=True), x[:, 6:9].mean(1, keepdim=True)], 1), x[:, 9:10], self.SIZES + 1)[1:]; v = torch.cat([up(q, 2 ** i) for i, q in enumerate(v)], 1); return torch.cat([F.relu(v), F.relu(-v)], 1) * 4

    def forward(self, x, w):
        w = self.word(w); h, kept = self.way_down(x)
        if self.help: d = self.dino(x[:, 6:10]); h = h + self.tell(d)
        h = self.middle(self.tells[3](h, w))
        for i, (grow, block, k) in enumerate(zip(self.grow[::-1], self.up[::-1], kept[::-1])): h = block(self.tells[2 - i](twice(grow(h)) + k, w))
        h = F.silu(h); y, lines = self.picture(h, x)
        if self.help:
            p = self.patterns(x); e = self.again(torch.cat([h, F.pixel_unshuffle(y, 2) * 2 - 1, F.pixel_unshuffle(x, 2) * 2 - 1, p], 1), d, w); y = y + twice(self.change(e)); g = self.back[2](F.silu(self.tells[4](self.back[0](e), w))); n = 4 * self.SIZES
            y = y + F.interpolate(torch.cat([(g[:, i * n:(i + 1) * n] * p).sum(1, keepdim=True) for i in range(3)], 1), scale_factor=2., mode="bilinear", align_corners=False) * x[:, 9:10]
        return self.sharp(h, y, x, lines)

    def groups(self, lr):
        """What learns how fast: DINOv2 hardly, the YOLO body slowly, the old painter at half speed, new parts fully, the patterns three times as fast."""
        speed = lambda k: .03 if k.startswith("dino.") and not k.startswith("dino.taps.") else .1 if k.startswith("body.") else 3. if k.startswith("back.") else 1. if k.split(".")[0] in ("again", "change", "tell", "tells", "word", "dino") else .5; out = {}
        for k, p in self.named_parameters(): out.setdefault(speed(k), []).append(p)
        return [dict(params=v, k=s, lr=lr * s) for s, v in out.items()]


class PaintOut(nn.Module):
    """A painter as it is stored in the file: colours stay between 0 and 1. x: the picture, and for Paint3 the words."""
    def __init__(self, net): super().__init__(); self.net = net

    def forward(self, *x): return self.net(*x).clamp(0, 1)


# ---------------------------------------------------------------- only for training

class Judge(nn.Module):
    """Only for training Paint: says for each part of a picture whether the teacher or the student painted it. It sees the start and the mask too."""

    def __init__(self, n=40, seen=7):
        super().__init__(); sn = nn.utils.parametrizations.spectral_norm; c = lambda a, b, s: sn(nn.Conv2d(a, b, 4 if s == 2 else 3, s, 1))
        self.net = nn.Sequential(nn.Conv2d(3 + seen, n, 4, 2, 1), nn.LeakyReLU(.2), c(n, 2 * n, 2), nn.LeakyReLU(.2), c(2 * n, 4 * n, 2), nn.LeakyReLU(.2), c(4 * n, 6 * n, 1), nn.LeakyReLU(.2), c(6 * n, 6 * n, 1), nn.LeakyReLU(.2), nn.Conv2d(6 * n, 1, 3, 1, 1))

    def forward(self, y, x): return self.net(torch.cat([y, x], 1) * 2 - 1)


class Sees(nn.Module):
    """A trained YOLO11m that stays as it is: what it sees in a picture, from edges (layer 0, half the size) to whole parts of the body (layer 10, 1/32). wise=True: and after those LAYERS what DINOv2-small sees in four of its layers, at 1/16 of the size."""
    WIDE = {1: 128, 2: 256, 4: 512, 6: 512, 10: 512}      # the layers the judges look at, and their channels
    LAYERS, TAPS = 11, (3, 6, 9, 12)

    def __init__(self, weights=ROOT / "yolo11m.pt", wise=False):
        super().__init__(); self.wise = Dino(12, self.TAPS).eval().requires_grad_(False) if wise else None
        from ultralytics import YOLO
        self.net = YOLO(str(weights)).model.float().model[:11].eval().requires_grad_(False)
        for m in self.net.modules():
            if isinstance(m, nn.SiLU): m.inplace = False

    def train(self, on=True): return super().train(False)

    def look(self, p): return list(self.wise(torch.cat([p, torch.zeros_like(p[:, :1])], 1)).chunk(len(self.TAPS), 1)) if self.wise is not None else []

    def forward(self, p):
        out, wise = [], self.look(p)
        for layer in self.net: p = layer(p); out.append(p)
        return out + wise


class Judges(nn.Module):
    """Six judges. Five look through the eyes of Sees, at five sizes; they compare the painting with the start. The sixth sees the plain pixels in small patches. Each says for every part of a picture: teacher (above 0) or student (below).
    wise=True: four more with the eyes of DINOv2. YOLO was made to find things; these know what feathers, scales, fur and an arm are. They compare the painting with the ORIGINAL, and learn that a bird which had feathers still has them in the teacher's picture."""
    def __init__(self, n=96, raw=48, wise=False):
        super().__init__(); sn = nn.utils.parametrizations.spectral_norm; c = lambda a, b, k=3, s=1: sn(nn.Conv2d(a, b, k, s, k // 2 if k % 2 else 1)); act = lambda: nn.LeakyReLU(.2)
        self.at = list(Sees.WIDE); self.heads = nn.ModuleList(nn.Sequential(c(2 * w + 1, n, 1), act(), c(n, n), act(), c(n, n), act(), nn.Conv2d(n, 1, 1)) for w in Sees.WIDE.values())
        self.raw = nn.Sequential(nn.Conv2d(10, raw, 4, 2, 1), act(), c(raw, 2 * raw, 4, 2), act(), c(2 * raw, 4 * raw), act(), c(4 * raw, 4 * raw), act(), nn.Conv2d(4 * raw, 1, 3, 1, 1))
        for i, w in Sees.WIDE.items(): self.register_buffer(f"size{i}", torch.ones(1, w, 1, 1))
        self.more = nn.ModuleList(nn.Sequential(c(2 * 384 + 1, n, 1), act(), c(n, n), act(), c(n, n), act(), nn.Conv2d(n, 1, 1)) for _ in Sees.TAPS) if wise else None

    @torch.no_grad()
    def measure(self, seen):
        """The usual strength of every channel, once, before the training."""
        for i in self.at: getattr(self, f"size{i}").copy_(seen[i].float().pow(2).mean((0, 2, 3), keepdim=True).sqrt() + 1e-3)

    def forward(self, picture, seen, start, x, mask, shake=0.):
        """seen, start: what Sees says about the painting and the painted start; the wise layers of start are those of the original. Gives the answer of every judge. shake: a little noise on what the first five see."""
        out = []
        for i, head in zip(self.at, self.heads): s = getattr(self, f"size{i}"); f = seen[i].float() / s; f = f + shake * torch.randn_like(f) if shake else f; out.append(head(torch.cat([f, start[i].float() / s, F.adaptive_avg_pool2d(mask, f.shape[2:])], 1)))
        at = lambda i: torch.cat([seen[i].float(), start[i].float(), F.adaptive_avg_pool2d(mask, seen[i].shape[2:])], 1); return out + [self.raw(torch.cat([picture, x], 1) * 2 - 1)] + [head(at(Sees.LAYERS + i)) for i, head in enumerate(self.more or [])]
