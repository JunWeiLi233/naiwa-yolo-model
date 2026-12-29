"""The two small networks of the restore student. PyTorch, for training only: student_restore.py runs the exported files.

SmallEraser   marks and removes watermarks, like Eraser in restore_nets.py, but works at half the size and has 2 million weights instead of 8.9.
Grower        makes in one pass what the teacher's Upscaler and detail step make together. Two entrances share one body:
              x4 takes the picture as it is, x2 takes a picture twice as large and packs 2 x 2 pixels into one.
              So all heavy work happens at a quarter of the size of the result, whatever the picture is.
Only plain 3 x 3 layers: on a processor they are much faster than separable ones with the same number of multiplications.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Unit(nn.Module):
    def __init__(self, c, d=1):
        super().__init__(); self.a, self.b = nn.Conv2d(c, c, 3, 1, d, d), nn.Conv2d(c, c, 3, 1, 1)
        nn.init.kaiming_normal_(self.a.weight, .1); nn.init.zeros_(self.a.bias); nn.init.normal_(self.b.weight, std=1e-3); nn.init.zeros_(self.b.bias)

    def forward(self, x): return x + self.b(F.leaky_relu(self.a(F.leaky_relu(x, .1)), .1))


class Body(nn.Module):
    """A U-Net without its first and last layer. ch: channels per level, n: units before and after each level; the last level has n[-1] units with growing reach."""

    def __init__(self, ch, n, reach=(1, 2, 4)):
        super().__init__(); self.levels = len(ch) - 1; make = lambda c, k: nn.Sequential(*[Unit(c) for _ in range(k)])
        self.down = nn.ModuleList(make(c, k) for c, (k, _) in zip(ch, n[:-1])); self.up = nn.ModuleList(make(c, k) for c, (_, k) in zip(ch, n[:-1]))
        self.shrink = nn.ModuleList(nn.Conv2d(a, b, 2, 2) for a, b in zip(ch, ch[1:])); self.grow = nn.ModuleList(nn.Conv2d(b, a * 4, 1) for a, b in zip(ch, ch[1:]))
        self.middle = nn.Sequential(*[Unit(ch[-1], reach[i % len(reach)]) for i in range(n[-1])])

    def forward(self, h):
        kept = []
        for block, shrink in zip(self.down, self.shrink): h = block(h); kept.append(h); h = shrink(h)
        h = self.middle(h)
        for i in range(self.levels - 1, -1, -1): h = self.up[i](F.pixel_shuffle(self.grow[i](h), 2) + kept[i])
        return h


class SmallEraser(nn.Module):
    """Input: RGB 0..1, sides divisible by 16. Output: the picture without watermark, and where the watermark is (logits)."""

    def __init__(self, ch=(48, 72, 112, 128), n=((1, 2), (1, 2), (1, 1), 4)):
        super().__init__(); self.first, self.body, self.last = nn.Conv2d(12, ch[0], 3, 1, 1), Body(ch, n), nn.Conv2d(ch[0], 16, 3, 1, 1)
        nn.init.normal_(self.last.weight, std=1e-3); nn.init.zeros_(self.last.bias); nn.init.constant_(self.last.bias[12:], -3)  # at first nothing is a watermark

    def forward(self, x):
        h = F.pixel_shuffle(self.last(self.body(self.first(F.pixel_unshuffle(x, 2)))), 2); return x + h[:, :3], h[:, 3:]


class Grower(nn.Module):
    """Input: RGB 0..1 with sides divisible by 4 (x4) or 8 (x2). Output: 4 or 2 times as large."""

    def __init__(self, ch=(64, 128, 160), n=((3, 4), (1, 2), 2)):
        super().__init__(); self.first4, self.first2 = nn.Conv2d(3, ch[0], 3, 1, 1), nn.Conv2d(12, ch[0], 3, 1, 1); self.body = Body(ch, n, (1, 2))
        self.wide, self.last = nn.Conv2d(ch[0], 24 * 4, 3, 1, 1), nn.Conv2d(24, 12, 3, 1, 1); nn.init.normal_(self.last.weight, std=1e-3); nn.init.zeros_(self.last.bias)

    def enter(self, x, times): return self.first4(x) if times == 4 else self.first2(F.pixel_unshuffle(x, 2))
    def leave(self, h): return F.pixel_shuffle(self.last(F.leaky_relu(F.pixel_shuffle(self.wide(F.leaky_relu(self.body(h), .1)), 2), .1)), 2)
    def forward(self, x, times): return self.leave(self.enter(x, times)) + F.interpolate(x, scale_factor=float(times), mode="bilinear", align_corners=False)


class Fixed(nn.Module):
    """The Grower for one size step, for the export."""

    def __init__(self, net, times): super().__init__(); self.net, self.times = net, times

    def forward(self, x): return self.net(x, self.times)
