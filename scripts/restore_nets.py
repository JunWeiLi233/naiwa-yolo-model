"""The two networks of the restore model: Eraser finds and removes watermarks, Upscaler repairs and enlarges 4 times."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, c, d=1):
        super().__init__()
        self.a, self.b = nn.Conv2d(c, c, 3, 1, d, d), nn.Conv2d(c, c, 3, 1, 1)

    def forward(self, x):
        return x + self.b(F.silu(self.a(F.silu(x))))


class Eraser(nn.Module):
    """U-Net. Input: RGB 0..1, sides divisible by 8. Output: the picture without watermark, and where the watermark is (logits)."""

    def __init__(self, ch=(32, 64, 128, 256), n=(1, 1, 2, 6)):
        super().__init__()
        self.first = nn.Conv2d(3, ch[0], 3, 1, 1)
        self.down = nn.ModuleList(nn.Sequential(*[Block(c) for _ in range(k)]) for c, k in zip(ch[:-1], n))
        self.shrink = nn.ModuleList(nn.Conv2d(a, b, 2, 2) for a, b in zip(ch, ch[1:]))
        self.middle = nn.Sequential(*[Block(ch[-1], (1, 2, 4)[i % 3]) for i in range(n[-1])])
        self.grow = nn.ModuleList(nn.Conv2d(b, a * 4, 1) for a, b in zip(ch, ch[1:]))
        self.up = nn.ModuleList(nn.Sequential(Block(c), Block(c)) for c in ch[:-1])
        self.last = nn.Conv2d(ch[0], 4, 3, 1, 1)

    def forward(self, x):
        h, kept = self.first(x), []
        for block, shrink in zip(self.down, self.shrink):
            h = block(h); kept.append(h); h = shrink(h)
        h = self.middle(h)
        for grow, block, k in zip(self.grow[::-1], self.up[::-1], kept[::-1]):
            h = block(F.pixel_shuffle(grow(h), 2) + k)
        h = self.last(h)
        return x + h[:, :3], h[:, 3:]


class Dense(nn.Module):
    def __init__(self, n=64, g=32):
        super().__init__()
        for i in range(5): setattr(self, f"conv{i + 1}", nn.Conv2d(n + i * g, g if i < 4 else n, 3, 1, 1))

    def forward(self, x):
        f = [x]
        for i in range(1, 5): f.append(F.leaky_relu(getattr(self, f"conv{i}")(torch.cat(f, 1)), 0.2))
        return x + 0.2 * self.conv5(torch.cat(f, 1))


class Triple(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = Dense(), Dense(), Dense()

    def forward(self, x):
        return x + 0.2 * self.rdb3(self.rdb2(self.rdb1(x)))


class Upscaler(nn.Module):
    """The Real-ESRGAN x4plus network (RRDBNet), with the same weight names, so its weights can be the starting point."""

    def __init__(self, blocks=23):
        super().__init__()
        self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)
        self.body = nn.Sequential(*[Triple() for _ in range(blocks)])
        for name in ("conv_body", "conv_up1", "conv_up2", "conv_hr"): setattr(self, name, nn.Conv2d(64, 64, 3, 1, 1))
        self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)

    def forward(self, x):
        h = self.conv_first(x)
        h = h + self.conv_body(self.body(h))
        for up in (self.conv_up1, self.conv_up2): h = F.leaky_relu(up(F.interpolate(h, scale_factor=2, mode="nearest")), 0.2)
        return self.conv_last(F.leaky_relu(self.conv_hr(h), 0.2))


class Critic(nn.Module):
    """Only for training: says for each pixel whether the picture looks real or made by the Upscaler."""

    def __init__(self, n=48):
        super().__init__()
        sn = nn.utils.parametrizations.spectral_norm; c = lambda a, b, k=3, s=1: sn(nn.Conv2d(a, b, k, s, 1, bias=False))
        self.first = nn.Conv2d(3, n, 3, 1, 1)
        self.down = nn.ModuleList([c(n, 2 * n, 4, 2), c(2 * n, 4 * n, 4, 2), c(4 * n, 8 * n, 4, 2)])
        self.up = nn.ModuleList([c(8 * n, 4 * n), c(4 * n, 2 * n), c(2 * n, n)])
        self.last = nn.Sequential(c(n, n), nn.LeakyReLU(0.2), nn.Conv2d(n, 1, 3, 1, 1))

    def forward(self, x):
        h = F.leaky_relu(self.first(x), 0.2); kept = []
        for d in self.down: kept.append(h); h = F.leaky_relu(d(h), 0.2)
        for u, k in zip(self.up, kept[::-1]): h = F.leaky_relu(u(F.interpolate(h, scale_factor=2, mode="nearest")), 0.2) + k
        return self.last(h)
