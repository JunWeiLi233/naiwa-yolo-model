"""Turn a 奶蛙 picture into a 3D figure that people can turn around in the browser (3D Gaussian splatting).

usage: splat.py get                                                             download the networks (4.5 GB, once) into model/splat
       splat.py get editor                                                      also download the editor (4.6 GB, and 1.4 GB of Python packages)
       splat.py PICTURE_OR_FOLDER OUT [--fast] [--tries 4] [--as-it-is | --edit] [--splats 131072] [--seed 0] [--ply]

For every picture you get OUT/name.splat for a website, and one page OUT/index.html that shows them all: open it with a double click.
One figure takes about 7 minutes on an Apple M5, and longer when the editor is needed.

A small, blurry 奶蛙 is made larger and sharp first, with the network of scripts/restore.py. The editor turns drawings into solid figures and completes a 奶蛙 that the picture cuts off. Without it, drawings are skipped, and a cut one stays cut.

--tries     how many attempts to compare from all sides before the best one is finished. More takes longer, and fewer mistakes are left
--fast      one attempt with about half the steps: quicker, but hidden sides get mistakes more often
--as-it-is  never use the editor
--edit      use the editor for every picture
--splats    how many splats: 32,768 to 1,048,576. More is sharper and makes larger files
--seed      another number invents other sides and another back: try it when a side came out wrong
--ply       also save OUT/name.ply, for SuperSplat, Blender and other 3D programs
"""
import argparse, base64, functools, hashlib, io, json, math, shutil, sys, tempfile, time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
import splat_nets as nets
import splat_solid
from splat_draw import camera, draw, turn_to_matrix
from splat_fit import Fit
from splat_pick import flat, judge, hollow, legs

ROOT = Path(__file__).resolve().parent.parent; WEIGHTS = ROOT / "model" / "splat"
IDOL, QUICK, EYES = ("speridlabs/idol", "2731c2291fc65a797c5cb627a5e5526fc1490902"), ("speridlabs/idol-turbo", "45cdd41f1f4d6d70496daa7d619f57ad79307a37"), ("ddalcu/Idol-MLX-Serve-8bit", "12fbe4b06ef7cc377100b8f60238a6824546cacc")  # places on huggingface.co and their fixed versions
FILES = {  # our name: (place, name there, sha256)
    "dinov3/LICENSE.md": (EYES, "dinov3/LICENSE.md", "25d122eb8f5b880fd23c736fb6ea8018ee45c12237e00b8a86d14c653904999e"),
    "NOTICE": (EYES, "NOTICE", "6e2bf77c330218c4711de9792a810261171c6e5cdcdb1cc966d7205a99c1dc77"),
    "dinov3/config.json": (EYES, "dinov3/config.json", "35770e98e425c9383534bcbfa7f3b7a3cb1d943f6d26a37d7d19fea0735eab57"),
    "vae/model.safetensors": (EYES, "vae/model.safetensors", "80447208aaf374db90e1f3cd71c638527929a05d985bed9dbbc0fb64e09fd3fe"),
    "turbo_lora.safetensors": (QUICK, "idol_turbo_lora.safetensors", "2e4b089211c5d79354f8b67d512f9b436248ac072cea171f56d393a248f7bf66"),
    "decoder.safetensors": (IDOL, "decoder.safetensors", "9da4d7676bfcadb1c3fdfbff796e6257dadf82d26ec05be7717c79b2b13a1c4e"),
    "decoder_gs.safetensors": (IDOL, "decoder_gs.safetensors", "3087eb8ee5763206a53e4078acf2a1bf382dab5147d407ec13a2cf39c04cc544"),
    "denoiser.safetensors": (IDOL, "denoiser.safetensors", "ded2cacf671bf3978ebc62729087abdbd318ef4752e6805b4c9fc8ffa51fe716"),
    "dinov3/model.safetensors": (EYES, "dinov3/model.safetensors", "635ccb8a7a91ceeaf9b78b71a81b765d138fdd83bb2fcf568adda1608f2122da")}
KINDS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}; WIDE = 10.  # the object is about this large in the files, because some viewers lose very small splats
CARD = "it would be flat like a card. This happens with drawings"
SHARP = 640  # a subject with fewer pixels than this is made larger and sharp first
ROOMS, HALF, FLAT, SHELL = (1.7, 1.2), 6, .3, .12  # how much room is around the subject in each attempt, after how many steps the attempts are compared, how thin a flat card is, and how much of an empty shell has nothing inside


def get(to=WEIGHTS):
    """Downloads the networks. A file gets its final name only when it is complete and right, so you can stop and start again."""
    from huggingface_hub import hf_hub_download
    to = Path(to)
    for name, ((place, version), there, sha) in FILES.items():
        if (to / name).exists(): print(f"{name} is already there"); continue
        print(f"{name}, from huggingface.co/{place}", flush=True); part = Path(hf_hub_download(place, there, revision=version, local_dir=to / ".part" / place.replace("/", "_"))); seen = hashlib.sha256()
        with open(part, "rb") as f:
            while block := f.read(1 << 22): seen.update(block)
        if seen.hexdigest() != sha: part.unlink(); raise SystemExit(f"{name} came out wrong. Please try again.")
        (to / name).parent.mkdir(parents=True, exist_ok=True); shutil.move(part, to / name)
    shutil.rmtree(to / ".part", ignore_errors=True); print(f"Everything is in {to}")


def multiply(a, b):
    """First turn b, then turn a (quaternions, w x y z)."""
    aw, ax, ay, az = a.unbind(-1); bw, bx, by, bz = b.unbind(-1)
    return torch.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


@functools.lru_cache(1)
def finder():
    from ultralytics import YOLO
    return YOLO(ROOT / "model" / "naiwa.pt")


def fill(im, mask, gap=.04):
    """The cut-out sometimes loses a pale belly on a pale background. A hole or a narrow bay in the mask is filled when its colours are those of the subject and not those of the background."""
    from scipy.ndimage import binary_dilation, binary_fill_holes, distance_transform_edt, gaussian_filter, label
    a, m = np.asarray(im.convert("RGB")) // 16, np.asarray(mask) > 127; r = gap * max(m.shape); wide = np.pad(m, int(r) + 2, mode="edge"); wide = distance_transform_edt(distance_transform_edt(~wide) <= r) > r; whole = binary_fill_holes(wide[int(r) + 2:-int(r) - 2, int(r) + 2:-int(r) - 2] | m); inside = whole & ~m
    if not m.any(): return mask
    code = a[..., 0].astype(int) * 256 + a[..., 1] * 16 + a[..., 2]; often = lambda k: (lambda h: h / max(h.sum(), 1e-9))(gaussian_filter(np.bincount(code[k], minlength=4096).reshape(16, 16, 16).astype(float), .6).ravel()) + 1e-5; vote = np.log(often(m) / often(~m & ~inside)); out = np.asarray(mask).copy(); parts, n = label(inside)
    good = (np.bincount(parts.ravel(), vote[code].ravel(), n + 1) > 0) | (np.bincount(parts.ravel(), minlength=n + 1) < 3e-4 * m.sum()); good[0] = False; out[binary_dilation(good[parts], iterations=max(2, round(r / 8))) & whole] = 255; out[distance_transform_edt(out > 127) > 4] = 255; return Image.fromarray(out)  # and nothing half see-through inside


def regain(im, mask, box, least=.03):
    """The cut-out sometimes ends at the arms and loses the belly below them. It comes back when it lies inside the box where the detector sees 奶蛙, touches the rest along a good length, and has the same strong skin colour, which is rare outside the box. Strict, because a floor or a pillow in similar colours would be worse than a missing belly."""
    from scipy.ndimage import binary_closing, binary_dilation, binary_opening, gaussian_filter, label
    from splat_fit import lab
    a, m = np.asarray(im.convert("RGB")), np.asarray(mask) > 127; h, w = m.shape; big = max(h, w); e = round(.02 * big); x0, y0, x1, y1 = (round(float(v) * s) for v, s in zip(box, (w, h, w, h))); near = np.zeros_like(m); near[max(0, y0 - e):y1 + e, max(0, x0 - e):x1 + e] = True; out = ~near & ~m
    if not m.any() or out.mean() < .03: return mask
    code = (a // 16).astype(int) @ [256, 16, 1]; often = lambda k: (lambda n: n / max(n.sum(), 1e-9))(gaussian_filter(np.bincount(code[k], minlength=4096).reshape(16, 16, 16).astype(float), .8).ravel()) + 1e-5; r = max(1, round(.008 * big)); vote = gaussian_filter(np.log(often(m) / often(out))[code], max(1, .004 * big)); parts, n = label(binary_opening(near & ~m & (vote > 1), iterations=r))
    much = np.bincount(parts.ravel(), minlength=n + 1); touch = np.bincount(parts.ravel(), binary_dilation(m, iterations=2 * r + 1).ravel(), n + 1) / (2 * r + 1); good = (much > least * m.sum()) & (touch > .5 * much ** .5); good[0] = False
    if not good.any(): return mask
    look = lab(a.reshape(-1, 3) / 255).reshape(h, w, 3); ys, xs = np.where(m); lo, hi = np.quantile(xs, [.01, .99]); own = look[m][::7]
    for q in np.flatnonzero(good): k = parts == q; y, x = np.where(k); c = np.median(look[k], 0); d = np.abs(own - c); good[q] = np.hypot(c[1], c[2]) > 22 and np.quantile(y, .1) > np.quantile(ys, .5) and ((x >= lo) & (x <= hi)).mean() > .9 and ((d[:, 0] < 14) & (np.hypot(d[:, 1], d[:, 2]) < 9)).mean() > .12 and look[k][:, 0].std() < 16
    add = good[parts]
    if not add.any(): return mask
    o = np.asarray(mask).copy(); o[binary_closing(np.pad(m | add, 3 * r, mode="edge"), iterations=2 * r)[3 * r:-3 * r, 3 * r:-3 * r] & (m | binary_dilation(add, iterations=2 * r)) & ~m] = 255; return Image.fromarray(o)


def within(mask, box, more=.012, least=.1):
    """Only what is inside the box, without the small rests of what stood beside it."""
    from scipy.ndimage import label
    a = np.asarray(mask).copy(); h, w = a.shape; x0, y0, x1, y1 = (round((v + k * more) * s) for v, k, s in zip(box, (-1, -1, 1, 1), (w, h, w, h))); near = np.zeros((h, w), bool); near[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True; parts, _ = label((a > 127) & near); much = np.bincount(parts.ravel()); much[0] = 0; a[~near | (much < least * much.max())[parts] & (a > 127)] = 0; return Image.fromarray(a)


def clear(im):
    """Is it already see-through around the subject?"""
    return (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info) and .05 < (np.asarray(im.convert("RGBA"))[..., 3] < 128).mean() < 1


def subject(im):
    """The picture as RGBA, see-through where the subject is not. A picture that already is see-through around it stays as it is."""
    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        if clear(im): return im.convert("RGBA")
        im = im.convert("RGBA"); im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)  # only round corners or the like
    from transform_data import find_masks
    im = im.convert("RGB"); found = finder()(im, verbose=False, conf=.25)[0].boxes; box = found.xyxyn.cpu().numpy(); sure = found.conf.cpu().numpy() * found.xywhn[:, 2:].prod(1).cpu().numpy() ** .5
    if len(box): b = box[sure.argmax()]; above = (np.minimum(box[:, 2], b[2]) - np.maximum(box[:, 0], b[0]) > .5 * np.minimum(box[:, 2] - box[:, 0], b[2] - b[0])) & ((box[:, 1] > b[3] + .02) | (box[:, 3] < b[1] - .02)); box, sure = box[~above], sure[~above]  # one above the other with a gap: pictures of a comic, so only the best one
    if len(box):  # the largest 奶蛙, and others that are nearly as large. In a group, those at the side that the picture cuts off would become flat cards: they are left out, and who stands in front of them too
        much = sure > .6 * sure.max(); bad = much & ((box[:, 0] < .01) | (box[:, 2] > .99)); over = np.minimum(box[:, None, 2:], box[None, :, 2:]) - np.maximum(box[:, None, :2], box[None, :, :2]); over = over.clip(0).prod(-1) / (box[:, 2:] - box[:, :2]).prod(1)[:, None] > .08
        for _ in box: bad |= much & (over & bad).any(1)
        gone = (much & ~bad).any() and bad.any(); much = much & ~bad if gone else much
    boxes = [[*box[much][:, :2].min(0), *box[much][:, 2:].max(0)]] if len(box) else []
    with tempfile.TemporaryDirectory() as d:
        im.save(f"{d}/in.png")
        for box in boxes + [None]:  # first only the 奶蛙, then whatever is in front
            m = find_masks([f"{d}/in.png"], f"{d}/m", [box])[0]
            if m.exists(): break
        if not m.exists(): raise ValueError("no subject found")
        mask = Image.open(m).convert("L").resize(im.size, Image.BICUBIC)
        if box is not None and gone: mask = within(mask, box)
        im.putalpha(fill(im, regain(im, mask, box) if box is not None else mask)); return im


@functools.lru_cache(1)
def sharpener(dev):
    from restore import Restore
    return Restore(device=dev, detail=None, library=None)  # guide 5


def rim(im, wide=.009):
    """Without the slivers of background that the cut-out keeps at the outline: what looks more like the background there than like the subject just inside is cut away. The model makes a whole patch out of such a sliver."""
    from scipy.ndimage import binary_propagation, distance_transform_edt, gaussian_filter
    from splat_fit import lab
    a = np.array(im); full = a[..., 3] > 127; y, x = np.where(full); r = max(2., wide * max(np.ptp(y), np.ptp(x))); deep = distance_transform_edt(full); near = (deep > 0) & (deep <= r); gap, (y, x) = distance_transform_edt(deep <= r, return_indices=True)
    c = lab(a[..., :3].reshape(-1, 3) / 255).reshape(*full.shape, 3); far = (distance_transform_edt(~full) > .4 * r) * 1.; ground = np.stack([gaussian_filter(c[..., k] * far, 1.5 * r) for k in range(3)], -1) / np.maximum(gaussian_filter(far, 1.5 * r), 1e-4)[..., None]; W = np.array([.7, 1, 1])
    inside, outside = np.linalg.norm((c - c[y, x]) * W, axis=-1), np.linalg.norm((c - ground) * W, axis=-1); gone = near & (gap <= 2 * r) & (inside > 9) & (outside < inside); gone = binary_propagation(~full, mask=~full | gone) & full
    keep = full & ~gone; s = .4 * r; soft = gaussian_filter(keep * 1., s) > .5; a[..., 3][~full | ~np.where(gaussian_filter(gone * 1., s) > .02, soft, keep)] = 0; return Image.fromarray(a, "RGBA")


def sharp(im, dev, large=720):
    """subject(), but a small one comes back 4 times larger and sharp. Otherwise the figure gets blurry eyes, or the editor invents others."""
    clean = (lambda c: c) if clear(im) else rim; first = subject(im); box = first.getchannel("A").point(lambda v: 255 * (v > 127)).getbbox()
    if not box or max(box[2] - box[0], box[3] - box[1]) >= SHARP or not (ROOT / "model" / "restore.pt").exists(): return clean(first)
    from restore import to_image, to_tensor
    if max(im.size) > large: x0, y0, x1, y1 = box; r = .3 * max(x1 - x0, y1 - y0); im = im.crop([round(v) for v in (max(0, x0 - r), max(0, y0 - r), min(im.width, x1 + r), min(im.height, y1 + r))])  # only the part around it
    seen = im.convert("RGBA"); alpha = seen.getchannel("A"); out = to_image(sharpener(dev).enlarge(to_tensor(Image.alpha_composite(Image.new("RGBA", im.size, splat_solid.GREY), seen).convert("RGB")).to(dev)))
    if alpha.getextrema()[0] < 255: out.putalpha(alpha.resize(out.size, Image.BICUBIC))
    try: return clean(subject(out))
    except ValueError: return clean(first)


def prepare(im, room=1.2, size=nets.SIDE):
    """The subject in the middle of a black square, as the model learned it. Returns the square (RGB) and its mask."""
    b = im.getchannel("A").point(lambda v: 255 * (v > 12)).getbbox()
    if b is None: raise ValueError("no subject found")
    x, y, r = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1]) / 2 * room; im = edge(im.crop([round(v) for v in (x - r, y - r, x + r, y + r)]).resize((size, size), Image.LANCZOS)); out = Image.new("RGB", im.size); out.paste(im, mask=im.getchannel("A")); return out, im.getchannel("A")


def edge(im, soft=3., thick=3):
    """The subject with a smooth outline, and right at the outline with the colours from just inside. The model takes a jagged or dark edge for a seam and sews black stitches onto the side."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    a = np.array(im); full = a[..., 3] > 127; near = distance_transform_edt(full); far, (y, x) = distance_transform_edt(near <= thick, return_indices=True); take = (far > 0) & (far <= 2 * thick); a[..., :3][take] = a[y, x, :3][take]
    a[..., 3] = (np.clip((gaussian_filter(full * 1., soft) - .56) / .3 + .5, 0, 1) * 255).round(); return Image.fromarray(a, "RGBA")


class Flat(ValueError): """The figure would be a flat card."""


class Splat:
    def __init__(self, weights=WEIGHTS, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"); self.kind = torch.float32 if self.dev == "cpu" else torch.float16; self.folder, self.has = Path(weights), {}; self.say = lambda text: None  # gets messages about what takes long

    def net(self, name):
        if name not in self.has:
            make = dict(eyes=lambda: nets.Eyes(self.folder), denoiser=lambda: nets.load(nets.Denoiser, self.folder / "denoiser.safetensors", self.kind), places=lambda: nets.load(nets.Places, self.folder / "decoder.safetensors", self.kind), looks=lambda: nets.load(nets.Looks, self.folder / "decoder_gs.safetensors", self.kind))
            n = make[name]().to(self.dev)
            if name == "eyes" and self.dev != "cpu": n.vae.half(); n.quant.half()
            self.has[name] = n
        return self.has[name]

    def quick(self):
        """The denoiser with the small layers for quick steps."""
        d = self.net("denoiser")
        if not isinstance(d.blocks[0].attn.qkv, nets.Small):
            from safetensors.torch import load_file
            nets.add_small(d); w = {k: v for k, v in load_file(self.folder / "turbo_lora.safetensors").items() if "fast_" in k}; assert len(w) == 2 * sum(isinstance(m, nets.Small) for m in d.modules()) and not d.load_state_dict(w, strict=False).unexpected_keys; d.requires_grad_(False)
            for m in d.modules():
                if isinstance(m, nets.Small): m.to(self.dev, self.kind)
        return d

    def see(self, square, mask=None):
        """What the networks notice in the picture. They know every object on black, so a dark one is shown to them brighter, or its dark parts would get lost. The fit brings the true colours back."""
        x = torch.from_numpy(np.array(square)).permute(2, 0, 1)[None].float().to(self.dev) / 255
        if mask is not None:
            m = torch.from_numpy(np.array(mask)).float().to(self.dev) / 255; light = float(x.mean(1)[0][m > .5].median()); power = min(1., max(.5, math.log(.5) / math.log(min(max(light, .01), .99)))); x = m * (.04 + .96 * x.clamp(min=1e-4) ** power)
        return self.net("eyes")(x)

    @torch.no_grad()
    def think(self, seen, steps=16, quick=4, guide=3., seed=0, shift=3., tell=None, stop=None, begun=None):
        """From noise to the 8192 words that describe the object, and the camera of the picture. The careful model makes the shape in the first half of the time: 12 of its 16 steps. Then the quick layers make the surface. quick=0: only the careful model.
        stop=6 ends after 6 steps and returns (what it is so far, a guess of the finished words, a guess of the camera). begun=what it is so far goes on from there."""
        d = self.quick() if quick else self.net("denoiser"); g = torch.Generator().manual_seed(seed); z, c = torch.randn(1, nets.WORDS, nets.WORD, generator=g).to(self.dev), torch.randn(1, 1, nets.CAM, generator=g).to(self.dev)
        way = lambda first, n: [shift * u / (1 + (shift - 1) * u) for u in torch.linspace(first, 0, n + 1).tolist()]; t = way(1, steps); half = .5 + 1e-6 if quick else 0
        if quick: t = [v for v in t if v > half] + way(1 / (1 + shift), quick)
        says, last, first = [], None, 0
        if begun: z, c, first = begun[0].to(self.dev), begun[1].to(self.dev), begun[2]
        for i, (a, b) in list(enumerate(zip(t, t[1:])))[first:stop]:
            fast = a < half; now = torch.tensor([a], device=self.dev)
            if fast != last:
                for m in d.modules():
                    if isinstance(m, nets.Small): m.scale = 4. if fast else 0.
                says, last = [d.picture(*s) for s in ([seen] if fast else [seen, [torch.zeros_like(s) for s in seen]])], fast
            v = d(z, c, now, says[0])
            if not fast: v = [(1 + guide) * p - guide * q for p, q in zip(v, d(z, c, now, says[1]))]
            z, c = z - (a - b) * v[0], c - (a - b) * v[1]
            if tell: tell(i + 1, len(t) - 1)
        if stop: return (z.cpu(), c.cpu(), stop), z - b * v[0], (c - b * v[1])[0, 0].float().cpu()
        return z, c[0, 0].float().cpu()

    @torch.no_grad()
    def build(self, z, cam, splats=131072, seed=0):
        """The scene, turned so that its front is what the picture shows, and the camera of the picture: (pitch, distance, how wide it sees)."""
        n = splats // nets.Looks.EACH; scene = self.net("looks")(self.net("places").find(z, n, seed=seed), z); x, y, up = torch.nn.functional.normalize(cam[:3], dim=0).tolist(); near = float(cam[3]); r = math.hypot(x, y) or 1e-6; x, y = x / r, y / r
        M = torch.tensor([[-y, x, 0], [0, 0, 1], [x, y, 0]], device=self.dev); a = math.atan2(y, x)  # the object stands on z, a scene on y
        q = lambda w, axis: torch.tensor([math.cos(w / 2), *(math.sin(w / 2) * k for k in axis)], device=self.dev); turn = multiply(q(-math.pi / 2, (1, 0, 0)), q(-math.pi / 2 - a, (0, 0, 1)))
        scene["place"], scene["turn"] = scene["place"] @ M.T, multiply(turn.expand(len(scene["turn"]), 4), scene["turn"]); far = 1 / max(near, 1e-3); return scene, dict(pitch=math.degrees(math.asin(max(-1, min(1, up)))), far=far, half=float(cam[4]) * max(near, 1e-3) / 2)

    def __call__(self, picture, splats=131072, seed=0, fast=False, fit=True, tries=4, edit=None, **how):
        """edit: True, False or None for only when it is needed and the editor is there. Afterwards, self.edited says why the picture was changed, or self.refused why that did not work."""
        im = picture if isinstance(picture, Image.Image) else Image.open(picture); im = ImageOps.exif_transpose(im); self.cut = sharp(im, self.dev) if fit else subject(im); self.edited = self.refused = ""; can = edit is not False and fit and bool(edit or splat_solid.ready())
        sides = splat_solid.cut(self.cut) if edit or not clear(im) else {}  # somebody who cut it out by hand often left no room around it: that says nothing
        if fit and edit is not False and splat_solid.headless(self.cut, sides): raise ValueError("its head is outside of the picture, so the figure would not make sense. --as-it-is tries it anyway")
        self.why = why = "the picture cuts it off" if sides else "it is small and blurry" if splat_solid.small(self.cut) else "you asked for it" if edit else ""
        if can and why: self.change(why, seed, sides)
        try: self.make(splats, seed, fast, fit, tries, **how)
        except Flat:
            if not can or self.edited or self.refused or not self.change("it looks drawn", seed, sides): raise
            self.make(splats, seed, fast, fit, tries, **how)
        return self.scene

    def change(self, why, seed=0, sides=None):
        """A photo of a whole solid figure instead of the picture. False when that did not work or did not look like the same one."""
        if not splat_solid.ready(): raise RuntimeError("the editor is missing. To download it: python scripts/splat.py get editor")
        self.say(f"the editor makes a solid figure of it first, because {why} (2 to 4 minutes)"); self.has.clear(); torch.mps.empty_cache() if self.dev == "mps" else None  # the memory is not enough for both networks
        new, self.refused = splat_solid.solid(self.cut, subject, (seed, seed + 1), sides)
        if new: self.cut, self.edited = new, why
        return bool(new)

    def make(self, splats, seed, fast, fit, tries, **how):
        self.square, self.mask = prepare(self.cut)
        how = {**(dict(steps=8, quick=3) if fast else {}), **how}; tries = 1 if fast or not fit else tries; seen = {r: self.see(*prepare(self.cut, r)) for r in ROOMS[:tries]}; plan = [(ROOMS[i % len(ROOMS)], seed + 1000 * i, None) for i in range(tries)]
        if tries > 1: plan = self.choose(plan, seen, how)
        best = -1
        for room, s, begun in plan[:2]:  # when the front does not fit to the photo in the end, or it is an empty shell or has too many legs, the second best gets its chance
            words = self.think(seen[room], seed=s, begun=begun, **how); scene, cam = self.build(*words, splats); cam["half"] *= ROOMS[-1] / room
            if not fit: self.scene = scene; return scene
            new = self.closer(scene, cam); fits = self.fit.score()[0]; thin = flat(self.fit); good = fits - (thin < FLAT) - .5 * (hollow(self.fit) > SHELL) - .06 * min(max(0, legs(self.fit) - 2), 2)
            if good > best: self.scene, self.words, self.thin, self.fits, best, kept = new, (words[0].cpu(), words[1]), thin, fits, good, self.fit
            if best > .95: break
        self.fit = kept
        if self.thin < FLAT: raise Flat(CARD)
        return self.scene

    def choose(self, plan, seen, how):
        """Starts all attempts, looks at them from all sides when they are halfway, and sorts them: the best first. Much is decided by then, and nobody has to wait for the others to finish."""
        begun, halfway = [], []; to = lambda im: torch.from_numpy(np.array(im)).float().to(self.dev) / 255
        for room, s, _ in plan:
            so, z, cam = self.think(seen[room], seed=s, stop=HALF, **how); scene, cam = self.build(z, cam, 16384); cam["half"] *= ROOMS[-1] / room; begun.append((room, s, so)); halfway.append((scene, cam))
            if len(halfway) == 2 and all(flat(Fit(*a, to(self.square), to(self.mask)).clean()) < FLAT for a in halfway): raise Flat(CARD)  # no need to wait for the others
        self.marks, _ = judge(halfway, to(self.square), to(self.mask)); return [begun[k] for k in sorted(range(len(plan)), key=lambda k: self.marks[k][0])]

    def tones(self, back):
        front = self.cut.copy(); front.thumbnail((1024, 1024)); return torch.from_numpy(np.array(splat_solid.tones(front, Image.fromarray((back.cpu().numpy() * 255).round().astype(np.uint8), "RGBA")))).float().to(self.dev) / 255

    def closer(self, scene, cam, square=None, mask=None):
        """The scene with the real front of the photo."""
        to = lambda im: torch.from_numpy(np.array(im)).float().to(self.dev) / 255; self.fit = Fit(scene, cam, to(square or self.square), to(mask or self.mask)); small = self.cut.copy(); small.thumbnail((1024, 1024)); return self.fit.all(self.tones, splat_solid.bare_skin(small))


def photo_view(cam, size=512): return dict(view=camera(0, cam["pitch"], cam["far"]), focal=size / 2 / cam["half"], size=(size, size))


def around(scene, yaws=(0, 45, 90, 135, 180, 225, 270, 315), pitch=8, size=384, back=(1, 1, 1)):
    """Pictures of the scene from all sides, in one row."""
    with torch.no_grad(): return Image.fromarray(np.concatenate([(draw(scene, camera(y, pitch, 4), size * 3.1, (size, size), back=back)[0].cpu().numpy().clip(0, 1) * 255).astype(np.uint8) for y in yaws], 1))


def in_file(scene, least=.02):
    """The scene as files want it: y down, larger, the most visible splats first, without the nearly invisible ones."""
    s = {k: v.detach().float().cpu() for k, v in scene.items()}; keep = (s["solid"] > least).nonzero()[:, 0]; keep = keep[(-s["solid"][keep] * s["size"][keep].log().sum(-1).mul(2 / 3).exp()).argsort()]; s = {k: v[keep] for k, v in s.items()}
    flip = torch.tensor([1., -1, -1]); return dict(place=s["place"] * flip * WIDE, size=s["size"] * WIDE, turn=multiply(torch.tensor([0., 1, 0, 0]).expand(len(keep), 4), torch.nn.functional.normalize(s["turn"], dim=-1)), colour=s["colour"].clamp(0, 1), solid=s["solid"])


def to_splat(scene):
    """The bytes of a .splat file, 32 for each splat."""
    s = in_file(scene); a = np.zeros(len(s["place"]), dtype=[("place", "<f4", 3), ("size", "<f4", 3), ("colour", "u1", 4), ("turn", "u1", 4)]); a["place"], a["size"] = s["place"], s["size"]
    a["colour"] = (torch.cat([s["colour"], s["solid"][:, None]], 1) * 255).round().numpy(); a["turn"] = (s["turn"] * 128 + 128).round().clamp(0, 255).numpy(); return a.tobytes()


def to_ply(scene):
    """The bytes of a standard .ply file of 3D Gaussian splatting."""
    s = in_file(scene); solid = s["solid"].clamp(1e-6, 1 - 1e-6); names = "x y z nx ny nz f_dc_0 f_dc_1 f_dc_2 opacity scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3".split()
    a = torch.cat([s["place"], torch.zeros_like(s["place"]), (s["colour"] - .5) / .28209479177387814, (solid / (1 - solid)).log()[:, None], s["size"].log(), s["turn"]], 1).numpy().astype("<f4")
    return ("ply\nformat binary_little_endian 1.0\n" + f"element vertex {len(a)}\n" + "".join(f"property float {n}\n" for n in names) + "end_header\n").encode() + a.tobytes()


def page(items):
    """One page with everything in it. items: (name, bytes of the .splat, picture)."""
    here = Path(__file__).parent; data, figures = [], []; b64 = lambda b: base64.b64encode(b).decode()
    for i, (name, splat, im) in enumerate(items): im = im.copy(); im.thumbnail((480, 480)); f = io.BytesIO(); im.save(f, "WEBP", quality=85); data.append(dict(name=name, photo="data:image/webp;base64," + b64(f.getvalue()))); figures.append(f'<script type="text/plain" id="figure{i}">{b64(splat)}</script>')
    text = (here / "splat_view.html").read_text(encoding="utf-8")
    for mark, new in (("/*VIEWER*/", (here / "splat_view.js").read_text(encoding="utf-8")), ("/*DATA*/[]", json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")), ("<!--FIGURES-->", "\n".join(figures))): text = text.replace(mark, new, 1)
    return text


def main():
    if sys.argv[1:] in (["get"], ["get", "editor"]): splat_solid.get() if sys.argv[2:] else get(); return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("input", type=Path); p.add_argument("out", type=Path); p.add_argument("--fast", action="store_true"); p.add_argument("--tries", type=int, default=4, choices=range(1, 17), metavar="1..16"); g = p.add_mutually_exclusive_group(); g.add_argument("--as-it-is", action="store_true"); g.add_argument("--edit", action="store_true"); p.add_argument("--splats", type=int, default=131072); p.add_argument("--seed", type=int, default=0); p.add_argument("--ply", action="store_true"); p.add_argument("--weights", default=WEIGHTS); a = p.parse_args()
    if missing := [n for n in FILES if not (Path(a.weights) / n).exists()]: raise SystemExit(f"{missing[0]} is missing in {a.weights}. To download the networks (4.5 GB, once): python scripts/splat.py get")
    files = sorted(f for f in a.input.iterdir() if f.suffix.lower() in KINDS and f.name[0] != ".") if a.input.is_dir() else [a.input]
    if not files: raise SystemExit(f"No pictures in {a.input}. Kinds that work: {' '.join(sorted(KINDS))}")
    a.out.mkdir(parents=True, exist_ok=True); s = Splat(a.weights); items = []; stems = [f.stem.lower() for f in files]
    try:
        for f in files:
            t = time.time(); name = f.stem if stems.count(f.stem.lower()) == 1 else f"{f.stem}_{f.suffix[1:]}"  # a.jpg and a.png stay apart
            s.say = lambda text: print(f"{f.name}: {text}", flush=True); s.say("started")
            try: scene = s(f, a.splats, a.seed, a.fast, tries=a.tries, edit=False if a.as_it_is else True if a.edit else None)
            except Exception as e:  # one bad picture does not stop the others
                hint = "" if not isinstance(e, Flat) else f". The editor could not help: {s.refused}. Another --seed may work" if s.refused else ". Without --as-it-is, the editor can turn it into a solid figure first" if a.as_it_is else "" if splat_solid.ready() else ". The editor can turn it into a solid figure first. To download it: python scripts/splat.py get editor"
                print(f"{f.name}: skipped, {str(e) or type(e).__name__}{hint}", flush=True); continue
            b = to_splat(scene); (a.out / (name + ".splat")).write_bytes(b); a.ply and (a.out / (name + ".ply")).write_bytes(to_ply(scene)); s.cut.thumbnail((480, 480)); items.append((name, b, s.cut)); print(f"{f.name} -> {a.out / (name + '.splat')} ({len(b) // 32:,} splats, {len(b) / 1e6:.1f} MB, {time.time() - t:.0f} s)" + (f". The editor changed it first, because {s.edited}" if s.edited else f". The editor could not help: {s.refused}" if s.refused else f". The editor would help, because {s.why}. To download it: python scripts/splat.py get editor" if s.why and not a.as_it_is and not splat_solid.ready() else "") + ("" if s.fits > .95 else ". The front does not fit well: have a look"), flush=True)
    finally:  # also when somebody stops it halfway
        if items: (a.out / "index.html").write_text(page(items), encoding="utf-8"); print(f"Open {a.out / 'index.html'} to see {'it' if len(items) == 1 else 'them'}")
    if not items: raise SystemExit("Nothing was made")


if __name__ == "__main__": main()
