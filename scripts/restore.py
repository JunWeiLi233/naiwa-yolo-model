"""Remove the watermark from a 奶蛙 picture and make it large and sharp, ready to download.

usage: restore.py PICTURE_OR_FOLDER OUT [--size 2048] [--erase-only] [--marks] [--detail 0.5] [--keep-text]
       restore.py get-detail                                     download the detail model (1.9 GB) from GitHub into model/detail.pt
       restore.py pack ERASE.pt UPSCALE.pt model/restore.pt      join the two trained parts into one file

--size        longest side of the result: pictures are enlarged up to 8 times (4 without model/detail.pt), and never beyond this
--erase-only  remove the watermark, keep the size
--detail      how much invented detail to mix in, 0 to 1 (default: 0.75 for small pictures, 0.4 for large ones). Needs model/detail.pt
--keep-text   do not draw blurry captions again with clean letters
--marks       also save NAME_marks.png, with everything that was treated as watermark in red
"""
import argparse, hashlib, sys, urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from restore_nets import Eraser, Upscaler
from restore_library import INDEX, blend, open_rgb
from restore_sd import Detail
from restore_text import redraw

MODEL = Path(__file__).parent.parent / "model" / "restore.pt"
DETAIL = MODEL.with_name("detail.pt")
DETAIL_URL = "https://github.com/JunWeiLi233/naiwa-yolo-model/releases/download/restore-detail-v1/detail.pt"
DETAIL_SHA = "d689e517ec0b922c0238b78b8fdf588e008c3d491c726e06d4b482b510698110"
KINDS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}


def to_tensor(im): return torch.from_numpy(np.array(im)).permute(2, 0, 1)[None].float() / 255
def to_image(x): return Image.fromarray((x[0].clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())
def resize(x, h, w): return F.interpolate(x, (h, w), mode="bicubic", antialias=True, align_corners=False).clamp(0, 1)


class Restore:
    def __init__(self, model=MODEL, device=None, detail=DETAIL, library=INDEX):
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        parts = torch.load(model, map_location="cpu", weights_only=True)
        self.eraser, self.upscaler = Eraser(), Upscaler()
        for net, key in ((self.eraser, "erase"), (self.upscaler, "upscale")):
            net.load_state_dict({k: v.float() for k, v in parts[key].items()}); net.to(self.device).eval()
        self.library = self.detail = None
        if library and Path(library).exists():
            from restore_library import Library
            self.library = Library(library)
        if detail and Path(detail).exists():
            with torch.device("meta"): self.detail = Detail()
            self.detail.load_state_dict(torch.load(detail, map_location="cpu", weights_only=True, mmap=True), assign=True)
            self.kind = torch.float32 if self.device == "cpu" else torch.float16; self.detail.to(self.device, self.kind).eval()

    @torch.no_grad()
    def erase(self, x, longest=1024):
        """x: 1 x 3 x H x W, 0..1. Returns the picture without watermark, and the part that was replaced (0..1)."""
        h, w = x.shape[2:]; k = 1.33 if max(h, w) <= 500 else min(1, longest / max(h, w))  # small marks are easier to remove a little enlarged
        small = resize(x, round(h * k), round(w * k)) if k != 1 else x
        sh, sw = small.shape[2:]; y, z = self.eraser(F.pad(small, (0, -sw % 8, 0, -sh % 8), mode="replicate"))
        y, z = y[..., :sh, :sw].clamp(0, 1), z[..., :sh, :sw]
        mark = F.max_pool2d((z.sigmoid() > 0.5).float(), 3, 1, 1)
        if k != 1: y, mark = resize(y, h, w), F.interpolate(mark, (h, w), mode="bilinear", align_corners=False)
        return x * (1 - mark) + y * mark, mark

    @torch.no_grad()
    def enlarge(self, x, tile=256, edge=16):
        """4 times larger. Works on overlapping tiles, so large pictures fit in memory."""
        h, w = x.shape[2:]; out = torch.zeros(1, 3, h * 4, w * 4, device=x.device); x = F.pad(x, (edge,) * 4, mode="replicate")
        for t in range(0, h, tile):
            for l in range(0, w, tile):
                b, r = min(t + tile, h), min(l + tile, w); y = self.upscaler(x[..., t:b + 2 * edge, l:r + 2 * edge])
                out[..., t * 4:b * 4, l * 4:r * 4] = y[..., edge * 4:(edge + b - t) * 4, edge * 4:(edge + r - l) * 4]
        return out.clamp(0, 1)

    @torch.no_grad()
    def refine(self, x, sharp, amount=None, longest=800):
        """Adds real-looking detail. x: the small picture, sharp: the same after enlarge(). Returns a picture of about `longest` pixels, or as large as x.

        amount: 0 is all `sharp`, 1 is all detail model. By default .75 for small pictures, less for large ones, which need less invented detail."""
        if amount is None: amount = min(max(.75 - (max(x.shape[2:]) - 500) / 1500, .4), .75)
        k = min(max(longest, max(x.shape[2:])), 1280) / max(x.shape[2:]); h, w = round(x.shape[2] * k), round(x.shape[3] * k)
        sharp = resize(sharp, h, w); both = (resize(x, h, w) + sharp) / 2  # x still has the fine texture, sharp has the clean edges
        y = self.detail(F.pad(both, (0, -w % 64, 0, -h % 64), mode="replicate").to(self.kind))[..., :h, :w].float()
        def blur(z, r=8): return F.avg_pool2d(F.pad(z, (r,) * 4, mode="replicate"), 2 * r + 1, 1)
        g, d = y.mean(1, keepdim=True), sharp - y; mg, md = blur(g), blur(d); k = (blur(g * d) - mg * md) / (blur(g * g) - mg * mg + 1e-3)
        y = (y + blur(k) * g + blur(md - k * mg)).clamp(0, 1)  # brightness and colours stay the ones of the picture; following the edges of y avoids a glow around them
        return sharp + amount * (y - sharp)

    def original(self, x, skip=None):
        """x: a picture without watermark. Returns a larger original from the library as (picture, scale, matrix, path), or None."""
        found = self.library.find(to_image(x), skip) if self.library else None
        if not found: return None
        path, flip, scale, m, _ = found; big = to_tensor(open_rgb(path)).to(self.device); big = self.erase(big)[0]
        return big.flip(3) if flip else big, scale, m, path

    def grow(self, y, h, w):
        """To h x w with crisp outlines."""
        return resize(self.enlarge(y), h, w) if max(h, w) > 1.1 * max(y.shape[2:]) else resize(y, h, w)

    def __call__(self, picture, size=2048, enlarge=True, marks=False, detail=None, text=True):
        """picture: a path or PIL image. Returns the restored PIL image, or (image, marks) when marks is set.

        Afterwards self.used holds the path of the original that gave real detail (None without one) and the part of the picture it covers."""
        self.used = None, 0.
        im = ImageOps.exif_transpose(picture if isinstance(picture, Image.Image) else Image.open(picture)); alpha = None
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:  # stickers: keep the see-through background
            im = im.convert("RGBA"); alpha = im.getchannel("A"); alpha = None if alpha.getextrema()[0] == 255 else alpha
            back = Image.new("RGB", im.size, "white"); back.paste(im, mask=im.getchannel("A")); im = back
        im = im.convert("RGB"); x = to_tensor(im).to(self.device); x, mark = self.erase(x)
        if enlarge and max(im.size) < size:
            found = self.original(x, None if isinstance(picture, Image.Image) else picture)
            h0, w0 = x.shape[2:]; fine = self.detail and detail != 0; k = min(8 if found or fine else 4, size / max(h0, w0)); h, w = round(h0 * k), round(w0 * k); y = self.enlarge(x)
            y = self.grow(self.refine(x, y, detail), h, w) if fine else resize(y, h, w)
            if found:
                big, scale, m, path = found; n = min(max(k / scale, 1), 4); bh, bw = (round(v * n) for v in big.shape[2:])
                if n > 1.1: big = self.grow(self.refine(big, self.enlarge(big), .4 if detail is None else detail) if fine else big, bh, bw); m = m * n + np.array([[0, 0, .5 * n - .5]] * 2)
                y, real = blend(*(v[0].permute(1, 2, 0).cpu().numpy() for v in (x, y, big)), m); y = torch.from_numpy(y).permute(2, 0, 1)[None]; self.used = path, float(real.mean())
            if text: y = torch.from_numpy(redraw(y[0].permute(1, 2, 0).cpu().numpy(), k)).permute(2, 0, 1)[None].float()
            if fine:  # a hardly visible grain, because perfectly smooth areas look like plastic
                y = y.cpu(); g = torch.randn(1, 1, h, w, generator=torch.Generator().manual_seed(0)); g = F.avg_pool2d(F.pad(g, (1,) * 4, mode="reflect"), 3, 1) * 3; v = y.mean(1, keepdim=True); y = y + .004 * g * (4 * v * (1 - v)).clamp(0, 1)
            x = y
        out = to_image(x)
        if alpha is not None: out.putalpha(alpha.resize(out.size, Image.LANCZOS))
        if not marks: return out
        shown = np.array(im); shown[mark[0, 0].cpu().numpy() > 0.5] = (255, 0, 0)
        return out, Image.fromarray(shown)


def pack(erase, upscale, out):
    half = lambda f: {k: v.half().contiguous() for k, v in torch.load(f, map_location="cpu", weights_only=True).items()}
    torch.save({"erase": half(erase), "upscale": half(upscale)}, out)


def get_detail(to=DETAIL, url=DETAIL_URL, sha=DETAIL_SHA):
    """Downloads the detail model. It gets its final name only when it is complete and right."""
    if to.exists(): print(f"{to} is already there"); return
    part, seen, done, shown = to.with_name(to.name + ".part"), hashlib.sha256(), 0, -1
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            while block := r.read(1 << 20):
                f.write(block); seen.update(block); done += len(block)
                if total and done * 20 // total > shown: shown = done * 20 // total; print(f"{done / 1e9:.2f} of {total / 1e9:.2f} GB", flush=True)
        if seen.hexdigest() != sha: sys.exit("the download is damaged or incomplete, please try again")
        part.replace(to); print(f"saved {to}")
    except OSError as e: sys.exit(f"download failed: {e}")
    finally: part.unlink(missing_ok=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["get-detail"]: get_detail(); sys.exit()
    if sys.argv[1:2] == ["pack"]: pack(*sys.argv[2:5]); sys.exit()
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("source", type=Path); a.add_argument("out", type=Path); a.add_argument("--size", type=int, default=2048)
    a.add_argument("--erase-only", action="store_true"); a.add_argument("--marks", action="store_true"); a.add_argument("--model", default=MODEL); a.add_argument("--detail", type=float); a.add_argument("--keep-text", action="store_true"); a = a.parse_args()
    files = sorted(f for f in a.source.iterdir() if f.suffix.lower() in KINDS) if a.source.is_dir() else [a.source]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.out.resolve() == (a.source if a.source.is_dir() else a.source.parent).resolve(): sys.exit("OUT must be another folder, so that your originals are not overwritten")
    run = Restore(a.model)
    if not run.detail and not a.erase_only: print("model/detail.pt is missing: enlarging without the detail step. To get it (1.9 GB): python scripts/restore.py get-detail")
    stems = [f.stem for f in files]
    for f in files:
        try: im, marks = run(f, a.size, not a.erase_only, True, a.detail, not a.keep_text)
        except OSError as e: print(f"{f.name}: cannot be read ({e})"); continue
        name = f.stem if stems.count(f.stem) == 1 else f"{f.stem}_{f.suffix[1:]}"  # a.jpg and a.webp stay apart
        to = a.out / (name + (".png" if im.mode == "RGBA" or f.suffix.lower() in (".png", ".gif") else ".jpg")); im.save(to, quality=95)
        if a.marks: marks.save(a.out / f"{name}_marks.png")
        print(f"{f.name} -> {to} ({im.width} x {im.height})" + (f", {run.used[1]:.0%} real detail from {Path(run.used[0]).name}" if run.used[0] else ""), flush=True)
