"""Remove the watermark from a 奶蛙 picture and make it large and sharp, ready to download. The light version of restore.py, for a plain processor without PyTorch.

usage: student_restore.py PICTURE_OR_FOLDER OUT [--size 2048] [--erase-only] [--marks] [--keep-text]

--size        longest side of the result: pictures are enlarged up to 8 times, and never beyond this
--erase-only  remove the watermark, keep the size
--keep-text   do not draw blurry captions again with clean letters (this step works only on macOS)
--marks       also save NAME_marks.png, with everything that was treated as watermark in red

Needs model/student/restore_erase.onnx, restore_grow4.onnx and restore_grow2.onnx. With an index made by student_restore_library.py
it takes real detail from a larger copy of the same picture. There is no --detail: one small network makes what the enlarger
and the detail model of restore.py make together.
"""
import argparse, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from restore_text import redraw
from student_core import MODELS, THREADS, net, run

INDEX = Path(__file__).parent.parent / "review" / "student_restore_library.npz"
KINDS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp"}
ERASE, GROW4, GROW2 = "restore_erase", "restore_grow4", "restore_grow2"


def to_array(im): return np.asarray(im, np.float32) / 255
def to_image(a): return Image.fromarray(np.rint(np.clip(a, 0, 1) * 255).astype(np.uint8))


def resize(a, h, w):
    """Bicubic; when it shrinks, over all pixels. The same numbers as resize() in restore.py. a: height x width x 3."""
    if a.shape[:2] == (h, w): return a
    return np.clip(np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(a[..., i]), "F").resize((w, h), Image.BICUBIC)) for i in range(a.shape[2])], -1), 0, 1)


def pad(a, top, bottom, left, right): return cv2.copyMakeBorder(a, top, bottom, left, right, cv2.BORDER_REPLICATE)
def layers(a): return np.ascontiguousarray(a.transpose(2, 0, 1)[None], np.float32)


def tiled(name, a, times, tile, edge, unit):
    """Runs a network that enlarges `times` times on overlapping parts of equal size, so that large pictures fit in memory. unit: its input sides must be divisible by this."""
    h, w = a.shape[:2]; ny, nx = -(-h // tile), -(-w // tile); th, tw = (-(-v // (n * unit)) * unit for v, n in ((h, ny), (w, nx)))
    big = pad(a, edge, edge + ny * th - h, edge, edge + nx * tw - w); out = np.empty((h * times, w * times, 3), np.float32)
    for i in range(ny):
        for j in range(nx):
            t, l = i * th, j * tw; b, r = min(t + th, h), min(l + tw, w)
            y = run(name, layers(big[t:t + th + 2 * edge, l:l + tw + 2 * edge]))[0][0]
            out[t * times:b * times, l * times:r * times] = y[:, edge * times:(edge + b - t) * times, edge * times:(edge + r - l) * times].transpose(1, 2, 0)
    return np.clip(out, 0, 1, out=out)


class Restore:
    def __init__(self, erase=ERASE, grow4=GROW4, grow2=GROW2, library=INDEX):
        """The first three: names in model/student, or paths of .onnx files. library: an index file, or None."""
        self.nets, self.library, self.used = (erase, grow4, grow2), None, (None, 0.); cv2.setNumThreads(THREADS)
        for n in self.nets:
            f = Path(n if str(n).endswith(".onnx") else MODELS / f"{n}.onnx")
            if not f.exists(): raise FileNotFoundError(f"the model file {f} is missing")
            net(n)
        if library and Path(library).exists():
            try: from student_restore_library import Library; self.library = Library(library)
            except Exception as e: print(f"restoring without real detail from the collection: {e}", file=sys.stderr)

    def look(self, a):
        """The raw answer of the eraser: a clean picture, and how sure it is that each pixel is a watermark (logits)."""
        h, w = a.shape[:2]; y, z = run(self.nets[0], layers(pad(a, 0, -h % 16, 0, -w % 16))); return np.clip(y[0].transpose(1, 2, 0)[:h, :w], 0, 1), z[0, 0, :h, :w]

    def erase(self, x, longest=1024):
        """x: height x width x 3, 0..1. Returns the picture without watermark, and the part that was replaced (height x width, 0..1)."""
        h, w = x.shape[:2]; k = 1.33 if max(h, w) <= 500 else min(1, longest / max(h, w))  # small marks are easier to remove a little enlarged
        y, z = self.look(resize(x, round(h * k), round(w * k)) if k != 1 else x); mark = cv2.dilate((z > 0).astype(np.float32), np.ones((3, 3)))
        if not mark.any(): return x, np.zeros((h, w), np.float32)
        if k != 1: y, mark = resize(y, h, w), cv2.resize(mark, (w, h), interpolation=cv2.INTER_LINEAR)
        return x + (y - x) * mark[..., None], mark

    def four(self, x): return tiled(self.nets[1], x, 4, 256, 24, 4)
    def two(self, x): return tiled(self.nets[2], x, 2, 512, 48, 8)

    def grow(self, x, h, w):
        """To h x w, repaired and with believable detail. The networks always work at about a quarter of the size of the result, so the time depends on the result and not on the picture."""
        have, want = max(x.shape[:2]), max(h, w); k = want / have
        if k <= 1.05: return resize(x, h, w)
        if k < 3:  # packs 2 x 2 pixels, so nothing of a larger picture is lost
            m = max(want / 2, min(have, want * .625)) / want; return resize(self.two(resize(x, round(h * m), round(w * m))), h, w)
        y = self.four(x)
        return resize(y, h, w) if k <= 4.4 else resize(self.two(resize(y, round(h / 2), round(w / 2))), h, w)

    def original(self, x, skip=None):
        """x: a picture without watermark. Returns a larger original from the library as (picture, scale, matrix, path), or None."""
        found = self.library.find(to_image(x), skip) if self.library else None
        if not found: return None
        from student_restore_library import open_rgb
        path, flip, scale, m, _ = found; big = self.erase(to_array(open_rgb(path)))[0]; return big[:, ::-1] if flip else big, scale, m, path

    def __call__(self, picture, size=2048, enlarge=True, marks=False, text=True):
        """picture: a path or PIL image. Returns the restored PIL image, or (image, marks) when marks is set.

        Afterwards self.used holds the path of the original that gave real detail (None without one) and the part of the picture it covers."""
        self.used = None, 0.
        im = ImageOps.exif_transpose(picture if isinstance(picture, Image.Image) else Image.open(picture)); alpha = None
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:  # stickers: keep the see-through background
            im = im.convert("RGBA"); alpha = im.getchannel("A"); alpha = None if alpha.getextrema()[0] == 255 else alpha
            back = Image.new("RGB", im.size, "white"); back.paste(im, mask=im.getchannel("A")); im = back
        im = im.convert("RGB"); x, mark = self.erase(to_array(im))
        if enlarge and max(im.size) < size:
            found = self.original(x, None if isinstance(picture, Image.Image) else picture); h0, w0 = x.shape[:2]; k = min(8, size / max(h0, w0)); h, w = round(h0 * k), round(w0 * k); y = self.grow(x, h, w)
            if found:
                from student_restore_library import blend
                big, scale, m, path = found; n = min(max(k / scale, 1), 4)
                if n > 1.1: big = self.grow(big, *(round(v * n) for v in big.shape[:2])); m = m * n + np.array([[0, 0, .5 * n - .5]] * 2)
                y, real = blend(x, y, np.ascontiguousarray(big), m); self.used = path, float(real.mean()); del big, real
            if text: y = redraw(y, k).astype(np.float32)
            # a hardly visible grain, because perfectly smooth areas look like plastic
            g = cv2.blur(np.random.default_rng(0).standard_normal((h, w), np.float32), (3, 3), borderType=cv2.BORDER_REFLECT_101); v = y.mean(2); y = y + (.012 * g * np.clip(4 * v * (1 - v), 0, 1))[..., None]; x = y
        out = to_image(x)
        if alpha is not None: out.putalpha(alpha.resize(out.size, Image.LANCZOS))
        if not marks: return out
        shown = np.array(im); shown[mark > .5] = (255, 0, 0); return out, Image.fromarray(shown)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("source", type=Path); a.add_argument("out", type=Path); a.add_argument("--size", type=int, default=2048)
    a.add_argument("--erase-only", action="store_true"); a.add_argument("--marks", action="store_true"); a.add_argument("--keep-text", action="store_true"); a.add_argument("--models", type=Path, default=MODELS, help="folder with the three restore_*.onnx files"); a = a.parse_args()
    if not a.source.exists(): sys.exit(f"not found: {a.source}")
    files = sorted(f for f in a.source.iterdir() if f.suffix.lower() in KINDS) if a.source.is_dir() else [a.source]
    if a.out.resolve() == (a.source if a.source.is_dir() else a.source.parent).resolve(): sys.exit("OUT must be another folder, so that your originals are not overwritten")
    try: restore = Restore(*(str(a.models / f"{n}.onnx") for n in (ERASE, GROW4, GROW2)))
    except FileNotFoundError as e: sys.exit(str(e))
    a.out.mkdir(parents=True, exist_ok=True); stems = [f.stem for f in files]
    for f in files:
        try: im, marks = restore(f, a.size, not a.erase_only, True, not a.keep_text)
        except OSError as e: print(f"{f.name}: cannot be read ({e})"); continue
        name = f.stem if stems.count(f.stem) == 1 else f"{f.stem}_{f.suffix[1:]}"  # a.jpg and a.webp stay apart
        to = a.out / (name + (".png" if im.mode == "RGBA" or f.suffix.lower() in (".png", ".gif") else ".jpg")); im.save(to, quality=95)
        if a.marks: marks.save(a.out / f"{name}_marks.png")
        print(f"{f.name} -> {to} ({im.width} x {im.height})" + (f", {restore.used[1]:.0%} real detail from {Path(restore.used[0]).name}" if restore.used[0] else ""), flush=True)
