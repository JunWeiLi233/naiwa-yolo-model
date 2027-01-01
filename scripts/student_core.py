"""What all student models share. They run on a plain processor and need only: pip install onnxruntime numpy pillow opencv-python

The model files are in model/student. By default up to 4 processor cores are used; set NAIWA_THREADS=2 to use fewer.
Networks stay in memory after their first use. With NAIWA_NETS=1 only the last one does: 12 to 32% less memory for a program that uses several, and 1 to 2 seconds more for each picture.
"""
import os, sys, threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from gallery_check import KINDS, ROOT, frames  # these need only Pillow

MODELS = ROOT / "model" / "student"
THREADS = int(os.environ.get("NAIWA_THREADS", 0)) or min(4, os.cpu_count() or 1)
SIDE = 224      # both views of a picture are resized to this square
STAY = int(os.environ.get("NAIWA_NETS", 0)) or 99       # so many networks stay in memory
HUGE = 4096     # a photo with a longer side is read smaller: no program here looks at more than 2048 pixels, except restoring, which reads its pictures itself
PACKED = ("look", "cut", "paint", "figure")      # these keep their 8-bit tables in memory and unpack one at a time while they work: up to half of the memory, the same answers. The small networks and second.onnx gain little or nothing by it
loaded = OrderedDict()      # name: network, the last used one at the end
lock = threading.RLock()    # a server may ask from several threads


def net(name):
    """The model file model/student/name.onnx, or another path. Loaded once."""
    with lock:
        if name in loaded: loaded.move_to_end(name)
        else: let_go(max(0, len(loaded) + 1 - STAY)); loaded[name] = load(name)
        return loaded[name]


def let_go(n=99):
    """The n networks that were not used for the longest time leave the memory. They come back by themselves when they are needed."""
    with lock:
        for k in list(loaded)[:n]: del loaded[k]


net.cache_clear = let_go        # the name it had before


def file_of(name): return Path(name) if str(name).endswith(".onnx") else MODELS / f"{name}.onnx"


def load(name):
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = THREADS; o.inter_op_num_threads = 1; o.log_severity_level = 3
    o.enable_cpu_mem_arena = o.enable_mem_pattern = False; o.add_session_config_entry("session.intra_op.allow_spinning", "0")      # less memory, and a quiet processor while nothing happens
    if file_of(name).stem in PACKED: o.add_session_config_entry("optimization.disable_specified_optimizers", "ConstantFolding")
    return ort.InferenceSession(str(file_of(name)), o, providers=["CPUExecutionProvider"])


def run(name, *inputs):
    """All outputs of a model, as numpy arrays."""
    s = net(name); return s.run(None, {i.name: x for i, x in zip(s.get_inputs(), inputs)})


def upright(path, frame=0):
    """The picture as it was saved, turned as its EXIF note says. A JPEG photo longer than HUGE is read at 1/2 of its size, a gigantic one at 1/4 or 1/8 with at least HUGE pixels left. The short side keeps at least 1024 pixels, so nothing is lost in long strips."""
    with Image.open(path) as im:
        if frame: im.seek(frame)
        s = next((s for s in (8, 4, 2) if min(im.size) >= 1024 * s and max(im.size) >= (HUGE * s if s > 2 else HUGE)), 1) if im.format in ("JPEG", "MPO") and max(im.size) > HUGE else 1
        if s > 1: im.draft("RGB", (im.width // s, im.height // s))
        ImageOps.exif_transpose(im, in_place=True); return eight_bits(im)


def eight_bits(im):
    """A grey picture with 16 bits (some scanners and drawing programs) would become white, because Pillow cuts off everything above 255."""
    return Image.fromarray((np.asarray(im) >> 8).astype(np.uint8)) if im.mode.startswith("I;16") else im


def open_picture(path, frame=0):
    """The same picture as gallery_check.open_picture gives, but never three times in memory."""
    im = upright(path, frame)
    if im.mode in ("RGBA", "LA", "P"):      # see-through parts become white, as on a web page
        im = im.convert("RGBA"); im = Image.alpha_composite(Image.new("RGBA", im.size, "white"), im)
    return im if im.mode == "RGB" else im.convert("RGB")


def pixels(im):
    """The same as np.asarray(im) for an RGB picture. That needs the memory twice, this does not."""
    out = np.empty((im.height, im.width, 3), np.uint8)
    for y in range(0, im.height, 256): out[y:y + 256] = np.asarray(im.crop((0, y, im.width, min(im.height, y + 256))))
    return out


def smaller(im, most, how=Image.BICUBIC):
    """im.thumbnail((most, most), how) that leaves im as it is, without copying a large picture first."""
    w, h = im.size
    if max(w, h) <= most: return im
    near = lambda v, off: max(min(int(v), -int(-v // 1), key=off), 1); a = w / h; size = (near(most * a, lambda n: abs(a - n / most)), most) if a <= 1 else (most, near(most / a, lambda n: 0 if n == 0 else abs(a - most / n))); return im.resize(size, how, reducing_gap=2.)


def pictures(path):
    """The picture files in a folder, or the one file."""
    path = Path(path); return sorted(f for f in path.iterdir() if f.is_file() and not f.is_symlink() and not f.name.startswith(".") and f.suffix.lower() in KINDS) if path.is_dir() else [path]


def square(im, side=SIDE): return np.asarray(im.resize((side, side), Image.BICUBIC), np.uint8).transpose(2, 0, 1)


def crop(im, boxes):
    """The part of the picture with 奶蛙 in it. boxes: [x0, y0, x1, y1, confidence] as fractions of the picture. The same rule as similar.views."""
    sure = [b for b in boxes if b[4] >= .25] or sorted(boxes, key=lambda b: -b[4])[:1]
    if not sure: return im
    w, h = im.size; x0, y0, x1, y1 = min(b[0] for b in sure) * w, min(b[1] for b in sure) * h, max(b[2] for b in sure) * w, max(b[3] for b in sure) * h
    m = .04 * max(x1 - x0, y1 - y0); return im.crop((int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(w, x1 + m)), int(min(h, y1 + m))))


def views(im, boxes, side=SIDE): return np.stack([square(im, side), square(crop(im, boxes), side)])


def tiles(im, side=SIDE, only=None):
    """The whole picture and 13 overlapping parts of it, so that small logos are seen too. The same rule as tag.tiles. only: the numbers of the parts that are wanted, 0 is the whole picture."""
    w, h = im.size; out = [(0, 0, w, h)]
    for k in (2, 3):
        s = 1.35 / k
        for i in range(k):
            for j in range(k): x, y = (1 - s) * i / (k - 1) * w, (1 - s) * j / (k - 1) * h; out.append((int(x), int(y), max(int(x + s * w), int(x) + 1), max(int(y + s * h), int(y) + 1)))
    return np.stack([square(im.crop(out[i]) if i else im, side) for i in (range(len(out)) if only is None else only)])


def unit(x, axis=-1): return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -60, 60)))
