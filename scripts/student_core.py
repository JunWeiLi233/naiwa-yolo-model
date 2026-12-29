"""What all student models share. They run on a plain processor and need only: pip install onnxruntime numpy pillow opencv-python

The model files are in model/student. By default up to 4 processor cores are used; set NAIWA_THREADS=2 to use fewer.
"""
import functools, os, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from gallery_check import KINDS, ROOT, frames, open_picture  # these need only Pillow

MODELS = ROOT / "model" / "student"
THREADS = int(os.environ.get("NAIWA_THREADS", 0)) or min(4, os.cpu_count() or 1)
SIDE = 224      # both views of a picture are resized to this square


@functools.lru_cache(None)
def net(name):
    """The model file model/student/name.onnx, or another path. Loaded once."""
    import onnxruntime as ort
    o = ort.SessionOptions(); o.intra_op_num_threads = THREADS; o.inter_op_num_threads = 1; o.log_severity_level = 3
    o.enable_cpu_mem_arena = False; o.add_session_config_entry("session.intra_op.allow_spinning", "0")      # less memory, and a quiet processor while nothing happens
    return ort.InferenceSession(str(name if str(name).endswith(".onnx") else MODELS / f"{name}.onnx"), o, providers=["CPUExecutionProvider"])


def run(name, *inputs):
    """All outputs of a model, as numpy arrays."""
    s = net(name); return s.run(None, {i.name: x for i, x in zip(s.get_inputs(), inputs)})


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


def tiles(im, side=SIDE):
    """The whole picture and 13 overlapping parts of it, so that small logos are seen too. The same rule as tag.tiles."""
    w, h = im.size; out = [im]
    for k in (2, 3):
        s = 1.35 / k
        for i in range(k):
            for j in range(k): x, y = (1 - s) * i / (k - 1) * w, (1 - s) * j / (k - 1) * h; out.append(im.crop((int(x), int(y), max(int(x + s * w), int(x) + 1), max(int(y + s * h), int(y) + 1))))
    return np.stack([square(t, side) for t in out])


def unit(x, axis=-1): return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), 1e-12)


def sigmoid(x): return 1 / (1 + np.exp(-np.clip(x, -60, 60)))
