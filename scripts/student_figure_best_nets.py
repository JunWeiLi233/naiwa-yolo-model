"""For student_figure_best.py: the files in model/student/best, and what they answer. They are the networks of splat.py in 8 bits, run one after the other on a plain processor, and each one is let go before the next. No PyTorch here. student_figure_best_make.py writes the files."""
import hashlib, json, math, threading

import numpy as np

from student_core import MODELS, THREADS

FILES, SPLATS = MODELS / "best", 131072
DOWNLOAD = ""       # where the ten files can be downloaded. Empty: nowhere yet, and then nobody is told about it
SIZES = {           # bytes and sha256 of each file. Somebody who makes the files with other versions of the packages can get other ones: they stand in model/student/best/made.json
    "step_8.onnx": (417533494, "95c900854d09b7afccf216c3e3f2507635cad55fcdff412a3f2e1da182ddb42a"),          # one step from noise to the words that describe the figure
    "dino_48_768.onnx": (676888657, "f6ffdaf4b06f8165a354f163e1d66c4ac3139ecd20f49a862a25ad5e82160973"),     # what is in the picture: the last 11 layers in 8 bits, the others in 4
    "vae_8_768.onnx": (34696452, "c9b4b6d0fa9e8de5b86a67597acfb3e2e8201b551525dfbd26d830c822e33490"),        # how it looks
    "see_8.onnx": (37063330, "bd6d6da94754acce7b428b15ff6eaf467a77d504e53e064b887bd3b7b835f25a"),            # both of them as words for step_8
    "places_8.onnx": (57651745, "61f6bd5131dc6913d610bda9e62307a296cef2fdd6bb10c07309c32ab002f70d"),         # where the surface is
    "looks_8.onnx": (269240999, "f821835ac5b0398db726f9dec9033e5ee7507ae3ae029f1f88fda8023b3390ba"),         # the splats on it
    "noise_0.npz": (524798, "9bd016398b1b88368d4c50c8d8482dbc818ea936da5312bbca3b82c080c7429b"), "noise_1.npz": (524798, "563245d7f5dc2b29015ce6e707f3e729d4d1f5ca97ad1c4333cf8d5f914f4b60"),      # the random beginnings of --seed 0 to 3
    "noise_2.npz": (524798, "6a599dffdde71425b3b8304ad6d5136608cce7dc78db8b6d73096ee2c0f48c27"), "noise_3.npz": (524798, "72d13abb86075049c7d770c09411ba3c9755344a4e3c6abac643a7ea1dd3ddfd")}


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as d:
        while b := d.read(1 << 22): h.update(b)
    return h.hexdigest()


def made(folder):
    """made.json: size and sha256 of the files that were made here and are not byte for byte ours."""
    try: return {k: (int(size), str(code)) for k, (size, code) in json.loads((folder / "made.json").read_text(encoding="utf-8")).items() if k in SIZES}
    except (OSError, ValueError, TypeError, AttributeError): return {}      # there is none, or it is broken: then such files count as broken too, and making them again repairs it


def wrong(folder=FILES):
    """What is missing, cut off or broken: {name: what is wrong with it}."""
    want = {**SIZES, **made(folder)}; out = {}
    for k, (size, code) in want.items():
        f = folder / k
        if not f.exists(): out[k] = "is missing"
        elif f.stat().st_size != size: out[k] = f"is not complete: it has {f.stat().st_size:,} bytes instead of {size:,}"
        elif sha(f) != code: out[k] = "is broken: it has the right size, but not the right content"
    return out


def check():
    """Stops with a clear message when a file is not as it should be. It reads all of them, which takes a few seconds: little against the minutes that follow, and a broken file would only show in a ruined figure."""
    bad = wrong()
    if bad: raise SystemExit(f"--best needs ten files in {FILES} ({sum(v[0] for v in SIZES.values()) / 1e9:.1f} GB):\n" + "".join(f"  {k} {v}\n" for k, v in bad.items()) + (f"Download them from {DOWNLOAD}\nOr make them" if DOWNLOAD else "You can make them") + " on a computer with PyTorch and 16 GB of memory:\n  python scripts/splat.py get\n  python scripts/student_figure_best_make.py\nWithout --best the program makes a simpler figure and needs none of them.")


class Net:
    """One network. lean: without the quick kernels for ARM, which need twice the memory for pictures."""
    def __init__(self, name, lean=False):
        import onnxruntime as ort
        o = ort.SessionOptions(); lean and o.add_session_config_entry("mlas.disable_kleidiai", "1"); o.intra_op_num_threads = THREADS; o.inter_op_num_threads = 1; o.enable_cpu_mem_arena = False; o.add_session_config_entry("session.intra_op.allow_spinning", "0"); o.log_severity_level = 3
        self.net, self.how = ort.InferenceSession(str(FILES / f"{name}.onnx"), o, providers=["CPUExecutionProvider"]), ort.RunOptions

    def __call__(self, want=None, **x):
        """The answers. One of them can take minutes, and Python hears Ctrl+C only between two calls: so the network works beside it and is told to stop."""
        how, got = self.how(), {}
        def work():
            try: got["y"] = self.net.run(want, x, how)
            except Exception as e: got["e"] = e
        t = threading.Thread(target=work); t.start()
        try:
            while t.is_alive(): t.join(.2)
        except BaseException: how.terminate = True; t.join(); raise
        if "e" in got: raise got["e"]
        return got["y"]


def brighter(square, mask):
    """The networks know every object on black, so a dark one is shown to them brighter. As Splat.see()."""
    x, m = np.asarray(square, np.float32) / 255, np.asarray(mask, np.float32) / 255; light = float(np.sort(x.mean(2)[m > .5])[((m > .5).sum() - 1) // 2]); power = min(1., max(.5, math.log(.5) / math.log(min(max(light, .01), .99)))); return (m[..., None] * (.04 + .96 * x.clip(1e-4) ** power)).transpose(2, 0, 1)[None].astype(np.float32)


def places(z, n, levels=8, seed=0):
    """n points on the surface, as Places.find(): space is cut into 8 parts again and again."""
    net = Net("places_8"); r = np.random.default_rng(seed); at, count = np.zeros((1, 3), np.int64), np.array([n]); child = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)])
    for l in range(1, levels + 1):
        x = ((at + .5) / 2 ** (l - 1)).astype(np.float32); p = np.concatenate([net(x=x[None, i:i + 2048], level=np.array([2. ** l], np.float32), z=z)[0][0] for i in range(0, len(x), 2048)]).cumsum(-1)
        who = np.repeat(np.arange(len(at)), count); i = np.arange(n) - (count.cumsum() - count)[who]; u = (r.random(len(at))[who] + i) / count[who]; which = (p[who] < u[:, None]).sum(-1).clip(max=7); new = np.bincount(8 * who + which, minlength=8 * len(at)); at = (2 * at[:, None] + child).reshape(-1, 3)[new > 0]; count = new[new > 0]
    at = np.repeat(at, count, 0).astype(np.float32); return ((at + r.random(at.shape)) / 2 ** levels)[None].astype(np.float32)


def scene_of(z, n=SPLATS, seed=0):
    """The splats, standing on z, as they come from the network."""
    x = places(z, n // 32, seed=seed); return dict(zip(("place", "size", "turn", "colour", "solid"), Net("looks_8")(x=x, z=z)))


def multiply(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0); bw, bx, by, bz = np.moveaxis(b, -1, 0); return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def turned(s, cam):
    """The scene with y up and its front to +z, and the camera of the photo. As Splat.build()."""
    d = cam[:3] / np.linalg.norm(cam[:3]); x, y, up = map(float, d); near = max(float(cam[3]), .02); r = math.hypot(x, y) or 1e-6; x, y = x / r, y / r; M = np.array([[-y, x, 0], [0, 0, 1], [x, y, 0]], np.float32); a = math.atan2(y, x); q = lambda w, axis: np.array([math.cos(w / 2), *(math.sin(w / 2) * k for k in axis)], np.float32); turn = multiply(q(-math.pi / 2, (1, 0, 0)), q(-math.pi / 2 - a, (0, 0, 1)))
    return dict(s, place=s["place"] @ M.T, turn=multiply(np.broadcast_to(turn, s["turn"].shape), s["turn"]).astype(np.float32)), dict(pitch=math.degrees(math.asin(max(-1, min(1, up)))), far=1 / near, half=float(cam[4]) * near / 2)      # further than 50 away only makes the numbers inexact
