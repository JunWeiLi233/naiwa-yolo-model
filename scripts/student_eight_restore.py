"""The last step of the restore student, after train_student_restore.py: both enlargers calculate in 8 bits (see student_eight.py). The remover of watermarks stays in 32 bits: in 8 it lost .2 dB.

usage (only the processor is used, and nothing else should run):
  student_eight_restore.py make [--grow GROW.pt] [--to FOLDER] [--parts grow4 grow2]     learns the ranges from training pictures and writes restore_grow4.onnx and restore_grow2.onnx, about 3 minutes.
                                                                                         The installed ones were made with --grow runs/student/restore/grow_second.pt
  student_eight_restore.py judge PART --old FOLDER --new FOLDER [--most N]               compares two folders on val pictures. PART: lessons, enlarge or whole
FOLDER: runs/student/light/restore/onnx, or restore/onnx in the folder NAIWA_LIGHT. A step that was stopped is started again.

The biases of the enlargers are always moved so that no color shifts (settle): without it a flat picture lost .14 dB on the val lessons, with it .03. The distance to the 32-bit network does not show it.
What stays in 32 bits, and why:
  the sums of the widest level   every unit adds a little to the picture that runs through the network; rounded again after every sum, the errors add up (this alone: 1.5 dB)
  the result of "wide"           its error goes straight into the picture. It is calculated in 8 bits, only the result is not rounded
  the last layer                 a step of 1/255 of its range would show as bands in flat areas. The first one too: it takes hardly any time, and its weights are very uneven (1.4 dB)
"""
import argparse, json, os, random, resource, subprocess, sys
from pathlib import Path

os.environ["NAIWA_DEVICE"] = "cpu"; os.environ.setdefault("NAIWA_THREADS", "3")
ROOT = Path(__file__).resolve().parent.parent; HERE = Path(os.environ.get("NAIWA_LIGHT", ROOT / "runs/student/light")); sys.path.insert(0, str(ROOT / "scripts"))
import cv2
import numpy as np
import torch
from PIL import Image

import student_eight as eight
import train_student_restore as T
from student_restore_nets import Fixed, Grower

FREE = {"x": {2: "h", 3: "w"}, "y": {2: "H", 3: "W"}}
HOW = dict(ends=2, keep=["add@64", "*first*"], open=["*wide"], signed=False, settle=True)
tensor = lambda a: torch.from_numpy(np.array(a, np.float32)).permute(2, 0, 1) / 255


def weights(file, net):
    s = torch.load(file, map_location="cpu", weights_only=True); net.load_state_dict(s["ema"]); print(f"{file}: step {s['step']}", flush=True); return net.eval()


# ---------------------------------------------------------------- what the ranges are learned from: training pictures only

def grow_inputs(net, n=48, seed=1):
    """Half of them as in the training (more often where there is something to see), half from anywhere, with much flat color as whole pictures have it. For x4 and for x2."""
    P, r = T.Parts(T.LESSONS / "train"), random.Random(seed); four, two = [], []
    for _ in range(n // 2):
        x4, x2, _, _, _, at = P.item(r); x4 = x4.float() / 255; four += list(x4); i, j = at.tolist()
        with torch.no_grad(): o = net(x4[:1], 4)[0].clamp(0, 1)
        two += [o[:, i:i + 128, j:j + 128], x2.float() / 255]
    names = {k: [n for n, _ in v] for k, v in P.all.items()}
    def anywhere(name, kind, s):
        a = np.load(f"{name}_{kind}.npy", mmap_mode="r")
        if min(a.shape[:2]) < s: return None
        i, j = (r.randrange(0, v - s + 1) for v in a.shape[:2]); return tensor(a[i:i + s, j:j + s])
    while len(four) < 2 * n: v = anywhere(r.choice(names[8] + names[4]), "x", 64); four += [v] if v is not None else []
    while len(two) < 2 * n: v = anywhere(r.choice(names[2]), "x", 128) if r.random() < .5 else anywhere(r.choice(names[4]), "top", 128); two += [v] if v is not None else []
    mix = lambda v: [torch.stack(v[i::len(v) // 8]) for i in range(len(v) // 8)]; return mix(four), mix(two)


def make(a):
    if len(a.parts) > 1:        # each network in its own process: so every one stays at about 2 GB
        for p in a.parts: subprocess.run([sys.executable, __file__, "make", "--grow", a.grow, "--to", a.to, "--parts", p], check=True)
        return
    to = Path(a.to); to.mkdir(parents=True, exist_ok=True); rows = []
    net = weights(a.grow, Grower()); data = dict(zip((4, 2), grow_inputs(net)))
    for times in (4, 2):
        if f"grow{times}" in a.parts: rows.append(eight.make(Fixed(net, times), data[times], (torch.rand(1, 3, 128, 160),), to / f"restore_grow{times}.onnx", free=FREE, check=[(data[times][0][:1],)], **HOW)[1])
    log = HERE / "restore/made.json"; log.parent.mkdir(parents=True, exist_ok=True); old = json.load(open(log)) if log.exists() else {}; json.dump({**old, **{Path(r["file"]).stem: r for r in rows}}, open(log, "w"), indent=1); print(f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20} MB of memory at most")


# ---------------------------------------------------------------- old against new, on val pictures

class Pair(torch.nn.Module):
    """The two enlargers of a folder, to be called like a Grower."""
    def __init__(self, folder): super().__init__(); self.s = {k: eight.session(Path(folder) / f"restore_grow{k}.onnx", 3) for k in (4, 2)}
    def forward(self, x, times): return torch.cat([torch.from_numpy(self.s[times].run(None, {"x": v[None].numpy()})[0]) for v in x])


def lessons(a, both):
    from train_restore import Look
    look = Look(str(ROOT / "yolo11m.pt")).eval(); val = T.held(T.LESSONS, 24)
    for who, folder in both: print(f"{who}: " + T.grow_score(Pair(folder), look, val), flush=True)


def tools(both):
    """The whole program with the enlargers of each folder, and the installed remover."""
    from student_restore import Restore
    return {who: Restore(str(ROOT / "model/student/restore_erase.onnx"), *(str(Path(folder) / f"restore_{n}.onnx") for n in ("grow4", "grow2")), library=None) for who, folder in both}


def enlarge(a, both):
    """The same pictures as score_enlarge in train_student_restore.py: made four times smaller and damaged, enlarged again; dB to the original, and to the whole teacher where its answer is kept."""
    S, L = tools(both), T.lists(); kept = T.HERE / "score" / "val"
    for title, spoil in (("shrunk and saved", T.damage_light), ("the same, stronger", T.damage), ("enlarged and saved twice before", T.damage_again)):
        r = random.Random(3); rows = []
        for i, f in enumerate(L["sharp"]["val"][:a.most]):
            im = T.load(f); k = min(1, 960 / max(im.size)); w, h = (int(v * k) // 4 * 4 for v in im.size); im = im.resize((w, h), Image.LANCZOS); low = np.float32(spoil(r, np.asarray(im, np.float32), (w // 4, h // 4))) / 255; true = np.asarray(im, np.float32) / 255
            full = kept / f"{title.replace(' ', '_').replace(',', '')}_{i:03d}.png"; goal = np.float32(Image.open(full)) / 255 if full.exists() else None; y = [v.grow(low, h, w) for v in S.values()]
            rows.append([T.db(v, true) for v in y] + [T.db(v, goal) if goal is not None else np.nan for v in y] + [T.db(*y)])
        m = np.nanmean(np.array(rows), 0); print(f"{title}, {len(rows)} pictures: to the original old {m[0]:.3f} new {m[1]:.3f} dB | to the whole teacher old {m[2]:.3f} new {m[3]:.3f} dB | new to old {m[4]:.1f} dB", flush=True)


def whole(a, both):
    """Small val pictures through the whole of student_restore.py to 2048 pixels. Sheets with parts at full size: old, new, and the difference 16 times as strong.
    From top to bottom: where the difference is largest, the greenest place (mostly the eyes), the darkest one and the flattest bright one."""
    S, L = tools(both), T.lists(); to = HERE / "restore"; to.mkdir(parents=True, exist_ok=True); sharp = set(L["sharp"]["val"]); fs = [f for f in L["erase"]["val"] if f not in sharp and 150 <= max(Image.open(f).size) <= 1200]; random.Random(4).shuffle(fs); P = 480
    for n, f in enumerate(fs[:min(a.most, 8)]):
        y = [np.asarray(v(f, text=False).convert("RGB")) for v in S.values()]; g = y[0].astype(np.float32); d = y[1].astype(np.float32) - g; h, w = d.shape[:2]; print(f"{Path(f).name}: {w} x {h}, new to old {T.db(y[0] / 255., y[1] / 255.):.1f} dB, mean shift r g b {np.round(d.mean((0, 1)), 2).tolist()}, largest difference {np.abs(d).max():.0f}, more than 4 of 255: {(np.abs(d).max(2) > 4).mean():.3%}", flush=True)
        b = lambda v: cv2.blur(v, (P, P))[P // 2:h - P // 2 or None, P // 2:w - P // 2 or None]; v = g.mean(2); local = cv2.blur(np.abs(cv2.Laplacian(v, cv2.CV_32F)), (9, 9)); at = []
        for m in (cv2.blur(np.abs(cv2.blur(d, (9, 9))).max(2), (65, 65)), np.clip(g[..., 1] - np.maximum(g[..., 0], g[..., 2]), 0, 60), 255 - v - 4 * local, v - 8 * local):
            q = b(m); i, j = np.unravel_index(q.argmax(), q.shape); at.append((i, j))
        rows = [np.concatenate([y[0][i:i + P, j:j + P], y[1][i:i + P, j:j + P], np.uint8(np.clip(128 + 16 * d[i:i + P, j:j + P], 0, 255))], 1) for i, j in at]; Image.fromarray(np.concatenate(rows)).save(to / f"whole_{n}_{Path(f).stem}.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); do = p.add_subparsers(dest="do", required=True)
    m = do.add_parser("make"); m.add_argument("--grow", default=str(T.HERE / "grow.pt")); m.add_argument("--to", default=str(HERE / "restore" / "onnx")); m.add_argument("--parts", nargs="+", default=["grow4", "grow2"], choices=["grow4", "grow2"])
    m = do.add_parser("judge"); m.add_argument("part", choices=["lessons", "enlarge", "whole"]); m.add_argument("--old", default=str(T.HERE / "onnx")); m.add_argument("--new", default=str(HERE / "restore" / "onnx")); m.add_argument("--most", type=int, default=9999)
    a = p.parse_args(); torch.set_num_threads(3)
    with torch.no_grad(): make(a) if a.do == "make" else {"lessons": lessons, "enlarge": enlarge, "whole": whole}[a.part](a, (("old", a.old), ("new", a.new)))
