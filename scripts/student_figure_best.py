"""Turn a 奶蛙 picture into a 3D figure with real sides and a real back: the slow way of student_figure.py, for the best quality. These are the networks of splat.py in 8 bits, with most of their words, on a plain processor without PyTorch.

usage: student_figure.py --best PICTURE_OR_FOLDER OUT [--seed 0] [--as-it-is] [--ply]

You get the same as without --best: OUT/name.splat for a website, and a page OUT/index.html that shows the figures.
It needs ten files in model/student/best (1.5 GB) and about 1.9 GB of memory. When they are missing it says how to get them.

It takes long: 5 to 12 minutes for a picture on four normal processor cores, about 42 minutes on two slow ones. So let it run in the background. After every step it says how long it still needs, and keeps what it has in OUT/name.unfinished.npz. You can stop it with Ctrl+C: the same command goes on after the last finished step, and does not make finished figures again. After a stop the sides and the back can come out a little different than without one. These files go away when everything is done.

--seed      another number invents other sides and another back: try 1, 2 or 3 when a side came out wrong
--as-it-is  never add a lower body
--ply       also save OUT/name.ply, for SuperSplat, Blender and other 3D programs
"""
import argparse, hashlib, math, os, sys, time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import student_core
import student_figure as R
import student_figure_best_nets as nets
from student_figure_best_fit import Fit
from student_figure_best_nets import Net

PLAN = "c1 c.96 c.9 c.8 q.6 q.35"      # letter and time (1: noise, 0: done). c: careful, and also asked what it would make without a picture. q: with the quick layers
GUIDE, QUICK, WORDS, SIDE = 3., 4., 6144, 768      # the network knows 8192 words and a picture of 1024 pixels: fewer of both save half of the time
COST = dict(c=1.8, q=1.2)              # how long the steps take, against the last look at the network


def steps(plan): p = [(w[0], float(w[1:])) for w in plan.split()]; return [(k, a, b) for (k, a), (_, b) in zip(p, p[1:] + [("", 0.)])]


def noise(seed):
    """The random beginning. For the first seeds the numbers of PyTorch lie in a file, so that figures can be compared with those of splat.py."""
    f = nets.FILES / f"noise_{seed}.npz"
    if f.exists():
        with np.load(f) as d: return d["z"][:, :WORDS], d["c"]
    r = np.random.default_rng(seed); return r.standard_normal((1, WORDS, 16)).astype(np.float32), r.standard_normal((1, 1, 5)).astype(np.float32)


class Whole:
    """One figure. kept: a file that lets it go on after a stop."""
    def __init__(self, square, mask, seed=0, kept=None, say=print, plan=PLAN):
        self.square, self.mask, self.seed, self.kept, self.say, self.steps, self.d = np.asarray(square), np.asarray(mask), seed, kept, say, steps(plan), {}; self.key = hashlib.sha1(self.square.tobytes() + self.mask.tobytes() + repr((48, self.steps, seed, WORDS, SIDE)).encode()).hexdigest()
        if kept and kept.exists():
            try:
                with np.load(kept) as f: self.d = {k: f[k] for k in f.files} if str(f["key"]) == self.key else {}
            except Exception: self.d = {}      # a broken file: from the beginning

    def keep(self):
        if not self.kept: return
        part = self.kept.with_suffix(".part.npz")
        try: np.savez(part, **self.d); os.replace(part, self.kept)      # a stop in the middle of writing leaves the older file whole
        except OSError as e: part.unlink(missing_ok=True); raise SystemExit(f"{self.kept} cannot be written: {e.strerror or e}")

    @property
    def ready(self): return "ready" in self.d       # its files were written before the stop
    def finish(self): self.d = dict({k: self.d[k] for k in ("key", "done", "z", "cam")}, ready=True); self.keep()

    def left(self, i, each, after=200):
        """How long it still takes after step i, from how long one look at the network took."""
        s = each * sum(COST[k] for k, *_ in self.steps[i:]) + after * min(1, each / 190); return f"{s / 60:.0f} minutes" if s > 90 else f"{s:.0f} s"

    def seen(self):
        """What the picture says to each of the two networks. All of that is worked out once."""
        x = nets.brighter(*(cv2.resize(v, (SIDE, SIDE), interpolation=cv2.INTER_AREA) for v in (self.square, self.mask))); how = Net(f"vae_8_{SIDE}", True)(x=x)[0]; what = Net(f"dino_48_{SIDE}")(x=x)[0]
        see = Net("see_8"); look = lambda much, a, b: see(what=a, how=b, much=np.float32([much]))[0]
        return dict(careful=look(0, what, how), quick=look(QUICK, what, how), none=look(0, 0 * what[:, :1], 0 * how[:, :1]))      # without a picture all its words are equal: one of them says the same

    def words(self):
        """What the network makes of the picture: WORDS words that describe the object, and the camera."""
        t = time.time(); d = self.d
        if d: self.say("goes on after " + (f"step {int(d['done'])} of {len(self.steps)}" if d["done"] else "the look at the picture"))
        else: d = self.d = dict(self.seen(), key=self.key, done=0); d["z"], d["cam"] = noise(self.seed); self.keep(); self.say(f"it has seen the picture ({time.time() - t:.0f} s)")
        places = (SIDE // 16) ** 2; log = np.zeros((1, places + 5, 1), np.float32); log[:, 5:] = math.log(4096 / places); alone = np.full((1, 1, 1), math.log(4101), np.float32); empty = np.zeros((48, 0, 16, 64), np.float16); net, last, old = Net("step_8") if int(d["done"]) < len(self.steps) else None, "", None      # the network knows 4096 places: when there are fewer, each counts for more
        for i, (how, a, b) in enumerate(self.steps):
            if i < int(d["done"]): continue
            t = time.time(); kind = "quick" if how == "q" else "careful"
            if kind != last: old, last = None, kind
            ask = lambda picture, log, old, want: net(want, z=d["z"], cam=d["cam"], t=np.float32([a]), picture=picture, log=log, old=old, much=np.float32([QUICK * (how == "q")])); new = old is None
            if new: *v, old = ask(d[kind], log, empty, None)
            else: v = ask(d[kind][:, :0], log, old, ["dz", "dcam"])      # what the picture's words said in the step before still holds
            one = (time.time() - t) * (.78 if new else 1)      # with the picture it takes longer
            if how == "c": u = ask(d["none"], alone, empty, ["dz", "dcam"]); v = [p + GUIDE * (p - q) for p, q in zip(v, u)]
            d["z"], d["cam"] = d["z"] - (a - b) * v[0], d["cam"] - (a - b) * v[1]; d["done"] = i + 1; self.keep(); self.say(f"step {i + 1} of {len(self.steps)} ({time.time() - t:.0f} s), about {self.left(i + 1, one)} more")
        return d["z"], d["cam"][0, 0]

    def scene(self):
        z, cam = self.words(); t = time.time(); s, cam = nets.turned(nets.scene_of(z), cam); self.say(f"it has the splats ({time.time() - t:.0f} s)"); t = time.time(); s = Fit(s, cam, self.square / 255., self.mask / 255.).all().s; self.say(f"it fits the photo ({time.time() - t:.0f} s)"); return s


class CutOut(R.Figure):
    """student_figure.py only up to the cut-out: it gives square, mask, cut and remark, and its own network is not asked."""
    def __init__(self): self.model = "figure"
    def make(self, *_, **__): pass


def main():
    if sys.platform == "darwin" and "MallocLargeCache" not in os.environ and hasattr(sys, "orig_argv"): os.execve(sys.executable, [sys.executable, *sys.orig_argv[1:]], {**os.environ, "MallocLargeCache": "0"})      # a Mac keeps the memory of large arrays after their use: 3.5 GB instead of half of that
    p = argparse.ArgumentParser(prog="student_figure.py --best", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("input", type=Path); p.add_argument("out", type=Path); p.add_argument("--seed", type=int, default=0); p.add_argument("--as-it-is", action="store_true"); p.add_argument("--ply", action="store_true"); a = p.parse_args()
    if a.seed < 0: p.error("--seed is a number from 0 on")
    if not a.input.exists(): raise SystemExit(f"{a.input} does not exist")
    files = student_core.pictures(a.input)
    if not files: raise SystemExit(f"No pictures in {a.input}")
    nets.check(); R.open_folder(a.out, 70 if a.ply else 60); items, done, stems = [], [], [x.stem.lower() for x in files]
    try:
        for x in files:
            t = time.time(); name = x.stem if stems.count(x.stem.lower()) == 1 else f"{x.stem}_{x.suffix[1:]}"; c = CutOut(); splat, ply = (a.out / (name + k) for k in (".splat", ".ply"))      # a.jpg and a.png stay apart
            try: c(x, whole=not a.as_it_is)
            except (ValueError, OSError, Image.DecompressionBombError) as e: print(f"{x.name}: skipped, {e}", flush=True); continue
            student_core.let_go()      # the networks that cut it out
            w = Whole(c.square, c.mask, a.seed, a.out / f"{name}.unfinished.npz", lambda text: print(f"{x.name}: {text}", flush=True)); note = f". Note: {c.remark}" if c.remark else ""
            if w.ready and splat.exists() and (ply.exists() or not a.ply): print(f"{x.name} -> {splat} was finished before the stop{note}", flush=True)
            else: s = w.scene(); b = R.to_splat(s); splat.write_bytes(b); a.ply and ply.write_bytes(R.to_ply(s)); w.finish(); print(f"{x.name} -> {splat} ({len(b) // 32:,} splats, {len(b) / 1e6:.1f} MB, {(time.time() - t) / 60:.1f} minutes){note}", flush=True)
            items.append((name, R.small(c.cut))); done.append(w.kept); R.pages(items, a.out)      # after every figure: nobody has to wait for the last one
    except KeyboardInterrupt: raise SystemExit("\nStopped. The same command goes on after the last finished step.")
    finally:
        if items: print(f"Open {a.out / 'index.html'} to see {'it' if len(items) == 1 else 'them'}")
    for f in done: f.unlink(missing_ok=True)
    if not items: raise SystemExit("Nothing was made")


if __name__ == "__main__": main()
