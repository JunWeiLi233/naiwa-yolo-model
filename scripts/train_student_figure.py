"""Train the small version of the 3D model: one photo of 奶蛙 -> a figure from all sides, in one step. The teacher is splat.py.

usage, in this order (every step can be stopped and started again, it goes on where it was):
  train_student_figure.py pick                      which training pictures the teacher should turn into figures. Makes sheets to look at
  train_student_figure.py borrow                    copies the finished figures of pictures that nobody learns from: they are the test
  train_student_figure.py teach [--hours 5] [--minutes 30]     the teacher makes the figures to learn from. First takes a private copy of its scripts
  train_student_figure.py more [--figures 108] [--minutes 30]  the teacher makes figures of more pictures: those in more/list.json, cut out and looked at before, the most useful first
  train_student_figure.py train --half [--hours 1] [--minutes 26]     trains the network on both
  train_student_figure.py export                    writes model/student/figure.onnx
  train_student_figure.py score OUT [--split val]   teacher and student side by side. The student's figures are those of --quick: they show what the network draws, as in training. With --normal as visitors get them, with the sides of student_figure_sides.py
  train_student_figure.py speed [--quick]           seconds and memory of the finished program on two slow cores. Empties its folder `speed` first
  train_student_figure.py status                    what is there already
  train_student_figure.py all [--figures 108] [--hours 1] [--minutes 26]     more, train, export and score with one command. With these numbers it made the installed file, once pick, borrow and teach were done

--minutes N: stops after N minutes and ends with code 75 when there is more to do. The same command goes on. When all is done it ends with 0.
The figures of `teach`, the photos and the lists are in runs/student/figure (or NAIWA_FIGURE), those of `more` in runs/student/figure2/more (or NAIWA_FIGURE_MORE), the network in runs/student/figure2/full (or NAIWA_FIGURE2). NAIWA_STUDENT: another folder for the finished file.
Never used for training: the split "test", the pictures that the 3D guide was tested on (their names are kept in blind.txt), pictures that are nearly the same as these (near_copies.json, drop.json, COPIES and LEAKS below), and figures that went wrong (BROKEN, broken.txt).
"""
import argparse, base64, copy, hashlib, inspect, io, json, math, os, random, re, shutil, subprocess, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1"); os.environ.setdefault("YOLO_OFFLINE", "1")
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
import student_figure_extras as extras, student_figure_nets as nets

ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "dataset_v15"; at = lambda name, folder: Path(os.environ.get(name, ROOT / folder)).resolve()
HERE, EXTRA, NEW = at("NAIWA_FIGURE", "runs/student/figure"), at("NAIWA_FIGURE_MORE", "runs/student/figure2/more"), at("NAIWA_FIGURE2", "runs/student/figure2/full"); MODEL = at("NAIWA_STUDENT", "model/student") / "figure.onnx"
MASKS, FIGURES, TEST, PRIVATE, PICK = HERE / "masks", HERE / "figures", HERE / "test", HERE / "teacher", HERE / "pick.json"; SECOND, LIST = EXTRA / "figures", EXTRA / "list.json"; LOG = NEW / "train.log"
SCRIPTS = ("splat.py", "splat_view.js", "splat_view.html", "subject_mask.swift")     # and what splat.py imports
GOOD, MORE = .93, 75      # how much of the photo's outline a figure has to cover; what a step ends with when there is more to do


def write(f, x):
    """Never leaves half a file behind."""
    f = Path(f); f.parent.mkdir(parents=True, exist_ok=True); t = f.with_name(f.name + ".part"); t.write_text(json.dumps(x, ensure_ascii=False, indent=1)); t.replace(f)


def private():
    """The teacher's scripts may change, so they are copied once, with their sums. The copy looks like the project: scripts, model, runs."""
    to = PRIVATE / "scripts"; sums = PRIVATE / "sums.json"
    if not sums.exists():
        shutil.rmtree(to, ignore_errors=True); to.mkdir(parents=True); todo, seen = list(SCRIPTS), {}
        while todo:
            n = todo.pop(); f = ROOT / "scripts" / n
            if n in seen or not f.exists(): continue
            b = f.read_bytes(); (to / n).write_bytes(b); seen[n] = hashlib.sha256(b).hexdigest()
            if n.endswith(".py"): compile(b, n, "exec"); todo += [m + ".py" for m in re.findall(r"^\s*(?:from|import)\s+(\w+)", b.decode(), re.M)]
        (PRIVATE / "runs" / "transform").mkdir(parents=True, exist_ok=True); (PRIVATE / "model").exists() or (PRIVATE / "model").symlink_to(ROOT / "model"); write(sums, dict(taken=time.strftime("%Y-%m-%d %H:%M"), files=seen)); print(f"copied {len(seen)} scripts of the teacher to {to}", flush=True)
    return to


# ---------------------------------------------------------------- which pictures

def boxes_of(f):
    """奶蛙's boxes in a labelled picture: the largest, and others that are nearly as large, as one box."""
    t = np.array([[float(v) for v in l.split()[1:5]] for l in (DATA / "labels" / f.parent.name / (f.stem + ".txt")).read_text().splitlines() if l.strip()]); size = (t[:, 2] * t[:, 3]) ** .5; t = t[size > .6 * size.max()]; return len(t), [float(v) for v in (*(t[:, :2] - t[:, 2:] / 2).min(0).clip(0, 1), *(t[:, :2] + t[:, 2:] / 2).max(0).clip(0, 1))]


def forbidden(note=False):
    """Pictures that only the score may use, and everything in their groups. The lists of the other 3D work are copied, so that they cannot shrink later (note)."""
    meta = json.loads((DATA / "meta.json").read_text()); known = {Path(n).stem for n in meta}; mine = HERE / "blind.txt"; R = ROOT / "runs" / "splat"; blind = set(mine.read_text().split()) if mine.exists() else set()
    if (R / "blind.txt").exists(): blind |= set((R / "blind.txt").read_text().split())
    blind |= {f.stem for g in ("*_in", "*/*_in", "show*", "*/show*") for d in R.glob(g) if d.is_dir() for f in d.iterdir()} & known; new = "\n".join(sorted(blind)) + "\n"
    if note and (not mine.exists() or mine.read_text() != new): mine.parent.mkdir(parents=True, exist_ok=True); mine.write_text(new)
    return meta, blind, {v["group"] for n, v in meta.items() if v["split"] == "test" or Path(n).stem in blind}


COPIES = """aag_0047 aag_0187 aag_0188 aag_0237 aag_0238 bqb_0055 bqb_0935 bqb_1150 bqb_1153 george_0225 local_0016 local_0017 local_0057 mine_0066 mine_0376 mine_0894 mine_2883 mine_3026 nw_0147 wc_0214 wc_0215 wc_0217 wc_0219 whx_0050
whxnl_0071 whxnl_0228 whxnl_0231 whxnl_0232 whxnl_0245 whxnl_0247 whxnl_0248""".split()      # found by eye, copied from train_student_look.py


def copies():
    """Training pictures that show the same as a val or test picture, although they are in other groups."""
    near = {Path(n).stem for n in json.loads((ROOT / "runs/student/detect/near_copies.json").read_text())} | set(COPIES) | set(LEAKS); more = EXTRA / "drop.json"
    if not more.exists() and any(SECOND.glob("*.npz")): raise SystemExit(f"{more} is missing: it says which figures of `more` are too like a val or test picture")
    return near | (set(json.loads(more.read_text())) if more.exists() else set())


LEAKS = """nw_0146 aag_0192 aag_0258 hw_0235 hw_0264 aag_0076 aag_0155 aag_0271 aag_0273 aag_0316 akiha_0013 hw_0290 local_0122 nw_0161 wc_0209 whx_0046 whx_0063 zy_0104""".split()      # too like a hidden picture. Two searches that did not know of each other found the clear ones (corners, DINOv2; hidden pictures only compared by numbers).


BROKEN = "aag_0444 akiha_0077 george_0105 local_0129 nw_0023 akiha_0097".split()      # the teacher failed here, seen by eye: torn or dissolving figures, a chair that is only a lump, a white shirt that is yellow behind


def skipped(): f = HERE / "skip.txt"; return {w for l in f.read_text().splitlines() for w in l.split("#")[0].split()} if f.exists() else set()


def pick(a):
    """Good ones show the whole 奶蛙, large, with a clean cut-out. pick.json: name -> file, part, and what was measured. Names in skip.txt (seen by eye: drawings, bad cut-outs) are left out by `teach`."""
    meta, blind, bad = forbidden(note=True); tool = HERE / "subject_mask"; MASKS.mkdir(parents=True, exist_ok=True)
    if not tool.exists(): subprocess.run(["swiftc", "-O", str(ROOT / "scripts" / "subject_mask.swift"), "-o", str(tool)], check=True)
    rows = {}
    for n, v in sorted(meta.items()):
        if v["kind"] not in ("naiwa", "naiwa_round", "naiwa_girl") or v["group"] in bad: continue
        f = next((DATA / "images" / v["split"]).glob(Path(n).stem + ".*")); w, h = Image.open(f).size; many, box = boxes_of(f)
        if min(w, h) >= 300: rows[f.stem] = dict(file=str(f.relative_to(ROOT)), split=v["split"], group=v["group"], kind=v["kind"], many=many, box=box, size=[w, h])
    todo = [(r, MASKS / (n + ".png")) for n, r in rows.items() if not (MASKS / (n + ".png")).exists()]; print(f"{len(rows)} pictures, {len(todo)} to cut out", flush=True)
    for i in range(0, len(todo), 50):
        subprocess.run([str(tool)], input="".join(f"{ROOT / r['file']}\t{m}\t" + ",".join(f"{v:.4f}" for v in r["box"]) + "\n" for r, m in todo[i:i + 50]), text=True, capture_output=True, check=True); print(min(i + 50, len(todo)), flush=True)
    good = {}
    for n, r in rows.items():
        m = cv2.imread(str(MASKS / (n + ".png")), 0) if (MASKS / (n + ".png")).exists() else None
        if m is None or (m > 127).sum() < 500: continue
        k = m > 127; ys, xs = np.where(k); H, W = k.shape; sides = np.ptp(xs) + np.ptp(ys); r["cut"] = round(float(sum(e.sum() for e in (k[1], k[-2], k[:, 1], k[:, -2])) / (2 * sides)), 3); r["large"] = int(max(np.ptp(xs) * r["size"][0] / W, np.ptp(ys) * r["size"][1] / H)); r["soft"] = round(float(((m > 25) & (m < 230)).sum() / (m > 127).sum()), 3); r["parts"] = int((cv2.connectedComponentsWithStats(k.astype(np.uint8))[2][1:, 4] > .02 * k.sum()).sum())
        if r["cut"] <= a.cut and r["large"] >= 300 and r["parts"] <= r["many"]: good[n] = r
    r = random.Random(3); order = sorted(good, key=lambda n: (good[n]["split"] != "train", good[n]["cut"] > .06, r.random())); groups = {}; out = {}
    for n in order: groups[good[n]["group"]] = groups.get(good[n]["group"], 0) + 1; good[n]["again"] = groups[good[n]["group"]] - 1; out[n] = good[n]
    out = dict(sorted(out.items(), key=lambda p: (p[1]["split"] != "train", p[1]["again"] > 0, p[1]["cut"] > .06))); write(PICK, out); print({s: sum(r["split"] == s for r in out.values()) for s in ("train", "val")}, flush=True); names = list(out); q = 150; (HERE / "sheets").mkdir(exist_ok=True); skip = skipped()
    for k in range(0, len(names), 80):
        page = Image.new("RGB", (q * 10, (q + 14) * 8), "white"); d = ImageDraw.Draw(page)
        for i, n in enumerate(names[k:k + 80]):
            im = ImageOps.exif_transpose(Image.open(ROOT / out[n]["file"])).convert("RGB"); m = Image.open(MASKS / (n + ".png")).convert("L").resize(im.size); b = Image.new("RGB", im.size, (255, 0, 255)); b.paste(im, mask=m); x, y = i % 10 * q, i // 10 * (q + 14); page.paste(ImageOps.pad(b.crop(m.point(lambda v: 255 * (v > 60)).getbbox()), (q, q), color=(255, 0, 255)), (x, y)); d.text((x + 2, y + q), n, fill="red" if n in skip else "black")
        page.save(HERE / "sheets" / f"{k // 80}.jpg", quality=88)


# ---------------------------------------------------------------- the teacher's figures

def device(): return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() and not os.environ.get("NAIWA_CPU") else "cpu"


def say(*t, log=None):
    t = " ".join(str(v) for v in t); print(t, flush=True)
    with open(log or LOG, "a") as f: f.write(f"{time.strftime('%d %H:%M:%S')} {t}\n")


def lens_of(view, zoom, x, y, scene):
    """How a photo sees the figure: view (world to camera), zoom and middle x, y in halves of the square; and unit: half the square at the middle of the figure."""
    p = scene["place"][scene["solid"] > .3].float().cpu(); p = p[torch.randperm(len(p), generator=torch.Generator().manual_seed(0))[:20000]]; lo, hi = (torch.quantile(p, v, dim=0) for v in (.005, .995)); c = (lo + hi) / 2; view = view.float().cpu(); return dict(view=view, zoom=float(zoom), ox=float(x), oy=float(y), unit=-float((view[:3, :3] @ c + view[:3, 3])[2]) / float(zoom), middle=c, half=(hi - lo) / 2)


def aim(figure, photo, mask, lens, steps=120, size=192):
    """The camera of the photo, found by drawing the figure (when the teacher's own is missing or does not fit). photo (H, H, 3), mask (H, H): 0 to 1"""
    dev = mask.device; small = lambda v: F.interpolate(v[None], (size, size), mode="area")[0]; t, m = small(photo.permute(2, 0, 1)).permute(1, 2, 0), small(mask[None])[0]; par = torch.zeros(7, device=dev, requires_grad=True); o = torch.optim.Adam([par], .01); best, top = None, 9e9; base = lens["view"].to(dev)
    def seen(p):
        a, b, c = p[:3]; one, no = torch.ones_like(a), torch.zeros_like(a); m3 = lambda *v: torch.stack(v).view(3, 3); R = m3(c.cos(), -c.sin(), no, c.sin(), c.cos(), no, no, no, one) @ m3(one, no, no, no, b.cos(), -b.sin(), no, b.sin(), b.cos()) @ base[:3, :3] @ m3(a.cos(), no, -a.sin(), no, one, no, a.sin(), no, a.cos()); k = p[6].exp(); return torch.cat([torch.cat([R, (base[:3, 3] * torch.stack([one, one, k]))[:, None]], 1), base[3:]]), lens["zoom"] * (p[3] + p[6]).exp(), lens["ox"] + p[4], lens["oy"] + p[5]
    for i in range(steps):
        now = seen(par); r = nets.draw([(figure, *now)], size)[0]; loss = 4 * ((1 - r[..., 4] - m) ** 2).mean() + (r[..., :3] - t).abs().mean() + .01 * (par ** 2).sum()
        if loss.item() < top: top = loss.item(); best = [v.detach().cpu() for v in now]
        o.zero_grad(); loss.backward(); o.step(); o.param_groups[0]["lr"] = .01 * (1 - i / steps) + 1e-4
    return best


def overlap(a, b): return float(torch.minimum(a, b).sum() / torch.maximum(a, b).sum().clamp(min=1))


def keep(f, scene, square, mask, more):
    """One figure as a small file: 20 bytes for each splat, the camera and the photo."""
    s = {k: v.detach().float().cpu() for k, v in scene.items()}; k = s["solid"] > .02; s = {n: v[k] for n, v in s.items()}; lo, hi = s["place"].amin(0), s["place"].amax(0); t = F.normalize(s["turn"], dim=-1); png = lambda im: np.frombuffer(cv2.imencode(".png", cv2.resize(np.asarray(im)[..., ::-1] if np.asarray(im).ndim == 3 else np.asarray(im), (512, 512), interpolation=cv2.INTER_AREA))[1], np.uint8)
    d = dict(place=((s["place"] - lo) / (hi - lo) * 65535).round().numpy().astype(np.uint16), box=torch.stack([lo, hi]).numpy(), size=s["size"].numpy().astype(np.float16), turn=(t * 127).round().numpy().astype(np.int8), colour=(s["colour"].clamp(0, 1) * 255).round().numpy().astype(np.uint8), solid=(s["solid"].clamp(0, 1) * 255).round().numpy().astype(np.uint8), square=png(square), mask=png(mask), **{k: np.asarray(v) for k, v in more.items()})
    f.parent.mkdir(parents=True, exist_ok=True); t = f.with_suffix(".part"); np.savez(open(t, "wb"), **d); t.replace(f)


def load(f, dev="cpu"):
    """The parts of a kept figure as small tensors, its camera and photo."""
    d = np.load(f); lens = dict(view=torch.from_numpy(d["view"]).float(), **{k: float(d[k]) for k in ("zoom", "ox", "oy", "unit")}, middle=torch.from_numpy(d["middle"]).float(), half=torch.from_numpy(d["half"]).float()); pic = lambda k: cv2.imdecode(d[k], cv2.IMREAD_UNCHANGED); small = {k: torch.from_numpy(d[k].astype(np.int32) if k == "place" else d[k]).to(dev) for k in ("size", "turn", "colour", "solid")}
    small["place"] = torch.from_numpy(d["place"].astype(np.int32) - 32768).to(torch.int16).to(dev); small["box"] = torch.from_numpy(d["box"]).float().to(dev); return dict(name=Path(f).stem, small=small, lens=lens, square=pic("square")[..., ::-1].copy(), mask=pic("mask"), fits=float(d["fits"]), seconds=float(d["seconds"]), loose=torch.from_numpy(d["loose"] > 0) if "loose" in d.files else None)


def unpack(small):
    """For nets.draw."""
    lo, hi = small["box"]; return nets.teacher_figure(dict(place=(small["place"].float() + 32768) / 65535 * (hi - lo) + lo, size=small["size"].float(), turn=small["turn"].float(), colour=small["colour"].float() / 255, solid=small["solid"].float() / 255), small["size"].device)


def numbers(lens): return {k: v.numpy() if torch.is_tensor(v) else np.asarray(v) for k, v in lens.items()}


class Clock:
    """How long a step has worked: in this run, and in all runs together (kept in a file, so that --hours counts them all)."""
    def __init__(self, file, hours, minutes): self.file, self.hours, self.minutes, self.t = file, hours, minutes, time.time(); self.before = json.loads(file.read_text())["seconds"] if file.exists() else 0.
    def spent(self): return self.before + time.time() - self.t
    def save(self): write(self.file, dict(seconds=round(self.spent())))
    def over(self, more=0.): return self.spent() + more > self.hours * 3600
    def pause(self, more=0.): return bool(self.minutes) and time.time() - self.t + more > self.minutes * 60


def camera_of(figure, photo, mask, fit=None, log=None):
    """Through which camera the figure looks like the photo: that of the teacher's own fit, or else found by drawing. Returns how well the outlines fit, view, zoom, x, y."""
    small = F.interpolate(mask[None, None], (256, 256), mode="area")[0, 0]; best = (-1.,)
    def test(view, zoom, x, y):
        with torch.no_grad(): return overlap(1 - nets.draw([(figure, view, float(zoom), float(x), float(y))], 256)[0, ..., 4], small), view.detach().cpu(), float(zoom), float(x), float(y)
    if fit is not None:
        try: q, view, zoom = fit.lens(); best = test(view.detach(), float(zoom), float(2 * q[4]), float(2 * q[5]))
        except (AttributeError, TypeError, ValueError, IndexError) as e: say(f"  the teacher's camera has changed ({e}): looking for it", log=log)
    if best[0] < GOOD:
        for start in ([best[1:]] if best[0] > .5 else [(nets.camera(0, 5, 3.), 3. / .6, 0., 0.), (nets.camera(0, 12, 1.6), 1.6 / .6, 0., 0.)]):
            best = max(best, test(*aim(figure, photo, mask, dict(zip(("view", "zoom", "ox", "oy"), start)))), key=lambda b: b[0])
    return best


def faults(S, s, log):
    """What is wrong with a finished figure, as the teacher itself would judge it: an empty shell or a flat card. (It counts legs too, but takes hands and chairs for legs.)"""
    out = []; fit = getattr(s, "fit", None)
    for name, bad in (("hollow", lambda v: v > .12), ("flat", lambda v: v < .3)):
        f = getattr(S, name, None)
        if f is None or fit is None: continue
        try: v = float(f(fit))
        except Exception as e: say(f"  no judgement about {name}: {e}", log=log); continue
        if bad(v): out.append(f"{name} {v:.2f}")
    return out


def teacher(how):
    """The private copy of splat.py, checked against its sums."""
    to = private()
    for n, s in json.loads((PRIVATE / "sums.json").read_text())["files"].items():
        if hashlib.sha256((to / n).read_bytes()).hexdigest() != s: raise SystemExit(f"{to / n} is not the private copy any more")
    sys.dont_write_bytecode = True; sys.path.insert(0, str(to)); import splat as S
    assert Path(S.__file__).resolve().parent == to.resolve(), S.__file__
    takes = inspect.signature(S.Splat.__call__).parameters; gone = [k for k in (*how, "seed") if k not in takes]
    if gone: raise SystemExit(f"splat.py has no option {', '.join(gone)} any more. Without them it takes ten times as long and paints with the editor: teach() has to be changed first")
    return S


def figure_of(S, s, im, name, seeds, how, dev, log):
    """The teacher's figure of one picture. If its front fits badly or it is an empty shell, it gets one more try with the next seed. Returns the scene, how the photo sees it, how well it fits, the seed and what is still wrong."""
    t = time.time()
    for seed in seeds:
        scene = s(im, seed=seed, **how); photo, mask = (torch.from_numpy(np.array(v)).float().to(dev) / 255 for v in (s.square, s.mask)); figure = nets.teacher_figure(scene, dev); fits, view, zoom, x, y = camera_of(figure, photo, mask, getattr(s, "fit", None), log); why = ([f"the front fits badly ({fits:.3f})"] if fits < GOOD else []) + faults(S, s, log)
        if not why or time.time() - t > 420: break
        say(f"  {name}, seed {seed}: {', '.join(why)}", log=log)
    return scene, None if why else lens_of(view, zoom, x, y, scene), fits, seed, why


def teach(a):
    """One finished figure after the other. A figure whose front fits badly or that is an empty shell gets one more try with another seed."""
    dev = device(); how = dict(edit=False, **{} if a.full else dict(fast=True)); S = teacher(how)
    good = {n: r for n, r in json.loads(PICK.read_text()).items()} if PICK.exists() else {}
    if not good: raise SystemExit("Nothing is picked yet. First: train_student_figure.py pick")
    if not TEST.exists(): raise SystemExit("The test pictures are not known yet. First: train_student_figure.py borrow")
    skip = skipped(); meta, blind, bad = forbidden(note=True); log = HERE / "teach.log"; failed = HERE / "failed.json"; lost = json.loads(failed.read_text()) if failed.exists() else {}; tried = json.loads((HERE / "tried.json").read_text()) if (HERE / "tried.json").exists() else []; clock = Clock(HERE / "teach_time.json", a.hours, a.minutes); times = json.loads((HERE / "seconds.json").read_text()) if (HERE / "seconds.json").exists() else []
    good = {n: r for n, r in good.items() if n not in skip and r["group"] not in bad and n not in blind}; r = random.Random(5); mix = lambda v: r.sample(v, len(v)); one = lambda q: not q["again"]
    val = mix([n for n, q in good.items() if q["split"] == "val" and one(q) and q["cut"] <= .06]); train = [n for n, q in good.items() if q["split"] == "train"]; whole, cut = (mix([n for n in train if one(good[n]) and (good[n]["cut"] <= .06) == k]) for k in (True, False)); again = mix([n for n in train if not one(good[n])]); order = whole[:12] + val[:a.val]; whole = whole[12:] + [n for n in again if good[n]["cut"] <= .06]
    while whole or cut: order += [q.pop(0) for q in (whole, whole, whole, cut) if q]      # three that show the whole body, then one that is cut
    todo = [n for n in order if not a.only or n in a.only]; left = [n for n in todo if not (FIGURES / (n + ".npz")).exists() and n not in lost]
    say(f"{len(todo)} pictures, {len(left)} still to do, {clock.spent() / 3600:.1f} of {a.hours} hours are over", log=log); s = None; row = 0; usual = lambda: float(np.median(times[-20:])) if times else 200.
    for k, n in enumerate(left[:a.count] if a.count else left):
        if clock.over(): say("time is up", log=log); break
        if k and clock.pause(usual()): clock.save(); say(f"pause. {sum(1 for _ in FIGURES.glob('*.npz'))} figures so far", log=log); raise SystemExit(MORE)
        t = time.time()
        try:
            im = ImageOps.exif_transpose(Image.open(ROOT / good[n]["file"])); s = s or S.Splat(ROOT / "model" / "splat"); scene, lens, fits, seed, why = figure_of(S, s, im, n, (a.seed, a.seed + 1), how, dev, log)
            if why: lost[n] = ", ".join(why); write(failed, lost); say(f"{n}: left out, {lost[n]}, {time.time() - t:.0f} s", log=log); clock.save(); continue
            keep(FIGURES / (n + ".npz"), scene, s.square, s.mask, dict(numbers(lens), fits=fits, seconds=time.time() - t, full=bool(a.full), seed=seed)); times.append(round(time.time() - t)); write(HERE / "seconds.json", times); clock.save(); row = 0; say(f"{n}: fits {fits:.3f}, zoom {lens['zoom']:.1f}, {len(scene['place']):,} splats, {times[-1]} s", log=log)
        except Exception as e:      # one odd picture must not end hours of work
            row = 0 if isinstance(e, ValueError) else row + 1; say(f"{n}: failed, {type(e).__name__}: {str(e)[:150]}", log=log); torch.mps.empty_cache() if dev == "mps" else None; clock.save()
            if isinstance(e, ValueError) or n in tried and row == 1: lost[n] = f"{type(e).__name__}: {e}"[:120]; write(failed, lost)      # no subject, a flat card, or the second time that it did not work
            elif n not in tried: tried.append(n); write(HERE / "tried.json", tried)
            if row >= 4: raise SystemExit("Four failures in a row: something is wrong. See above. Start the same command again to go on")
        if dev == "mps": torch.mps.empty_cache()
    clock.save(); say(f"done: {sum(1 for _ in FIGURES.glob('*.npz'))} figures in {FIGURES}, {len(lost)} left out, {usual():.0f} s each. Next: train_student_figure.py more", log=log)


def loose(scene, cells=56, most=.04, far=.06):
    """Small pieces that hang in the air: groups of solid splats that do not touch the body (on a grid of `cells` steps over the largest side), with less than `most` of all splats, more than `far` of the largest side away. Counts only the splats that keep() keeps, in the same order."""
    from scipy.ndimage import distance_transform_edt, label
    s = scene["solid"].detach().float().cpu(); keep = s > .02; p, s = scene["place"].detach().float().cpu()[keep].numpy(), s[keep].numpy(); hard = s > .3; lo, hi = (np.quantile(p[hard], q, axis=0) for q in (.002, .998)); side = float((hi - lo).max()); step = side / cells; at = np.floor((p - (lo - 6 * step)) / step).astype(int); size = (np.ceil((hi - lo) / step).astype(int) + 12); ok = ((at >= 0) & (at < size)).all(1)
    grid = np.zeros(size, int); np.add.at(grid, tuple(at[ok & hard].T), 1); parts, n = label(grid > 0, np.ones((3, 3, 3))); mine = np.zeros(len(p), int); mine[ok] = parts[tuple(at[ok].T)]; many = np.bincount(mine[hard], minlength=n + 1); many[0] = 0; body = int(many.argmax()); away = distance_transform_edt(parts != body) * step / side; flag = np.zeros(len(p), np.uint8); rows = []
    for k in range(1, n + 1):
        if k == body or many[k] == 0 or many[k] > most * hard.sum(): continue
        d = float(away[parts == k].min()); q = p[(mine == k) & hard]
        if d > far and many[k] >= 3: flag[mine == k] = 1; rows.append([many[k] / hard.sum(), d, float(np.ptp(q, axis=0).max()) / side, *q.mean(0)])
    out = ~ok & hard      # further away than the grid
    if out.any(): flag[out] = 1; rows.append([out.sum() / hard.sum(), .1, 0., *p[out].mean(0)])
    return flag, np.float32(sorted(rows, reverse=True)).reshape(-1, 6)


def more(a):
    """Figures of the pictures in more/list.json, from top to bottom. They are cut out already (see-through around the subject) and so large that the teacher does not enlarge them again: what somebody looked at is exactly what the teacher gets.
    Beside the fields of keep() every file has: loose, for each splat 1 when it is in a small loose piece away from the body (nothing is taken out: whoever learns from it decides), and blobs, one row for each loose piece: its part of all splats, its distance from the body and its size in parts of the figure's largest side, its middle x, y, z.
    seconds.json: seconds of each figure. failed.json: what was left out and why. blobs.json: figures with loose pieces. teach_more.log: everything."""
    if not LIST.exists(): raise SystemExit(f"{LIST} is missing: rows with name, file, split and perhaps seed, the most useful first")
    read = lambda n, no: json.loads((EXTRA / n).read_text()) if (EXTRA / n).exists() else no; log = EXTRA / "teach_more.log"; rows = json.loads(LIST.read_text()); rows = rows[:a.figures] if a.figures else rows; names = [r["name"] for r in rows]
    assert len(names) == len(set(names)), "a name is in the list twice"; assert all(r["split"] == "train" for r in rows), "only the split train may teach"; there = lambda n: (SECOND / f"{n}.npz").exists(); mine = lambda r: not a.only or r["name"] in a.only
    lost, tried, times, blobs = read("failed.json", {}), read("tried.json", []), read("seconds.json", {}), read("blobs.json", {}); left = [r for r in rows if mine(r) and not there(r["name"]) and (a.again or r["name"] not in lost)]; EXTRA.mkdir(parents=True, exist_ok=True); say(f"{len(rows)} pictures in {LIST.name}, {len(left)} still to do", log=log)
    if not left: return
    begun = time.time(); dev = device(); how = dict(edit=False, fast=True); S = teacher(how); s = None; row = 0; usual = lambda: float(np.median(list(times.values())[-20:])) if times else 110.; many = lambda: sum(1 for _ in SECOND.glob("*.npz"))
    for k, r in enumerate(left[:a.count] if a.count else left):
        n = r["name"]
        if k and a.minutes and time.time() - begun + usual() > a.minutes * 60: say(f"pause. {many()} figures so far", log=log); raise SystemExit(MORE)
        t = time.time()
        try:
            im = ImageOps.exif_transpose(Image.open(ROOT / r["file"])); s = s or S.Splat(ROOT / "model" / "splat"); first = r.get("seed", a.seed); scene, lens, fits, seed, why = figure_of(S, s, im, n, (first, first + 1), how, dev, log)
            if why: lost[n] = ", ".join(why); write(EXTRA / "failed.json", lost); say(f"{n}: left out, {lost[n]}, {time.time() - t:.0f} s", log=log); continue
            flag, bad = loose(scene); keep(SECOND / (n + ".npz"), scene, s.square, s.mask, dict(numbers(lens), fits=fits, seconds=time.time() - t, full=False, seed=seed, loose=flag, blobs=bad)); times[n] = round(time.time() - t); write(EXTRA / "seconds.json", times); lost.pop(n, None); row = 0
            if len(bad): blobs[n] = [[round(float(v), 6) for v in b[:3]] for b in bad]; write(EXTRA / "blobs.json", blobs)
            say(f"{n}: fits {fits:.3f}, zoom {lens['zoom']:.1f}, {len(scene['place']):,} splats, {len(bad)} loose pieces ({100 * flag.mean():.2f} %), {times[n]} s", log=log)
        except Exception as e:      # one odd picture must not end hours of work
            row = 0 if isinstance(e, ValueError) else row + 1; say(f"{n}: failed, {type(e).__name__}: {str(e)[:150]}", log=log)
            if isinstance(e, ValueError) or n in tried and row == 1: lost[n] = f"{type(e).__name__}: {e}"[:120]; write(EXTRA / "failed.json", lost)      # a flat card, or the second time that it did not work
            elif n not in tried: tried.append(n); write(EXTRA / "tried.json", tried)
            if row >= 4: raise SystemExit("Four failures in a row: something is wrong. See above. Start the same command again to go on")
        if dev == "mps": torch.mps.empty_cache()
    again = [r["name"] for r in rows if mine(r) and not there(r["name"]) and r["name"] not in lost]
    if again and not a.count: say(f"{len(again)} did not work the first time and get one more try", log=log); raise SystemExit(MORE)
    say(f"done: {many()} figures in {SECOND}, {len(lost)} left out, {usual():.0f} s each. Next: train_student_figure.py train", log=log)


# ---------------------------------------------------------------- the teacher's figures that are the test

def from_splat(b):
    """The scene in the bytes of a .splat file, as splat.py keeps it in memory."""
    a = np.frombuffer(b, dtype=[("place", "<f4", 3), ("size", "<f4", 3), ("colour", "u1", 4), ("turn", "u1", 4)]); w, x, y, z = ((a["turn"].astype(np.float32) - 128) / 128).T; wide = 10.
    return dict(place=torch.from_numpy(a["place"] / np.float32([wide, -wide, -wide])), size=torch.from_numpy(a["size"] / wide), turn=torch.from_numpy(np.stack([x, -w, z, -y], 1).copy()), colour=torch.from_numpy(a["colour"][:, :3] / np.float32(255)), solid=torch.from_numpy(a["colour"][:, 3] / np.float32(255)))


def pages(file):
    """What a page of splat.py shows: (name, the cut-out picture, the bytes of the figure)."""
    t = Path(file).read_text(encoding="utf-8"); m = re.search(r"\[\{\"name\".*?\}\]", t)
    for i, d in enumerate(json.loads(m.group(0)) if m else []):
        b = re.search(rf'id="figure{i}">([^<]*)<', t)
        if b: yield d["name"], Image.open(io.BytesIO(base64.b64decode(d["photo"].split(",")[1]))).convert("RGBA"), base64.b64decode(b.group(1))


def borrow(a):
    """The other 3D work tested the teacher on pictures that nobody learns from, and its pages hold the cut-out picture and the finished figure. One small file for each: the test of the student."""
    import student_figure as R
    dev = device(); meta, blind, bad = forbidden(note=True); known = {Path(n).stem for n in meta}; log = HERE / "teach.log"
    for page_ in a.pages:
        for n, im, b in pages(ROOT / page_) if (ROOT / page_).exists() else ():
            if n not in known: continue
            if n not in blind: blind.add(n); (HERE / "blind.txt").write_text("\n".join(sorted(blind)) + "\n")
            if (TEST / (n + ".npz")).exists(): continue
            square, mask = R.prepare(im); scene = from_splat(b); figure = nets.teacher_figure(scene, dev); photo, m = (torch.from_numpy(np.array(v)).float().to(dev) / 255 for v in (square, mask)); fits, view, zoom, x, y = camera_of(figure, photo, m, log=log)
            if fits < .9: say(f"{n}: the figure is not of this picture ({fits:.3f})", log=log); continue
            keep(TEST / (n + ".npz"), scene, square, mask, dict(numbers(lens_of(view, zoom, x, y, scene)), fits=fits, seconds=0., full=True, seed=0)); im.save(TEST / (n + ".png")); say(f"{n}: fits {fits:.3f}, zoom {zoom:.1f}, from {page_}", log=log)
    say(f"{sum(1 for _ in TEST.glob('*.npz'))} figures for the test in {TEST}", log=log)


# ---------------------------------------------------------------- lessons: photos of the figures, and what is behind their front

def visible(f, r, dev):
    """Which splats can be seen from anywhere outside. The teacher's figures are full of others, deep inside the body: they would only confuse the hidden surfaces and cost time. Kept in a file: beside the figures, or in the network's own folder."""
    beside, cache = (d / "visible" / (Path(f).stem + ".npy") for d in (Path(f).parent, NEW)); n = len(r["small"]["solid"])
    for c in (beside, cache):
        if c.exists() and len(a := np.load(c)) == (n + 7) // 8: return torch.from_numpy(np.unpackbits(a)[:n] > 0).to(dev)
    g = unpack(r["small"]); g["colour"] = g["colour"].clone().requires_grad_(); ball = float(r["lens"]["half"].norm()); ways = [(y, p) for p in (-25, 8, 45) for y in range(0, 360, 45)] + [(0, 85), (0, -80)]
    for i in range(0, len(ways), 2): nets.draw(looks([g], [r["lens"]], [ball], [ways[i:i + 2]], 256), 256)[..., 0].sum().backward()      # the gradient of a colour is how much light comes from it
    wide = r["small"]["size"].float().sort(1).values; area = 2 * math.pi * (wide[:, 1] * wide[:, 2] * (128 / (1.03 * ball)) ** 2 + .1); k = (g["colour"].grad[:, 0] > .003 * len(ways) * area * g["solid"]).cpu().numpy()
    cache.parent.mkdir(parents=True, exist_ok=True); half = cache.with_suffix(".part"); np.save(open(half, "wb"), np.packbits(k)); half.replace(cache)
    return torch.from_numpy(k).to(dev)


class Figures:
    """All figures in the memory of the GPU, 20 bytes for each splat."""
    def __init__(self, files, dev):
        self.dev = dev; self.all = [load(f, dev) for f in files]
        for f, r in zip(files, self.all):
            keep_ = visible(f, r, dev); keep_ = keep_ if r["loose"] is None else keep_ & ~r["loose"].to(dev); r["small"] = {k: v if k == "box" else v[keep_] for k, v in r["small"].items()}; s = r["small"]; k = (s["solid"] > 76).nonzero()[:, 0]; k = k[torch.randperm(len(k), generator=torch.Generator().manual_seed(0))[:3000].to(k.device)]; lo, hi = s["box"]; r["points"] = ((s["place"][k].float() + 32768) / 65535 * (hi - lo) + lo).cpu().numpy(); pic = lambda v: cv2.resize(v, (nets.SIDE, nets.SIDE), interpolation=cv2.INTER_AREA); r["photo"], r["on"] = torch.from_numpy(pic(r["square"])).to(dev), torch.from_numpy(pic(r["mask"])).to(dev); r["size"] = float(r["lens"]["half"].max()) * 2; r["ball"] = float(r["lens"]["half"].norm()); r.pop("square"); r.pop("mask")

    def __len__(self): return len(self.all)


def framed(points, middle, size, yaw, pitch, zoom, room=1.2):
    """A new photo of a figure from another direction, in the middle of the square like prepare() puts it."""
    mid = middle.numpy().astype(float).copy(); unit = size / 2 * room
    for _ in range(5):
        view = nets.camera(yaw, pitch, zoom * unit, mid); R = view[:3, :3].numpy().astype(float); p = (points - mid) @ R.T; d = zoom * unit - p[:, 2]; x, y = zoom * p[:, 0] / d, zoom * p[:, 1] / d; x0, x1, y0, y1 = *np.quantile(x, (.002, .998)), *np.quantile(y, (.002, .998)); mid += R.T @ [(x0 + x1) / 2 * unit, (y0 + y1) / 2 * unit, 0]; unit *= max(x1 - x0, y1 - y0) / 2 * room
    return dict(view=nets.camera(yaw, pitch, zoom * unit, mid), zoom=float(zoom), ox=0., oy=0., unit=float(unit), middle=middle, ball=float(np.linalg.norm(np.ptp(points, 0)) / 2))


def mirrored(figure, lens):
    """The mirror image of a figure and of its camera."""
    m = torch.tensor([-1., 1, 1]); g = m.to(figure["place"].device); v = lens["view"].clone(); v[:3, :3] = m[:, None] * v[:3, :3] * m; v[0, 3] = -v[0, 3]; return dict(figure, place=figure["place"] * g, form=figure["form"] * g[:, None]), dict(lens, view=v, ox=-lens["ox"], middle=lens["middle"] * m)


def moved(photo, mask, lens, r):
    """A real photo, a little turned, shifted, smaller or larger, and the camera that would have seen it like that: so the same photo does not always teach the same picture. photo: (3, N, N) on black, mask: (N, N)."""
    a = math.radians(max(-20., min(20., r.gauss(0, 8)))); k = math.exp(r.uniform(-.18, .05)); dx, dy = r.uniform(-.06, .06), r.uniform(-.06, .06); c, s = math.cos(a), math.sin(a)
    grid = F.affine_grid(torch.tensor([[[c / k, s / k, -(c * dx + s * dy) / k], [-s / k, c / k, (s * dx - c * dy) / k]]], device=photo.device, dtype=torch.float32), (1, 4, *mask.shape), align_corners=False); x = F.grid_sample(torch.cat([photo, mask[None]])[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False)[0]
    turn = torch.eye(4); turn[0, 0] = turn[1, 1] = c; turn[0, 1] = s; turn[1, 0] = -s; ox, oy = lens["ox"], lens["oy"]; return x[:3], x[3], dict(lens, view=turn @ lens["view"], zoom=lens["zoom"] * k, unit=lens["unit"] / k, ox=k * (c * ox - s * oy) + dx, oy=k * (s * ox + c * oy) + dy)


def warped(figure, points, middle, size, r, much=1.):
    """A figure that nobody made: the same one, a little bent, twisted, longer or wider, with other arms. From one figure many shapes. Returns figure, points, middle and size."""
    grow = np.exp([r.gauss(0, .08 * much) for _ in range(3)]); waves = []
    for _ in range(4): w = np.array([r.gauss(0, 1) for _ in range(3)]); w *= r.uniform(2.5, 8) / np.linalg.norm(w); a = np.array([r.gauss(0, 1) for _ in range(3)]); a *= .22 * much * r.random() / np.linalg.norm(a) / np.linalg.norm(w); waves.append((w, a, r.uniform(0, 6.3)))
    W, A, P = (np.float32([v[i] for v in waves]) for i in range(3)); g = np.float32(grow); mid = middle.numpy()
    q = (points - mid) / size; new = (q * g + np.sin(q @ W.T + P) @ A) * size + mid; new = new.astype(np.float32); dev = figure["place"].device; W, A, P, g, m = (torch.from_numpy(np.float32(v)).to(dev) for v in (W, A, P, g, mid)); q = (figure["place"] - m) / size; t = q @ W.T + P
    J = torch.diag(g)[None] + torch.einsum("nk,ka,kb->nab", t.cos(), A, W); lo, hi = np.quantile(new, .002, 0), np.quantile(new, .998, 0); return dict(figure, place=(q * g + t.sin() @ A) * size + m, form=J @ figure["form"]), new, torch.from_numpy((lo + hi) / 2).float(), float((hi - lo).max())


def dye(r):
    """A random change of the colours: (3 x 3 matrix, power). Photos have every light, and clothes every colour."""
    k = np.diag(np.exp(r.uniform(-.12, .12) + np.array([r.uniform(-.1, .1) for _ in range(3)]))) * math.exp(r.uniform(-.6, .15) if r.random() < .5 else 0)
    if r.random() < .15: a = r.uniform(.3, 6); c, s = math.cos(a), math.sin(a); u = np.ones((3, 3)) / 3; w = np.array([[0, -1, 1], [1, 0, -1], [-1, 1, 0]]) / 3 ** .5; k = k @ (c * np.eye(3) + (1 - c) * u + s * w)
    return torch.tensor(k, dtype=torch.float32), math.exp(r.uniform(-.3, .3))


def dyed(c, how): k, power = how; return (c.clamp(0, 1) ** power @ k.to(c.device).T).clamp(0, 1)


@torch.no_grad()
def lessons(figs, which, r, real=.4, still=False, warp=0., extra=0.):
    """Photos and the true surfaces behind them. still: only the real photos, unchanged. warp: how many of the drawn figures are bent, extra: how many may get clothes and things (see student_figure_extras.py). Returns the network's input, the truth, the figures and their cameras."""
    dev = figs.dev; N = nets.SIDE; F_, L, photos, masks, true = [], [], [], [], []
    for i in which:
        g = figs.all[i]; f = unpack(g["small"]); points, middle, size = g["points"], g["lens"]["middle"], g["size"]; f["colour"] = f["colour"].clamp(0, 1); lens = g["lens"]; own = still or r.random() < real; how = None if still else dye(r)
        if how: f["colour"] = dyed(f["colour"], how)
        if own:
            m = g["on"].float() / 255; c = g["photo"].float() / 255 / m.clamp(min=.02)[..., None]; photos.append((dyed(c, how) if how else c.clamp(0, 1)).permute(2, 0, 1) * m); masks.append(m)
            if not still and r.random() < .8: photos[-1], masks[-1], lens = moved(photos[-1], masks[-1], lens, r)
        else:
            if r.random() < warp: f, points, middle, size = warped(f, points, middle, size, r)
            if r.random() < extra:
                def other(): h = figs.all[r.randrange(len(figs))]; return unpack(h["small"]), h["points"]
                f, points, new = extras.varied(f, points, r, other)
                if new: middle, size = extras.extent(points)
            lens = framed(points, middle, size, r.uniform(-45, 45), r.uniform(-10, 30), math.exp(r.uniform(math.log(2.8), math.log(14))), r.uniform(1.17, 1.24))
            if r.random() < .6: way = torch.tensor([r.gauss(0, 1) for _ in range(3)]); way = way / way.norm() * r.uniform(0, .25); f["colour"] = (f["colour"] * (1 + ((f["place"] - middle.to(dev)) / size * 2) @ way.to(dev)).clamp(.3, 1.6)[:, None]).clamp(0, 1)     # light from one side
            if r.random() < .15: y = f["place"][:, 1]; low = float(np.quantile(points[:, 1], r.uniform(.08, .5))); k = y > low; f = {n: v[k] for n, v in f.items()}; pts = points[points[:, 1] > low]; lens = framed(pts, torch.from_numpy((pts.min(0) + pts.max(0)) / 2).float(), float(np.ptp(pts, 0).max()), r.uniform(-45, 45), r.uniform(-5, 15), lens["zoom"])      # a photo that ends at the belly
            photos.append(None); masks.append(None)
        if not still and r.random() < .5:
            f, lens = mirrored(f, lens)
            if own: photos[-1], masks[-1] = photos[-1].flip(-1), masks[-1].flip(-1)
        F_.append(f); L.append(lens)
    jobs = [(f, l["view"], l["zoom"], l["ox"], l["oy"]) for f, l in zip(F_, L)]; near, far = nets.draw(jobs, N, both=True); hidden = []; zoom, unit, ox, oy = (torch.tensor([float(l[k]) for l in L], device=dev) for k in ("zoom", "unit", "ox", "oy")); deep = lambda v: zoom[:, None, None] - v[..., 3] / (1 - v[..., 4]).clamp(min=1e-3) / unit[:, None, None]; solid = lambda v: (1 - v[..., 4])[:, None]; sharp = lambda v, jump=.05: nets.settle(deep(v)[:, None], solid(v), jump); tf, tb = sharp(near, .2)[:, 0], sharp(far, .2)[:, 0]
    beams = []
    for b, (f, l) in enumerate(zip(F_, L)):     # what is hidden: the splats that are clearly between the front and the back
        v = l["view"].to(dev); p = f["place"] @ v[:3, :3].T + v[:3, 3]; d = -p[:, 2]; at = torch.stack([l["zoom"] * p[:, 0] / d + l["ox"], -l["zoom"] * p[:, 1] / d + l["oy"]], -1); t = l["zoom"] - d / l["unit"]; there = lambda m: F.grid_sample(m[None, None], at[None, None], mode="nearest", padding_mode="border", align_corners=False)[0, 0, 0]; k = (t < there(tf[b]) - .1) & (t > there(tb[b]) + .1); beams.append((t[f["solid"] > .3], at[f["solid"] > .3])); hidden.append(({n: q[k] for n, q in f.items()} if k.sum() > 50 else {n: q[:50] * (0 if n == "solid" else 1) for n, q in f.items()}, *jobs[b][1:]))
    one, two = nets.draw(hidden, N, both=True); paint = lambda v: (v[..., :3] / (1 - v[..., 4:]).clamp(min=1e-2)).clamp(0, 1).permute(0, 3, 1, 2); seen = solid(near); truth = dict(front=tf[:, None], back=tb[:, None], near=sharp(one), far=sharp(two), hidden=solid(one), c_front=paint(near), c_back=paint(far), c_near=paint(one), c_far=paint(two), seen=seen)
    joins = [nets.true_join({k: truth[k][b:b + 1] for k in ("front", "back", "near", "far", "hidden")}, *beams[b], (seen[b:b + 1] > .5).float(), N) for b in range(len(F_))]; truth["join"], truth["walls"] = (torch.stack(v) for v in zip(*joins))
    for b in range(len(F_)):
        if photos[b] is None: m = seen[b, 0]; m = m if r.random() < .5 else ((F.avg_pool2d(m[None, None], 3, 1, 1)[0, 0] - r.uniform(.2, .8)) * 3 + .5).clamp(0, 1); photos[b], masks[b] = truth["c_front"][b] * m, m
        if not still:
            x = photos[b]; blur = r.random() ** 2 * 1.2
            if blur > .2: k = torch.exp(-.5 * (torch.arange(-3., 4, device=dev) / blur) ** 2); k = k / k.sum(); x = F.conv2d(F.conv2d(x[:, None], k.view(1, 1, 7, 1), padding=(3, 0)), k.view(1, 1, 1, 7), padding=(0, 3))[:, 0]
            photos[b] = (x + torch.randn_like(x) * r.random() ** 2 * .03 * masks[b]).clamp(0, 1)
    photo, mask = torch.stack(photos), torch.stack(masks)[:, None]; view = torch.stack([l["view"] for l in L]); truth["pitch"] = torch.rad2deg(torch.asin(view[:, 2, 1].clamp(-1, 1)).to(dev) - torch.atan(oy / zoom)); truth["q"] = 1 / zoom; truth["on"] = ((mask > .5) & (seen > .7)).float(); return photo, mask, truth, F_, L


def inner(photo, mask, thick, back=None, deep=3):
    """The photo with other colours along its outline: those from a little further inside. The pixels at the outline have something of the background or of a bright edge, and on a thick figure they are stretched over the whole side. Thin things, like the hem of an umbrella, stay as they are. thick: how thick the figure is at each place. back: the colours behind. Where a head or a body ends with quite another colour, like an eye close to the outline, that would be smeared round the whole side: there the colour of the back begins already at the outline."""
    on = (mask > .5).float(); c = photo / mask.clamp(min=.5); core = 1 - F.max_pool2d(1 - on, 2 * deep + 1, 1, deep); have, f = core, c * core; blur = lambda v: F.avg_pool2d(v, 3, 1, 1)
    for _ in range(deep + 1): w = blur(have); new = blur(f) / w.clamp(min=1e-3); k = (have < .5) & (w > .05); f = torch.where(k, new, f); have = torch.where(k, torch.ones_like(have), have)
    most = F.max_pool2d(thick.detach() * on, 2 * deep + 1, 1, deep); much = ((most - .06) / .06).clamp(0, 1) * (core < .5) * (have > .5)
    if back is not None: f = f + (back - f) * (((f - back).abs().mean(1, True) - .07) / .07).clamp(0, 1) * ((most - .16) / .1).clamp(0, 1)
    return c + (f - c) * much


def surfaces(o, photo, mask, L, at=0, step=2):
    """The student's figures, in the space of the teacher's. Every second pixel is enough for drawing them small."""
    cut = lambda v: v[..., at::step, at::step] if v.ndim == 4 else v; dev = photo.device; ox, oy = (torch.tensor([float(l[k]) for l in L], device=dev) for k in ("ox", "oy")); m = {k: cut(v) for k, v in o.items()}; m["photo"] = cut(inner(photo, mask, o["front"] - o["back"], o["c_back"])); q = torch.tensor([1 / l["zoom"] for l in L], device=dev); return [nets.to_world(f, l) for f, l in zip(nets.figures(m, (cut(mask) > .5).float(), q, ox, oy, start=at + .5, step=step), L)]


def looks(F_, L, balls, ways, size, zoom=7.):
    """Drawing jobs: every figure from the directions in ways (one list for each)."""
    return [(f, nets.camera(y, p, zoom * b * 1.03, l["middle"].tolist()), zoom, 0., 0.) for f, l, b, w in zip(F_, L, balls, ways) for y, p in w]


# ---------------------------------------------------------------- training

WEIGHTS = dict(shape=2., middle=1.5, zero=.3, bend=1.5, choice=.12, colour=1., hidden=.1, join=.15, inner=.3, camera=.3, sides=1.5, outline=1., look=.25)      # how much each part of the loss counts


def believed(t, ring=2, least=.15):
    """How far the teacher's colours behind can be believed, (B, 1, 64, 64). Two signs of a bad guess: at the outline front and back meet, so they should have the same colour there (a shirt that is white in front and yellow behind); and a colour that is nowhere in the photo (a blue patch on a brown vest)."""
    on = t["on"]; edge = on * (1 - (-F.max_pool2d(-on, 2 * ring + 3, 1, ring + 1))) * (t["front"] - t["back"] < .5).float(); off = (t["c_front"] - t["c_back"]).abs().mean(1, True); num, den = F.avg_pool2d(off * edge, 4), F.avg_pool2d(edge, 4); a = b = 0
    for r, w in ((5, 1.), (11, .03), (25, 1e-3)): blur = lambda v: F.avg_pool2d(F.avg_pool2d(v, 2 * (r // 2) + 1, 1, r // 2), 2 * (r // 2) + 1, 1, r // 2); a = a + w * blur(num); b = b + w * blur(den)
    m = F.avg_pool2d(on, 4); small = lambda v: (F.avg_pool2d(v * on, 4) / m.clamp(min=1e-3)).flatten(2).transpose(1, 2); front, back = small(t["c_front"]), small(t["c_back"]); front = torch.where(m.flatten(2).transpose(1, 2) > .9, front, front.new_tensor(9.))[:, ::7]; new = torch.cdist(back, front, p=1).amin(-1).view(len(on), 1, *m.shape[2:]) / 3
    return ((1 - (a / b.clamp(min=1e-9) - .12) / .15).clamp(least, 1) * (1 - (new - .08) / .08).clamp(least, 1))


def direct(o, t, wide=.05):
    """How far the surfaces, their colours and the camera are from the truth. t can be smaller than the network's 256 pixels (every fourth one, for tests)."""
    N = t["front"].shape[-1]; s = 256 // N; cut = (lambda v: v) if s == 1 else (lambda v: v[..., s // 2::s, s // 2::s]); on = t["on"]; n = on.sum() + 1; each = on.sum((1, 2, 3), True).clamp(min=1); hid = on * (t["hidden"] > .5).float(); h = hid.sum() + 200 / s ** 2; p = {k: cut(o[k]) for k in ("front", "back", "near", "far", "hidden", "join", "c_back", "c_near", "c_far")}; mean = lambda v, w, k: (v * w).sum() / k; out = {}
    # where the middle of the figure is depends on parts that nobody sees: the shape is compared after moving it to the right distance
    e = ((p["front"] + p["back"]) - (t["front"] + t["back"])) / 2; off = (e * on).sum((1, 2, 3), True) / each; e = e - off; out["shape"] = sum(mean((p[k] - off - t[k]).abs(), on, n) for k in ("front", "back")); out["zero"] = off.abs().mean(); bend = 0
    r = 16 // s; low = F.avg_pool2d(on, r); out["middle"] = mean((F.avg_pool2d(e * on, r) / low.clamp(min=1e-3)).abs(), low, low.sum() + 1)
    for k in ("front", "back"):
        d_ = p[k] - t[k]
        for d in (1, 4, 12) if s == 1 else (1, 3): bend = bend + (((d_[..., d:] - d_[..., :-d]).abs().clamp(max=.2) * on[..., d:] * on[..., :-d]).sum() + ((d_[..., d:, :] - d_[..., :-d, :]).abs().clamp(max=.2) * on[..., d:, :] * on[..., :-d, :]).sum()) / n
    out["bend"] = bend; out["inner"] = sum(mean((p[k] - off - t[k]).abs(), hid, h) for k in ("near", "far")) + sum(mean((p[k] - t[k]).abs().mean(1, True), hid, h) for k in ("c_near", "c_far"))
    # colours behind: how likely the right colour was among what could be chosen. An average of two colours gets no praise here
    r = 4 // s; small = (lambda v, w: v) if r == 1 else (lambda v, w: F.avg_pool2d(v * w, r) / F.avg_pool2d(w, r).clamp(min=1e-3)); w = on if r == 1 else F.avg_pool2d(on, r); hw = hid if r == 1 else F.avg_pool2d(hid, r); like = 0; sure = believed(t) if s == 1 and "c_front" in t else None
    for i, (k, m, a) in enumerate((("c_back", w, 1.), ("c_near", hw, .3), ("c_far", hw, .3))):
        c = small(t[k], on if i == 0 else hid); each_ = (o["choice"] * o["shade"][:, i, None].exp()).clamp(1e-4, 1) ** (1 / o["power"][:, None]); far = (each_ - c[:, None]).abs().sum(2); l = -torch.logsumexp(F.log_softmax(o["log"][:, i], 1) - far / (3 * wide), 1).clamp(min=-8); like = like + a * (l[:, None] * m * (1 if sure is None or i else sure)).sum() / (m.sum() + (1 if i == 0 else 20))
    out["choice"] = like + .1 * o["shade"].abs().mean(); out["colour"] = mean((p["c_back"] - t["c_back"]).abs().mean(1, True) * (1 if sure is None else F.interpolate(sure, (N, N), mode="bilinear", align_corners=False)), on, n)
    if "walls" in t: ww = t["walls"] * on; out["join"] = (ww * (p["join"] - t["join"]).abs()).sum() / (ww.sum() + 50)
    out["hidden"] = mean(F.binary_cross_entropy(p["hidden"].clamp(1e-4, 1 - 1e-4), (t["hidden"] > .5).float(), reduction="none"), on, n); out["camera"] = ((o["pitch"] - t["pitch"]).abs() / 10).mean() + 4 * (o["q"] - t["q"]).abs().mean(); return out


def weighed(loss, weights=WEIGHTS): return sum(weights[k] * v for k, v in loss.items())


class Close(torch.nn.Module):
    """Compares pictures by the first layers of a trained YOLO11m, as in train_restore.py."""
    def __init__(self):
        super().__init__(); from ultralytics import YOLO
        self.net = YOLO(ROOT / "yolo11m.pt").model.float().model[:5].eval().requires_grad_(False)

    def forward(self, a, b):
        loss = 0
        for layer in self.net: a, b = layer(a), layer(b); s = b.pow(2).mean((0, 2, 3), keepdim=True).sqrt() + 1e-3; loss = loss + ((a - b) / s).abs().mean()
        return loss / len(self.net)


def compare(a, b, look=None, back=.5, sure=1.):
    """Pictures (n, H, H, 5) of the student and the teacher: difference of the colours and of the outlines, for each pixel that one of them covers. sure (n,): how much the teacher's colours count."""
    A, B = 1 - a[..., 4], 1 - b[..., 4]; n = torch.maximum(A.detach(), B).sum((1, 2)).clamp(min=50); x, y = a[..., :3] + back * a[..., 4:], b[..., :3] + back * b[..., 4:]; out = dict(sides=((x - y).abs().mean(-1).sum((1, 2)) / n * sure).mean(), outline=((A - B).abs().sum((1, 2)) / n).mean())
    if look is not None: out["look"] = look(x.permute(0, 3, 1, 2), y.permute(0, 3, 1, 2))
    return out


def white(o): return (o[..., :3] + o[..., 4:]).clamp(0, 1)


def seer(dev):
    """DINOv2-small: how alike two pictures look, from -1 to 1. The untouched one, not the one inside the student."""
    from transformers import AutoModel
    net = AutoModel.from_pretrained("facebook/dinov2-small").to(dev).eval(); mean, wide = (torch.tensor(v, device=dev).view(1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225]))
    def see(x):
        with torch.no_grad(): return F.normalize(net((F.interpolate(x.permute(0, 3, 1, 2), (224, 224), mode="bilinear", antialias=True) - mean) / wide).last_hidden_state[:, 0], dim=-1)
    return lambda a, b: (see(a) * see(b)).sum(-1).tolist()


def borders(x):
    """How much of the inside of each drawing is a clear border between two colours. Fog has none."""
    c = white(x).permute(0, 3, 1, 2); on = F.avg_pool2d((x[..., 4] < .3).float()[:, None], 9, 1, 4) > .99; d = (c[..., 1:-1, 2:] - c[..., 1:-1, :-2]).abs().sum(1) + (c[..., 2:, 1:-1] - c[..., :-2, 1:-1]).abs().sum(1); m = on[:, 0, 1:-1, 1:-1]; return [float((d[i][m[i]] > .25).float().mean()) if m[i].any() else 0. for i in range(len(x))]


YAWS = (0, 45, 90, 135, 180, 225, 270, 315); EXAM = "overlap dB front back pitch placed placed_dB look look_behind borders borders_teacher".split()


@torch.no_grad()
def exam(net, figs, size=160, sheet=None, ids=None, see=None, most=10):
    """The real photos: how much the student's figures look like the teacher's from 8 sides. overlap, dB: outlines and colours. front, back, pitch: how far these are off. placed: after moving the figure to the right distance, which the teacher itself knows only roughly. look: how alike DINOv2 finds them, from all sides and from behind. borders: see there."""
    net.eval(); r = random.Random(0); rows, got = [], []
    for i in ids if ids is not None else range(len(figs)):
        photo, mask, t, F_, L = lessons(figs, [i], r, still=True); o = net(photo, mask); ball = [figs.all[i]["ball"]]; way = [[(y, 10) for y in YAWS]]; b = nets.draw(looks(F_, L, ball, way, size), size); B, y = 1 - b[..., 4], b[..., :3] + b[..., 4:]; on = t["on"]; off = (((t["front"] + t["back"]) - (o["front"] + o["back"])) / 2 * on).sum() / on.sum(); row = []
        for move in (0., off):
            q = {k: v + move if k in ("front", "back", "near", "far") else v for k, v in o.items()}
            a = nets.draw(looks(surfaces(q, photo, mask, L), L, ball, way, size), size); A, x = 1 - a[..., 4], a[..., :3] + a[..., 4:]; k = torch.maximum(A, B) > .5; row += [overlap(A[1:], B[1:]), float(np.mean([-10 * math.log10(float(((x[j] - y[j])[k[j]] ** 2).mean()) + 1e-6) for j in range(1, 8)]))]
            if move is not off: mine = a; row += [float(((o[k_] - t[k_]).abs() * on).sum() / on.sum()) for k_ in ("front", "back")] + [float((o["pitch"] - t["pitch"]).abs())]
        l = see(white(mine), white(b)) if see else [0.] * 8; got.append(row + [float(np.mean(l[1:])), float(np.mean(l[3:6])), float(np.mean(borders(mine)[3:6])), float(np.mean(borders(b)[3:6]))])
        if sheet and len(rows) < 2 * most: p = F.interpolate(photo + 1 - mask, (size, size), mode="area")[0].permute(1, 2, 0); rows += [torch.cat([p, *y], 1), torch.cat([torch.ones_like(p), *white(mine)], 1)]
    if sheet: Path(sheet).parent.mkdir(parents=True, exist_ok=True); Image.fromarray((torch.cat(rows).cpu().numpy().clip(0, 1) * 255).astype(np.uint8)).save(sheet, quality=90)
    return dict(zip(EXAM, np.mean(got, 0).tolist()))


def told(e): return f"overlap {e['overlap']:.3f}  {e['dB']:.2f} dB  placed {e['placed']:.3f}  {e['placed_dB']:.2f} dB  look {e['look']:.3f}, behind {e['look_behind']:.3f}  borders {e['borders']:.3f} ({e['borders_teacher']:.3f})  front {e['front']:.3f} back {e['back']:.3f} pitch {e['pitch']:.1f}"


def judged(e): return e["placed"] + e["placed_dB"] / 40 + e["look"] / 2 + e["look_behind"] / 2


def start_net(size="small", blocks=12, grid=24, **more):
    import glob
    found = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--facebook--dinov2-{size}/snapshots/*/model.safetensors"))
    if not found: raise SystemExit(f"facebook/dinov2-{size} is not in the Hugging Face cache")
    net = nets.Net(blocks, grid, dict(small=384, base=768)[size], **more); net.look.start(found[0]); return net


def named(a):
    """The figures to learn from (of `teach` and of `more`) and those to check with."""
    meta, blind, bad = forbidden(); group = {Path(n).stem: v for n, v in meta.items()}; files = [f for f in sorted(FIGURES.glob("*.npz")) if f.stem in group and group[f.stem]["group"] not in bad and f.stem not in blind and f.stem not in skipped()]; val, learn = ([f for f in files if group[f.stem]["split"] == k] for k in ("val", "train"))
    chosen = {r["name"] for r in json.loads(LIST.read_text())} if LIST.exists() else set(); more = [] if a.plain else [f for f in sorted(SECOND.glob("*.npz")) if f.stem in chosen and f.stem not in {f.stem for f in learn} and (f.stem not in group or group[f.stem]["split"] == "train" and group[f.stem]["group"] not in bad and f.stem not in blind)]; broken = copies() | set(BROKEN) | (set((NEW / "broken.txt").read_text().split()) if (NEW / "broken.txt").exists() else set()); return [f for f in learn + more if f.stem not in broken], val


def train(a):
    dev = device(); home = a.home or NEW; state = home / "train.pt"; home.mkdir(parents=True, exist_ok=True); log = home / "train.log"; tell = lambda *t: say(*t, log=log); learn, val = named(a); shape = dict(size=a.eyes, blocks=a.blocks, grid=a.grid)
    if a.few: learn = learn[::max(1, len(learn) // a.few)][:a.few]
    net = start_net(**shape).to(dev); mean = copy.deepcopy(net).eval().requires_grad_(False); slow = list(net.look.parameters()); ids = {id(p) for p in slow}; fast = [p for p in net.parameters() if id(p) not in ids]; opt = torch.optim.AdamW([dict(params=slow, lr=a.rate * a.slow, base=a.rate * a.slow), dict(params=fast, lr=a.rate, base=a.rate)], weight_decay=a.decay, betas=(.9, .98)); step, spent, best = 0, 0., dict(value=-1)
    if state.exists() and not a.fresh:
        c = torch.load(state, map_location="cpu", weights_only=False); net.load_state_dict(c["net"]); mean.load_state_dict(c["mean"]); opt.load_state_dict(c["opt"]); step, spent, best = c["step"], c["spent"], c["best"]; del c; tell(f"goes on at step {step}, after {spent / 60:.0f} minutes")
        if spent >= a.hours * 3600 and not a.steps: tell("Training is finished. A larger number of --hours goes on, --fresh starts again"); return
    figs, exams = Figures(learn, dev), Figures(val, dev); close = Close().to(dev); see = seer(dev); r = random.Random(step + 1); torch.manual_seed(step + 1); quiz = range(len(figs))[::max(1, len(figs) // 12)][:12]; tell(f"{len(figs)} figures to learn ({sum(f.parent == SECOND for f in learn)} new ones), {len(val)} to check, {sum(p.numel() for p in net.parameters()) / 1e6:.1f} million weights, {a.batch} photos and {a.drawn * a.views} sides at each step, {dev}")
    def put(x, f): torch.save(x, f.with_suffix(".part")); f.with_suffix(".part").replace(f)
    save = lambda: put(dict(net=net.state_dict(), mean=mean.state_dict(), opt=opt.state_dict(), step=step, spent=spent, best=best), state); total, count, odd, deck, begin, saved, first = {}, 0, 0, [], time.time(), time.time(), step
    def check():
        nonlocal best
        e = exam(mean, exams, sheet=home / "val" / f"{step:06d}.jpg", see=see); l = exam(mean, figs, ids=quiz, see=see); tell(f"step {step} val:     {told(e)}"); tell(f"step {step} learned: {told(l)}"); kept = dict(shape=shape, best=dict(value=judged(e), step=step, **e), net={k: v.half() if v.is_floating_point() else v for k, v in mean.state_dict().items()}); put(kept, home / f"late_{step:06d}.pt"); [f.unlink() for f in sorted(home.glob("late_*.pt"))[:-4]]
        if judged(e) > best["value"]: best = kept["best"]; put(kept, home / "best.pt")
    while (step < first + a.steps) if a.steps else (spent < a.hours * 3600):
        t0 = time.time(); part = min(1., (step - first) / a.steps if a.steps else spent / (a.hours * 3600)); rate = min(1, (step + 1) / 200) * (.02 + .98 * .5 * (1 + math.cos(math.pi * part)))
        for g in opt.param_groups: g["lr"] = g["base"] * rate
        while len(deck) < a.batch: d = list(range(len(figs))); r.shuffle(d); deck += d
        which, deck = deck[:a.batch], deck[a.batch:]; net.train(); opt.zero_grad(); loss, full, n = {}, 0., a.batch // a.parts; k = a.drawn // a.parts if part >= a.direct else 0
        for some in (which[i:i + n] for i in range(0, a.batch, n)):      # in parts, because all photos of a step at once need too much memory
            photo, mask, truth, F_, L = lessons(figs, some, r, real=a.real, warp=a.warp, extra=a.extra)
            with torch.autocast(dev, torch.bfloat16, enabled=dev == "mps" and a.half): o = net(photo, mask)
            o = {k_: v.float() for k_, v in o.items()}; l = direct(o, truth)
            if k:
                ways = [[(r.uniform(0, 360), r.uniform(55, 85) if r.random() < .1 else r.uniform(-12, 35)) for _ in range(a.views)] for _ in some[:k]]; balls = [max(figs.all[i]["ball"], v.get("ball", 0)) for i, v in zip(some[:k], L)]; on = truth["on"][:k]; off = ((truth["front"] + truth["back"] - o["front"] - o["back"])[:k] / 2 * on).sum((1, 2, 3), True) / on.sum((1, 2, 3), True).clamp(min=1); q = {m: o[m][:k] + (off if m in ("front", "back", "near", "far") else 0) for m in ("front", "back", "near", "far", "hidden", "join", "c_back", "c_near", "c_far")}
                with torch.no_grad(): b = nets.draw(looks(F_[:k], L[:k], balls, ways, a.size), a.size); w = F.avg_pool2d(truth["on"], 4); sure = ((believed(truth) * w).sum((1, 2, 3)) / w.sum((1, 2, 3)).clamp(min=1))[:k].repeat_interleave(a.views)
                l.update(compare(nets.draw(looks(surfaces(q, truth["c_front"][:k], (mask[:k] > .5).float(), L[:k], at=r.randrange(2)), L[:k], balls, ways, a.size), a.size), b, close, r.random(), sure))
            all_ = weighed(l) / a.parts; all_.backward(); full = full + all_.detach(); loss = {m: loss.get(m, 0.) + v.detach() / a.parts for m, v in l.items()}; del o, l, all_, F_
        big = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
        if not (math.isfinite(float(full)) and math.isfinite(float(big))):
            odd += 1; tell(f"step {step}: not a number, skipped"); opt.zero_grad()
            if odd > 20: raise SystemExit(f"Too many steps without a number. The last good state is {state}: start the same command again, perhaps with a smaller --rate")
        else: opt.step(); odd = max(0, odd - .05)
        with torch.no_grad(): k = min(.998, (step + 1) / (step + 20)); [m.lerp_(p, 1 - k) for m, p in zip(mean.parameters(), net.parameters())]
        step += 1; count += 1; spent += time.time() - t0
        for k, v in loss.items(): total[k] = total.get(k, 0.) + float(v)
        if step % a.tell == 0: tell(f"step {step}  {spent / 60:.1f} min  {(time.time() - begin) / (step - first):.2f} s/step  " + "  ".join(f"{k} {v / count:.3f}" for k, v in total.items()) + f"  rate {rate:.2f}" + (f"  {torch.mps.driver_allocated_memory() / 1e9:.1f} GB" if dev == "mps" else "")); total, count = {}, 0
        if step % a.exam == 0: check()
        if time.time() - saved > 420: save(); saved = time.time()
        if step % 50 == 0 and dev == "mps": torch.mps.empty_cache()
        if a.minutes and time.time() - begin > a.minutes * 60 and (a.steps or spent < a.hours * 3600): save(); tell(f"pause at step {step}, {spent / 60:.0f} of {a.hours * 60:.0f} minutes are over"); raise SystemExit(MORE)
    check(); save(); tell(f"finished after {spent / 60:.0f} minutes and {step} steps. Best: step {best.get('step')}, overlap {best.get('overlap', 0):.3f}, {best.get('dB', 0):.2f} dB. Next: export")


def alike(a, b):
    """Two figures (n, H, H, 5) from the same sides: overlap of the outlines and closeness of the colours (dB) for each side."""
    A, B = 1 - a[..., 4], 1 - b[..., 4]; k = torch.maximum(A, B) > .5; d = ((white(a) - white(b)) ** 2).mean(-1); return [overlap(x, y) for x, y in zip(A, B)], [-10 * math.log10(float(v[m].mean()) + 1e-6) if m.any() else 0. for v, m in zip(d, k)]


def picture(rows): return Image.fromarray((torch.cat([torch.cat(list(r), 1) for r in rows]).detach().cpu().numpy().clip(0, 1) * 255).astype(np.uint8))


# ---------------------------------------------------------------- the finished file, and the score

class Answer(torch.nn.Module):
    """The network with its answers in the order of student_figure.NAMES."""
    def __init__(self, net): super().__init__(); from student_figure import NAMES; self.net, self.names = net, NAMES

    def forward(self, photo, mask): o = self.net(photo, mask); return tuple(o[n] for n in self.names)


def kept(f):
    """A network from best.pt or one of the late ones."""
    c = torch.load(f, map_location="cpu", weights_only=False); q = c["shape"]; net = nets.Net(q["blocks"], q["grid"], dict(small=384, base=768)[q["size"]]); net.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in c["net"].items()}); return net.eval(), c["best"]


def export(a):
    import student_export
    from student_figure import NAMES
    a.net = a.net or NEW / "best.pt"; a.out = a.out or MODEL; a.out.parent.mkdir(parents=True, exist_ok=True)
    if not a.net.exists(): raise SystemExit(f"{a.net} is missing. First: train_student_figure.py train")
    net, best = kept(a.net); f = named(a)[1][0]; d = load(f); small = lambda v: torch.from_numpy(cv2.resize(v, (nets.SIDE,) * 2, interpolation=cv2.INTER_AREA)).float() / 255; x, m = small(d["square"]).permute(2, 0, 1)[None], small(d["mask"])[None, None]
    off = student_export.export(Answer(net), (x * m, m), a.out, inputs=("photo", "mask"), outputs=NAMES, bits=a.bits); print("file against the network with weights of 8 bits, largest difference: " + "  ".join(f"{n} {v:.2g}" for n, v in zip(NAMES, off)))
    from student_core import run
    with torch.no_grad(): full = Answer(net)(x * m, m)
    print("file against the network as it was trained, mean difference inside the figure: " + "  ".join(f"{n} {(lambda e: float(e[..., m[0, 0] > .5].mean()) if e.ndim == 4 else float(e.mean()))(abs(v - torch.from_numpy(w))):.2g}" for n, v, w in zip(NAMES, full, run(str(a.out.resolve()), (x * m).numpy(), m.numpy())))); print(f"val: {best}")


def upright(scene, yaw):
    """A figure in the middle and 1 large, and turned so that yaw 0 is the side of the photo."""
    p = scene["place"][scene["solid"] > .3]; p = p[torch.randperm(len(p), generator=torch.Generator().manual_seed(0))[:20000].to(p.device)]; lo, hi = (torch.quantile(p, q, dim=0) for q in (.005, .995)); size = float((hi - lo).max()); f = nets.teacher_figure(scene, scene["place"].device); return dict(f, place=(f["place"] - (lo + hi) / 2) / size, form=f["form"] / size), yaw, float((hi - lo)[2] / (hi - lo)[:2].max())


def score(a):
    """Both get the same cut-out picture. Then their figures are drawn from the same 8 sides, each in the middle and equally large, as a visitor sees them."""
    import student_figure as R
    a.plain = True; dev = device(); files = sorted(TEST.glob("*.npz")) if a.split == "test" else named(a)[1]; a.out.mkdir(parents=True, exist_ok=True); size = 256; rows, got, names = [], [], []
    if a.names: files = [f for f in files if f.stem in a.names]
    if not files: raise SystemExit("No figures to check with")
    make, see = R.Figure(a.model, quick=not a.normal), seer(dev); to = lambda s: {k: torch.from_numpy(v).float().to(dev) if isinstance(v, np.ndarray) else v.float().to(dev) for k, v in s.items()}
    for f in files:
        d = load(f, dev); png = f.with_suffix(".png"); square, mask = R.prepare(Image.open(png)) if png.exists() else (Image.fromarray(d["square"]).resize((1024, 1024), Image.BICUBIC), Image.fromarray(d["mask"]).resize((1024, 1024), Image.BICUBIC)); make.square, make.mask = square, mask; t = time.time(); scene = make.make(); took = time.time() - t; maps = make.maps; (a.out / (f.stem + ".splat")).write_bytes(R.to_splat(scene)); q, pitch = float(maps["q"][0]), float(maps["pitch"][0]); s = to(scene); photo = torch.from_numpy(d["square"].copy()).float().to(dev) / 255; m = torch.from_numpy(d["mask"]).float().to(dev) / 255
        lo, hi = d["small"]["box"]; big = d["small"]; T = dict(place=(big["place"].float() + 32768) / 65535 * (hi - lo) + lo, size=big["size"].float(), turn=big["turn"].float(), colour=big["colour"].float() / 255, solid=big["solid"].float() / 255); v = d["lens"]["view"]; yaw = math.degrees(math.atan2(float(v[2, 0]), float(v[2, 2]))); high = math.degrees(math.asin(max(-1., min(1., float(v[2, 1])))))
        with torch.no_grad():
            front = [nets.draw([job], 512)[0] for job in ((nets.teacher_figure(T, dev), v, d["lens"]["zoom"], d["lens"]["ox"], d["lens"]["oy"]), (nets.teacher_figure(s, dev), nets.camera(0, pitch, .6 / max(q, 1e-3)), 1 / max(q, 1e-3), 0., 0.))]; sides = []
            for fig, turn, thick in (upright(T, yaw), upright(s, 0.)): sides.append(nets.draw([(fig, nets.camera(turn + y, 8, 6), 6 / .62, 0., 0.) for y in YAWS], size)); sides[-1] = (sides[-1], thick)
        (x, thin), (y, own) = sides; o, db = alike(y, x); look = see(white(y), white(x)); fit = [(overlap(1 - z[..., 4], m), -10 * math.log10(float(((z[..., :3] - photo)[m > .5] ** 2).mean()) + 1e-6)) for z in front]; g = dict(front=fit[1][0], front_dB=fit[1][1], teacher_front=fit[0][0], teacher_front_dB=fit[0][1], overlap=float(np.mean(o[1:])), dB=float(np.mean(db[1:])), look=float(np.mean(look[1:])), back_overlap=o[4], back_look=look[4], thick=own, teacher_thick=thin, pitch=abs(pitch - high), seconds=took, splats=len(scene["place"])); got.append(g); names.append(f.stem)
        say(f"{f.stem}: " + "  ".join(f"{k} {v:.3f}" if v < 10 else f"{k} {v:.1f}" for k, v in g.items()), log=NEW / "score.log"); p = Image.new("RGB", (512, 512), "white"); p.paste(Image.fromarray((d["square"] / np.maximum(d["mask"][..., None] / 255., .02)).clip(0, 255).astype(np.uint8)), mask=Image.fromarray(d["mask"])); p = torch.from_numpy(np.array(p.resize((size, size), Image.LANCZOS))).float().to(dev) / 255; rows += [[p, *white(x)], [torch.ones_like(p), *white(y)]]
    for i in range(0, len(rows), 8): picture(rows[i:i + 8]).save(a.out / f"sheet_{i // 8}.jpg", quality=90)
    mean = {k: float(np.mean([g[k] for g in got])) for k in got[0]}; write(a.out / "score.json", dict(mean=mean, pictures=dict(zip(names, got)))); say(f"mean of {len(got)} pictures: " + "  ".join(f"{k} {v:.3f}" if v < 10 else f"{k} {v:.1f}" for k, v in mean.items()), log=NEW / "score.log"); print(f"Sheets in {a.out}: photo and teacher, below them the student")


def speed(a):
    """The finished program on raw val photos, on two slow cores: seconds for each picture and the memory it needs."""
    import tempfile
    a.plain = True; load_ = os.getloadavg()[0]; ready = all((ROOT / "model" / "student" / f"{n}.onnx").exists() for n in ("cut", "detect")) and not a.cut; files = named(a)[1][:a.count]; made = NEW / "speed"; NEW.mkdir(parents=True, exist_ok=True); shutil.rmtree(made, ignore_errors=True)
    if load_ > 5: say(f"the computer is busy (load {load_:.1f}), so these times are too long", log=NEW / "score.log")
    with tempfile.TemporaryDirectory() as d:
        for f in files:
            if ready: shutil.copy(next((DATA / "images" / "val").glob(f.stem + ".*")), d); continue
            x = load(f); m = x["mask"]; Image.fromarray(np.dstack([(x["square"] / np.maximum(m[..., None] / 255., .02)).clip(0, 255).astype(np.uint8), m])).save(Path(d) / (f.stem + ".png"))
        slow = ["taskpolicy", "-b"] if sys.platform == "darwin" and not a.fast else []; r = subprocess.run([*slow, "/usr/bin/time", "-l", sys.executable, "-B", str(Path(__file__).with_name("student_figure.py")), d, str(made), "--model", a.model, *["--quick"] * a.quick], capture_output=True, text=True, env={**os.environ, "NAIWA_THREADS": "2"})
    if r.returncode: raise SystemExit(r.stdout + r.stderr)
    each = [float(v) for v in re.findall(r"MB, ([\d.]+) s\)", r.stdout)]; memory = re.search(r"(\d+)\s+maximum resident", r.stderr); print(r.stdout); say(f"{'raw photos' if ready else 'cut-out pictures, without the time for cutting them out'}: {np.median(each):.1f} s for each picture (the first {each[0]:.1f} s), {int(memory.group(1)) / 2 ** 20 if memory else 0:.0f} MB of memory, load {load_:.1f}", log=NEW / "score.log")


def status(a):
    a.plain = False; learn, val = named(a); print(f"lessons: {len(learn)} figures ({sum(f.parent == SECOND for f in learn)} new ones), {len(val)} to check with")
    if (NEW / "best.pt").exists(): print("best network:", torch.load(NEW / "best.pt", map_location="cpu", weights_only=False)["best"])
    print(f"{MODEL}: " + (f"{MODEL.stat().st_size / 1e6:.1f} MB" if MODEL.exists() else "not there yet"))
    for f in (LOG, NEW / "score.log"):
        if f.exists(): print(f"\n{f.name}:", *f.read_text().splitlines()[-4:], sep="\n  ")


def everything(a):
    """The steps after `teach`, one after the other. The network begins with a whole piece of its own."""
    begun = time.time(); left = lambda: max(3, a.minutes - (time.time() - begun) / 60)
    def run(*c): print("\n>", *c, flush=True); return subprocess.run([sys.executable, "-B", "-u", __file__, *map(str, c)]).returncode
    if a.figures:
        names = [r["name"] for r in json.loads(LIST.read_text())[:a.figures]] if LIST.exists() else []; lost = lambda: json.loads((EXTRA / "failed.json").read_text()) if (EXTRA / "failed.json").exists() else {}; waiting = lambda: [n for n in names if not (SECOND / f"{n}.npz").exists() and n not in lost()]
        if waiting() or not names:
            code = run("more", "--figures", a.figures, "--minutes", left())
            if code not in (0, MORE): sys.exit(code)
            print(f"{len(waiting())} of {len(names)} figures of the teacher are still missing"); sys.exit(MORE)
    code = run("train", "--half", "--hours", a.hours, "--minutes", left()); sys.exit(code or run("export") or run("score", NEW / "score_val"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); s = p.add_subparsers(dest="do", required=True)
    q = s.add_parser("pick"); q.add_argument("--cut", type=float, default=.35, help="how much of the outline may lie on the edge of the picture")
    q = s.add_parser("borrow"); q.add_argument("--pages", nargs="*", default=["runs/splat/hq2/fresh5_new/index.html", "runs/splat/show/index.html", "runs/splat/hq2/fresh6_new/index.html"])
    q = s.add_parser("teach"); q.add_argument("--hours", type=float, default=5.); q.add_argument("--minutes", type=float, default=0); q.add_argument("--full", action="store_true", help="all steps and four attempts for each figure, as splat.py does it"); q.add_argument("--val", type=int, default=10, help="how many pictures of the split val"); q.add_argument("--count", type=int, default=0, help="for tests"); q.add_argument("--only", nargs="*"); q.add_argument("--seed", type=int, default=0)
    q = s.add_parser("more"); q.add_argument("--figures", type=int, default=0, help="only so many from the top of the list"); q.add_argument("--minutes", type=float, default=0); q.add_argument("--only", nargs="*"); q.add_argument("--count", type=int, default=0, help="how many this time"); q.add_argument("--again", action="store_true", help="also those that failed before"); q.add_argument("--seed", type=int, default=0)
    q = s.add_parser("train"); q.add_argument("--hours", type=float, default=1.); q.add_argument("--minutes", type=float, default=0); q.add_argument("--batch", type=int, default=8); q.add_argument("--parts", type=int, default=2, help="a step is computed in so many parts, which needs less memory"); q.add_argument("--drawn", type=int, default=4, help="how many photos of a step are also compared as finished figures"); q.add_argument("--views", type=int, default=2); q.add_argument("--size", type=int, default=160); q.add_argument("--rate", type=float, default=4e-4); q.add_argument("--slow", type=float, default=.03, help="how fast DINOv2 learns, next to the rest"); q.add_argument("--decay", type=float, default=.05); q.add_argument("--clip", type=float, default=1.); q.add_argument("--real", type=float, default=.5); q.add_argument("--warp", type=float, default=.6, help="how many of the drawn photos show a figure that was bent and stretched"); q.add_argument("--extra", type=float, default=.8, help="how many of the drawn photos may get painted clothes, things like hats and umbrellas, or a second figure"); q.add_argument("--eyes", default="small"); q.add_argument("--blocks", type=int, default=12); q.add_argument("--grid", type=int, default=24); q.add_argument("--direct", type=float, default=.25, help="this part of the time without drawing"); q.add_argument("--exam", type=int, default=500); q.add_argument("--tell", type=int, default=50); q.add_argument("--half", action="store_true", help="compute in 16 bits"); q.add_argument("--fresh", action="store_true"); q.add_argument("--plain", action="store_true", help="only the figures of teach"); q.add_argument("--few", type=int, default=0, help="for tests: this many figures"); q.add_argument("--steps", type=int, default=0, help="for tests: instead of hours"); q.add_argument("--home", type=Path, help="where everything is written")
    q = s.add_parser("export"); q.add_argument("--net", type=Path); q.add_argument("--out", type=Path); q.add_argument("--bits", type=int, default=8); q.add_argument("--plain", action="store_true")
    q = s.add_parser("score"); q.add_argument("out", type=Path); q.add_argument("names", nargs="*"); q.add_argument("--model", default=str(MODEL)); q.add_argument("--split", default="val", choices=("val", "test"), help="test: only once, at the very end"); q.add_argument("--normal", action="store_true", help="with the closed sides and the decided back of the normal program. Not comparable with scores from before 2027, which are all like --quick")
    q = s.add_parser("speed"); q.add_argument("--model", default=str(MODEL)); q.add_argument("--count", type=int, default=5); q.add_argument("--fast", action="store_true", help="on the fast cores"); q.add_argument("--cut", action="store_true", help="photos that are cut out already"); q.add_argument("--quick", action="store_true", help="the quick way of the program")
    s.add_parser("status"); q = s.add_parser("all"); q.add_argument("--figures", type=int, default=108, help="how many of more/list.json get a figure of the teacher, about 100 to 130 s each. 0: only the figures that are there"); q.add_argument("--hours", type=float, default=1.); q.add_argument("--minutes", type=float, default=26)
    a = p.parse_args(); globals()[dict(all="everything").get(a.do, a.do)](a)
