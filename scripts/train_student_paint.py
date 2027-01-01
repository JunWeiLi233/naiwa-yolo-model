"""Trains the network that paints the subject as 奶蛙 in one step: model/student/paint.onnx. It begins with the hazy first painter (train_student_transform.py paint) and learns to paint as crisply as the teacher (transform.py), and then to keep spots, feathers and folds.

usage, in this order, after `train_student_transform.py uploads`, `teach` and `paint`, and after `train_student_cut.py`, whose cut.onnx must be in model/student:
  train_student_paint.py photos [--minutes 30] [--limit 5]      the teacher transforms the real photos of runs/student/photos, one try each: more lessons (GPU, about 10 s a photo)
  train_student_paint.py train --name full --pull 3 --lr 4e-4 --steps 9000 --own .02 .25 .5 .75 --every 15 [--minutes 30]       the first training (GPU, 1.7 s a step, 4.3 hours). Writes NAME/paint.ckpt, paint.pt, paint.onnx, check.jpg, own/ and every --snap steps NAME/steps/paint_STEP.pt
  train_student_paint.py mix --name full --at 4000 6000 8000 9000        the average of the networks at these steps: NAME/mix.pt and mix.onnx. Shown without names, it was preferred to the last step 18 times, and the last step 6 times (72 pictures)
  train_student_paint.py more --name more [--minutes 28] [--install]     the second training, with the words of the cutter. It begins with full/mix.pt and the judges of full/paint.ckpt, and makes the four parts of MORE one after the other (GPU, 2.7 s a step, 3 hours). Writes NAME/1 to NAME/4 and, at the end, NAME/4/paint.onnx
  train_student_paint.py export --name NAME [--install]         writes NAME/paint.onnx again (--last: from the checkpoint of a training that still runs; --file FILE.pt: any other state, the .onnx is written beside it)
--install copies the .onnx to model/student/paint.onnx (or NAIWA_STUDENT). student_transform.py is made for the file of `more`, which has two inputs, "x" and "words". The files of `train` and `mix` have only "x"; they run there too, but are not told the word.

The installed file is the average network (ema) after part 4 of `more`, without the parts that only helped it to learn. What cannot be repeated exactly:
- `train` did not begin with the first painter itself but with a state that had learned from it for 3,000 steps in four short trials, with earlier forms of the losses below, and with the judges of the last trial: --start and --judges runs/student/transform_paint2/t5/paint.ckpt. Without them the judges learn alone for the first --alone steps; that way it has not been trained to the end yet.
- The four parts of `more` were four commands with the same options and losses as in MORE. In one go they have only been tried with --limit 5, not to the end. To repeat only the last one: more --name NAME --from 4 --start FILE --judges FILE, both runs/student/better/paint/t5/paint.ckpt.
- A GPU never gives exactly the same weights twice.
With --minutes N it saves everything after N minutes and ends with 75, "more to do": the same command goes on. A finished step ends with 0, also when it is started again.
Everything is kept in runs/student/transform_paint2 (or NAIWA_PAINT); the lessons of train_student_transform.py (runs/student/transform or NAIWA_TRANSFORM) are only read. It learns only from what good() accepts. Held-back uploads (held) are never learned from.

How it learns, and why:
- Place by place the student is compared with the teacher only where the teacher's place is certain: eyes, smile and nose, coarse colours, and forms (YOLO11m's layers 3, 4 and 6). For skin, fur and feathers it is the strength of the lines in windows of 32 pixels that counts, not where each line is: a loss that goes pixel by pixel likes haze better than a feather that is 4 pixels off.
- Six judges say from the first step on what looks like the teacher. They also get blurred pictures of the teacher as "not the teacher", so haze is what they look for. Both pictures are put into the original first, as it is done at work, so that they cannot tell them apart by a seam.
- The pull of the judges is measured every 8 steps and kept at --pull times that of all other losses.
- Values that neither start, original nor teacher have within 4 pixels cost extra: dark and bright rims.
What `more` adds (more_losses):
- The painter is told what the subject is (146 numbers), mostly as the cutter says it, for the cutter is wrong now and then at work too.
- place: the teacher keeps most spots, feathers and folds of 4 to 32 pixels where the grey forms have them, which the student sees too. Where he agrees with them his pattern is certain, and the student is compared with it place by place and in colour. strong: everywhere they must be as strong as his.
- wise: the comparison in the eyes of DINOv2, and four more judges who see with them.
- tint, tone: no red or green marks where the teacher has none near, and the whole picture as warm as his. Stronger judges bring such marks.
- Lessons with much certain pattern come up to three times as often as the middle one.
- student_transform.draw() has a rule after the network (calm, round_eyes) against the pale and red marks that are left. The training does not know it.
"""
import argparse, copy, math, os, random, shutil, sys, time
from pathlib import Path

os.environ.setdefault("NAIWA_WORKERS", "2"); os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", ".3")      # the GPU gives unused memory back early, so other programs can go on
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent))
import train_student_transform as T
from student_transform_nets import Judges, Paint2, Paint3, PaintOut, Sees, apart, bands

ROOT = T.ROOT; HERE = Path(os.environ.get("NAIWA_PAINT", ROOT / "runs/student/transform_paint2")); PAIRS, PHOTOS = HERE / "pairs", ROOT / "runs/student/photos"
# What `more` does: the options of the four parts that made the installed file, each begun with the one before. Parts 1 and 4 ended at step `until`; the plan of the learning rate is the one for all `steps`.
# warm: steps until the full learning rate. late: from this part of the plan on it gets smaller. mean: how slowly the average network follows, at most; slow: so many times more slowly at the beginning (with 1 it is an average of only 3 steps at step 100, and its yellow jumped by a degree in 10 steps). rim: so many times the usual weight against rims. The others are weights in more_losses
USUAL = dict(words=True, lr=4e-4, pull=3., mean=.995, warm=100, late=.6, rich=3., strong=.6, lean=0., wise=0., rim=1., tint=0., slow=1, own=[], every=12., until=0)
MORE = {1: dict(USUAL, steps=840, until=621),
        2: dict(USUAL, steps=640, warm=60, pull=10., lean=.5),
        3: dict(USUAL, steps=500, warm=60, pull=10., lean=.5, wise=.08, rim=3.),
        4: dict(USUAL, steps=8000, until=2000, pull=10., lean=.5, wise=.08, rim=3., tint=8., mean=.998, slow=5, own=[.02, .25, .5, .75], every=60.)}


# ---------------------------------------------------------------- more lessons: the teacher and real photos

def chosen():
    """The photos to transform, in three groups, the best first. Not the few with a person and an animal in one mask: only right with a box, says the README of the photos."""
    keep, bad = T.read(PHOTOS / "keep.json"), T.read(PHOTOS / "no_eyes.json") if (PHOTOS / "no_eyes.json").exists() else {}; mixed = T.read(PHOTOS / "corrections.json")["with_box"]; out = ([], [], [])
    for name, x in sorted(keep.items()):
        f, m = (PHOTOS / "lessons" / f"{name}{e}" for e in (".jpg", ".json")); k = PHOTOS / "lessons/masks" / f"{name}.png"
        if x["use"] != "learn" or name in mixed or not (f.exists() and k.exists()) or m.exists() and T.read(m).get("use") != "learn": continue
        a = cv2.connectedComponentsWithStats((cv2.imread(str(k), 0) > 127).astype(np.uint8))[2][1:, 4]; several = (a > .08 * a.sum()).sum() > 1 or x.get("word", "").startswith("two ")
        out[2 if several else int(name in bad)].append(str(f.relative_to(ROOT)))
    return out


def photos(a):
    """teach() of train_student_transform.py itself; only the folders and the list are others. Photos marked "learn" in keep.json, with the mask of that folder. Never the ones marked "check".
    First photos of one subject whose eyes were found rightly; then those in no_eyes.json (there the teacher may put eyes in a wrong place, and good() leaves many out); groups of animals last: only one of them gets marked eyes, the teacher makes up the others, and most of them are left out. So it may be stopped early."""
    import transform_data
    words = T.HERE / "words.pt"; HERE.mkdir(parents=True, exist_ok=True)
    if not (HERE / "words.pt").exists() and words.exists(): shutil.copyfile(words, HERE / "words.pt")      # what the language part said, so that it need not be loaded
    T.HERE, T.PAIRS, T.MASKS, T.UPLOADS, T.FAILED = HERE, PAIRS, PHOTOS / "lessons/masks", HERE / "none", HERE / "failed.json"
    transform_data.find_masks = lambda files, folder, boxes=None: [Path(folder) / f"{Path(f).stem}.png" for f in files]      # the masks are there already and must not be made again
    a.test, a.tries, a.others, a.budget = False, 1, 0, 0; begun, minutes = time.time(), a.minutes; groups = chosen(); print(len(groups[0]), "photos, then", len(groups[1]), "whose eyes were not found rightly, then", len(groups[2]), "with several animals", flush=True)
    for g in groups:
        left = [f for f in g if not (T.PAIRS / f"{Path(f).stem}.json").exists()][:a.limit or None]
        if left and minutes: a.minutes = minutes - (time.time() - begun) / 60; a.minutes < 1 and T.more()      # --minutes is for all groups together
        if left: T.lists = lambda left=left: ({"docs": [], "real": [], "made": []}, {"animals": left, "others": []}); T.teach(a)
        if left and a.limit: break
    rows = [T.read(f) for f in T.PAIRS.glob("*.json")]; print(len(rows), "photos transformed,", sum(T.good(r, 0) for r in rows), "good whole and", sum(len(r["draws"]) > 1 and T.good(r, 1) for r in rows), "good close-ups")


# ---------------------------------------------------------------- lessons

def paintings():
    """Every good draw() of the teacher, from both folders: to learn from, held back (the same as for the first painter), held-back photos. A photo must still be marked "learn", and its eyes must be nearly clean: in groups of animals the teacher makes up more eyes than are marked."""
    keep = T.read(PHOTOS / "keep.json"); fine = lambda d, x: d != PAIRS or keep.get(x["name"], {}).get("use") == "learn" and x["first"]["stray"] <= .06 and x["last"]["stray"] <= .06
    out = [dict(name=x["name"], i=i, sort=x["sort"], close=x.get("close"), folder=str(d), **s) for d in (T.PAIRS, PAIRS) for f in sorted(d.glob("*.json")) for x in [T.read(f)] if fine(d, x) for i, s in enumerate(x["draws"]) if T.good(x, i)]
    return [x for x in out if not T.held(x["name"])], [x for x in out if T.held(x["name"]) and x["folder"] == str(T.PAIRS)], [x for x in out if T.held(x["name"]) and x["folder"] != str(T.PAIRS)]


def four(x):
    s = T.rgb(f"{x['folder']}/{x['name']}_{x['i']}.jpg"); w = s.shape[1] // 4; return [s[:, j * w:(j + 1) * w] for j in range(4)], T.grey(f"{x['folder']}/{x['name']}_{x['i']}.png")


def paste(m, i):
    """How the painting is put into the upload at work (Transform.whole): a little wider than the mask, with a soft edge. A close-up is larger, so its edge is wider."""
    n, s = ((5, 1.5), (11, 3.3))[i]; return cv2.GaussianBlur(cv2.dilate(m, np.ones((n, n), np.uint8)), (0, 0), s)


def sure_map(x, shape):
    """1 where the teacher's place is certain: eyes and smile, which are drawn on already. Less at nostrils and mouth."""
    w = np.zeros(shape, np.float32); dot = lambda u, v, a, b, k: cv2.ellipse(w, (round(u), round(v)), (max(1, round(a)), max(1, round(b))), 0, 0, 360, k, -1)
    if x["nose"]: a, b, c, d = x["nose"]; dot((a + c) / 2, (b + d) / 2 + .3 * (d - b), .8 * (c - a), 1.1 * (d - b), .3)
    if x["smile"]: dot(x["smile"][0], x["smile"][1] - .15 * x["smile"][2], .65 * x["smile"][2], .35 * x["smile"][2], 1.)
    for u, v, d in x["eyes"]: dot(u, v, .7 * d, .7 * d, 1.)
    return cv2.GaussianBlur(w, (0, 0), 2)


class Often(list):
    """A list that gives some of its lessons more often: those with much certain pattern up to `most` times as often as the middle one."""
    def __init__(self, rows, much, most): super().__init__(rows); w = np.clip(np.array(much) / np.median(much), .5, most) if most else np.ones(len(rows)); self.sum = np.cumsum(w) / np.sum(w)

    def pick(self, r): return self[min(int(np.searchsorted(self.sum, r.random())), len(self) - 1)]


def rich(rows):
    """How much certain pattern each lesson has. Kept in rich.json (about 2 minutes)."""
    f = HERE / "rich.json"; got = T.read(f) if f.exists() else {}; key = lambda x: f"{x['name']}_{x['i']}"; t = lambda v: torch.from_numpy(v.astype(np.float32) / 255).permute(2, 0, 1)[None]; new = [x for x in rows if key(x) not in got]
    for n, x in enumerate(new):
        (im, _, hint, y), m = four(x); k = torch.from_numpy(m.astype(np.float32) / 255)[None, None]; k = (k > .5).float() * (1 - torch.from_numpy(sure_map(x, m.shape))[None, None].clamp(0, 1)); z = torch.cat([t(hint).mean(1, keepdim=True), t(im).mean(1, keepdim=True)], 1)
        got[key(x)] = round(float(np.mean([float(((v ** 2).mean(1, keepdim=True) * c).sum() / q.sum().clamp(min=1)) ** .5 for v, c, _, q in certain(t(y), z, k)])), 5)
        if n % 200 == 199: print(f"   patterns of {n + 1} lessons measured", flush=True); T.write(f, got)
    if new: T.write(f, got)
    return [got[key(x)] for x in rows]


def hear(rows, minutes=0):
    """Gives every lesson its word: "word" is the teacher's, "said" what the student's own cutter says about the upload, as at work: 146 numbers that add up to 1. Kept in said.npz (about 7 minutes on the processor); after a new training of the cutter delete that file."""
    import student_core, student_cut as C
    student_core.MODELS = T.MODELS; f = HERE / "said.npz"; got = dict(np.load(f)) if f.exists() else {}; t = time.time(); files = {x["name"]: T.read(f"{x['folder']}/{x['name']}.json") for x in rows}; new = [n for n in files if n not in got]; keep = lambda: (np.savez(HERE / "said.part.npz", **got), (HERE / "said.part.npz").replace(f))
    for n, name in enumerate(new):
        im = student_core.open_picture(ROOT / files[name]["source"]); im.thumbnail((2048, 2048)); seen = C.look(im); b = C.around(seen["mask"], im.size)
        if b and max(b[2] - b[0], b[3] - b[1]) <= C.CLOSE * max(im.size): seen = C.look(im, b)      # the same as student_cut.find(), only without the fine mask
        got[name] = seen["words"].astype(np.float32)
        if n % 200 == 199: print(f"   the cutter has named {n + 1} of {len(new)} uploads", flush=True); keep()
        if minutes and time.time() - t > 60 * minutes: keep(); T.more()
    if new: keep(); student_core.let_go()
    for x in rows: x.update(word=files[x["name"]]["word"], said=got[x["name"]])


def item(r, rows, size, own):
    """All pictures of one draw() cut out and mirrored together, now and then turned or made smaller, never larger: that would show the judges soft pictures of the teacher. The original also gets other colours inside the subject.
    With a list of Often there is one more channel, and the 146 numbers of the word are in its first row: 6 times of 10 what the cutter says, otherwise the teacher's word alone."""
    words = isinstance(rows, Often); x = r.choice([rows.pick(r)] if words else rows); (im, start, hint, y), m = four(x); mine = [f for f in (Path(o) / f"{x['name']}.jpg" for o in own) if f.exists()]
    if x["i"] == 1 and mine and r.random() < .75: start = T.rgb(mine[0])     # as at work: the close-up begins with the student's own first painting
    elif x["i"] == 1 and r.random() < .3: start = cv2.GaussianBlur(start, (0, 0), r.uniform(.4, 1.6))
    h, w = m.shape; a = m[..., None].astype(np.float32) / 255; q = im.astype(np.float32); s = sure_map(x, m.shape); k = T.face_map(x, m.shape); p = paste(m, x["i"])
    if r.random() < .8: g = q.mean(2, keepdims=True); q = g + (q - g) * (0 if r.random() < .2 else r.uniform(.3, 1.6)); q = q @ (np.eye(3, dtype=np.float32) + np.random.default_rng(r.randrange(1 << 30)).normal(0, .18, (3, 3)).astype(np.float32)); im = (np.clip(q, 0, 255) * a + im * (1 - a)).astype(np.uint8)
    ys, xs = np.where(m > 127); e = x["eyes"]
    if e and r.random() < .4: cx, cy = np.mean([q[0] for q in e]), np.mean([q[1] for q in e])
    elif len(ys): i = r.randrange(len(ys)); cx, cy = (xs[i] + xs.mean()) / 2, (ys[i] + ys.mean()) / 2
    else: cx, cy = w / 2, h / 2
    zoom, turn = (r.uniform(.8, 1.), r.uniform(-10, 10)) if r.random() < .2 else (1., 0.); half = size / 2 / zoom; put = lambda c, n: n / 2 if n <= 2 * half else min(max(c + r.uniform(-.3, .3) * half, half), n - half); cx, cy = round(put(cx, w)), round(put(cy, h)); M = cv2.getRotationMatrix2D((cx, cy), turn, zoom); M[:, 2] += size // 2 - np.array([cx, cy])
    if r.random() < .5: M[0] = -M[0]; M[0, 2] += size - 1
    how = cv2.INTER_CUBIC if zoom != 1 or turn else cv2.INTER_NEAREST; go = lambda v, border=cv2.BORDER_REPLICATE, how=how: cv2.warpAffine(v, M, (size, size), flags=how, borderMode=border); flat = lambda v: go(v, cv2.BORDER_CONSTANT, cv2.INTER_LINEAR)[..., None]
    out = [*(go(v) for v in (start, hint, im)), flat(m), go(y), flat(p), flat((255 * s).astype(np.uint8)), flat((51 * k).astype(np.uint8))]
    if words: v = np.eye(len(T.THINGS), dtype=np.float32)[T.THINGS.index(x["word"])] if r.random() < .4 else x["said"]; w = np.zeros((size, size, 1), np.uint8); w[0, :len(v), 0] = (255 * v + .5).astype(np.uint8); out.append(w)
    return np.concatenate(out, -1)


def as_input(b, dev): b = b.to(dev).permute(0, 3, 1, 2).float() / 255; return b[:, :10], b[:, 10:13], b[:, 13:14], b[:, 14:15], b[:, 15:16] * 5


@torch.no_grad()
def painted(net, x, dev, start=None):
    """One whole draw(): the student's picture and the teacher's, 0..1."""
    (im, s, hint, y), m = four(x); b = torch.from_numpy(np.concatenate([s if start is None else start, hint, im, m[..., None]], -1))[None].to(dev).permute(0, 3, 1, 2).float() / 255
    with T.soft(dev): o = net(b, *([torch.from_numpy(x["said"])[None].to(dev)] if isinstance(net, Paint3) else []))
    return o.float().clamp(0, 1), torch.from_numpy(y).to(dev).permute(2, 0, 1)[None].float() / 255, b


def own_start(o, y, first, near):
    """What the close-up `near` begins with at work: the student's first painting o, enlarged; only the nose is painted afresh."""
    d = (o - y)[0].permute(1, 2, 0).cpu().numpy(); b = near["close"]; (_, start, _, _), _ = four(near); d = cv2.resize(d[b[1]:b[3], b[0]:b[2]], start.shape[1::-1], interpolation=cv2.INTER_CUBIC); k = np.zeros(d.shape[:2], np.float32)
    if near["nose"]: q = near["nose"]; cv2.ellipse(k, (round((q[0] + q[2]) / 2), round((q[1] + q[3]) / 2)), (max(1, round(.6 * (q[2] - q[0]))), max(1, round(.6 * (q[3] - q[1])))), 0, 0, 360, 1., -1); k = cv2.GaussianBlur(k, (0, 0), max(1, .06 * (q[2] - q[0])))
    return np.clip(start + 255 * d * (1 - k[..., None]), 0, 255).astype(np.uint8)


def own_starts(net, rows, dev, folder):
    first = {(x["folder"], x["name"]): x for x in rows if x["i"] == 0}; n = 0; t = time.time()
    for x in rows:
        f = first.get((x["folder"], x["name"]))
        if x["i"] == 1 and f: o, y, _ = painted(net, f, dev); T.write(folder / f"{x['name']}.jpg", Image.fromarray(own_start(o, y, f, x))); n += 1
    print(f"   {n} own first paintings in {time.time() - t:.0f} s", flush=True)


# ---------------------------------------------------------------- what counts

mean = lambda v, k: (v * k).sum() / (k.sum() * v.shape[1] / k.shape[1]).clamp(min=1)
box = lambda v, n: F.avg_pool2d(v, n, max(1, n // 2) if n % 2 == 0 else 1, 0 if n % 2 == 0 else n // 2, count_include_pad=False)
spread = lambda v, n: ((box(v * v, n) - box(v, n) ** 2).clamp(min=0) + 1e-6).sqrt()


def haze(y, r):
    """The teacher's picture, blurred by 1 to 4 pixels: what the judges must learn to call wrong."""
    s = r.uniform(.8, 4.); n = int(2.5 * s + 1); k = torch.exp(-torch.arange(-n, n + 1., device=y.device) ** 2 / 2 / s ** 2); k = k / k.sum(); return F.conv2d(F.conv2d(F.pad(y, (n,) * 4, mode="replicate"), k.view(1, 1, 1, -1).expand(3, 1, 1, -1), groups=3), k.view(1, 1, -1, 1).expand(3, 1, -1, 1), groups=3)


def pattern(v):
    """How strong a pattern of 2 or 4 pixels is, in windows of 32: the average of every fourth pixel, which is nearly 0 in fur and feathers."""
    a, b = bands(v); v = a + b; n, c, h, w = v.shape; return (v.reshape(n, c, h // 32, 8, 4, w // 32, 8, 4).mean((3, 6)).pow(2).mean((3, 5)) + 1e-7).sqrt()


def losses(o, y, fo, fy, start, im, area, sure, face, a):
    """o, y: the student's and the teacher's painting, both put into the original. fo, fy: what Sees says about them. area: the part of the picture that is new; sure: where the teacher's place is certain; face: 1 on the skin, up to 5 at the eyes."""
    k = (area > .02).float(); w = face * k; out = {}
    out["pixel"] = ((o - y).abs().mean(1, keepdim=True) * w * (.12 + .88 * sure)).sum() / w.sum().clamp(min=1)
    out["colour"] = (F.avg_pool2d(o - y, 8).abs().mean(1, keepdim=True) * F.avg_pool2d(w, 8)).sum() / F.avg_pool2d(w, 8).sum().clamp(min=1) + sum(mean(F.avg_pool2d(o - y, n).abs(), F.avg_pool2d(k, n)) for n in (16, 64)) / 2
    e = ((face - 1.5) / 2).clamp(0, 1) * k; soft = lambda v: F.avg_pool2d(v, 3, 1, 1); top = lambda v: F.max_pool2d(v, 13, 1, 6); dot = lambda v: top(soft(v[:, 2:])); dark = lambda v: top(-soft(v.mean(1, keepdim=True))); out["eyes"] = mean((o - y).abs(), e) + mean((dot(o) - dot(y)).abs() + (dark(o) - dark(y)).abs(), e)      # the light dot must be as white and the pupil as black as the teacher's, up to 6 pixels off: place by place a dot that is not quite there turns grey. In blue only the dot is bright, the skin is not
    size = lambda i: fy[i].pow(2).mean((0, 2, 3), keepdim=True).sqrt() + 1e-3; at = lambda v, f: F.adaptive_avg_pool2d(v, f.shape[2:])
    wide = lambda i: (lambda d: d if i == 6 else box(d, 3))((fo[i] - fy[i]) / size(i))      # layers 3 and 4 (8 pixels a place) are compared as averages of 24 pixels: place by place they liked haze better than lines a little off
    out["form"] = sum(mean(wide(i).abs(), at(k, fy[i]) + 2 * at(sure, fy[i])) for i in (3, 4, 6)) / 3 + sum(mean(((fo[i] - fy[i]) / size(i)).abs(), at(k * sure, fy[i]) + 1e-4) for i in (0, 1, 2)) / 3 * float(sure.max() > 0)
    lines = lambda i, n: (lambda s, c: mean((box(fo[i], n) - box(fy[i], n)).abs() / s + (spread(fo[i] / s, n) - spread(fy[i] / s, n)).abs(), c))(size(i), box(at(k * (1 - sure), fy[i]), n)); out["lines"] = sum(lines(i, n) for i, n in ((0, 16), (1, 8), (2, 8), (3, 5), (4, 5))) / 5
    small = lambda v: F.avg_pool2d(v, 4); (u1, u2), (v1, v2) = bands(small(o)), bands(small(y)); g = small(k * (1 - sure)); c = box(g, 16); out["shade"] = sum(mean(((spread(u, 16) + .006).log() - (spread(v, 16) + .006).log()).abs(), c) for u, v in ((u1, v1), (u2, v2))) / 2      # folds, feathers, arms: light and shadow of about 5 to 24 pixels must be as strong as the teacher's, in windows of 64
    p, q = bands(o), bands(y); c = box(k * (1 - sure), 32); out["fine"] = sum(mean(((spread(u, 32) + .004).log() - (spread(v, 32) + .004).log()).abs(), c) for u, v in zip(p, q)) / 2
    out["grid"] = mean(F.relu(pattern(o) - pattern(y)), F.avg_pool2d(k * (1 - sure), 32).ge(.9).float())
    n = lambda v: F.max_pool2d(v, 9, 1, 4); three = (start, im, y); hi, lo = n(torch.stack(three).amax(0)), -n(-torch.stack(three).amin(0)); out["rim"] = mean(F.relu(o - hi) + F.relu(lo - o), k)
    return out


def certain(y, x, m, n=5):
    """The teacher's patterns y taken apart, and for each size a map of how certain they are (0 to 1): the square of the correlation with the grey forms or with the original, the better of the two, in windows of 9 places. x: these two, m: the subject."""
    a, b = apart(y, m, n)[1:], apart(x, m, n)[1:]; out = []; w = [m]
    for _ in range(n - 1): w.append(F.avg_pool2d(w[-1], 2))
    for u, v, k in zip(a, b, w[1:]):
        g = u.mean(1, keepdim=True); s = lambda q: box(q, 9); e = .004 ** 2; r = s(g * v) ** 2 / ((s(g * g) + e) * (s(v * v) + e)); out.append((u, ((r.amax(1, keepdim=True) - .2) / .4).clamp(0, 1) * k, (s((u * u).mean(1, keepdim=True)) + 1e-6).sqrt(), k))
    return out


def place(o, y, x, m, free):
    """How far the student's patterns are from the teacher's where these are certain, in parts of their own strength. free: 1 where eyes and smile are not."""
    out = 0.
    for u, (v, c, s, k) in zip(apart(o, m)[1:], certain(y, x, m)): c = c * F.adaptive_avg_pool2d(free, c.shape[2:]); out = out + ((u - v).abs().mean(1, keepdim=True) / (s + .02) * c).sum() / k.sum().clamp(min=1)
    return out / 4


def strong(o, y, m, free, lean=0.):
    """Is the student's pattern of 4 to 32 pixels as strong as the teacher's, in every window of 9 places, wherever its lines are? Without this the comparison place by place only makes it paler: half a spot costs less than a spot that may be wrong. lean: how much more too weak costs than too strong (.5: three times as much)."""
    out, w = 0., m
    for u, v in zip(apart(o, m)[1:], apart(y, m)[1:]): w = F.avg_pool2d(w, 2); k = w * F.adaptive_avg_pool2d(free, w.shape[2:]); s, t = ((box((q * q).mean(1, keepdim=True), 9) + 1e-6).sqrt() for q in (u, v)); e = (s - t) / (t + .015); out = out + ((e.abs() - lean * e) * k).sum() / k.sum().clamp(min=1)
    return out / 4


ruddy = lambda v: (lambda r, g: (r - g) / (r + g + .2))(*F.avg_pool2d(v[:, :2], 3, 1, 1).chunk(2, 1))      # red against green, in parts of the brightness


def tone(o, y, k):
    """Is the picture as a whole as warm as the teacher's? His photos have a hue of 41.9, all students were at 43 and more."""
    return (((ruddy(o) - ruddy(y)) * k).sum((1, 2, 3)) / k.sum((1, 2, 3)).clamp(min=1)).abs().mean()


def tint(o, y, start, k):
    """Red and green marks: the student's red against green must stay between the lowest and the highest that the teacher or the painted start has within 8 pixels. The loss "rim" also allows the colours of the original, so its red shone through."""
    u, v = ruddy(o), torch.stack([ruddy(y), ruddy(start)]); hi, lo = F.max_pool2d(v.amax(0), 17, 1, 8), -F.max_pool2d(-v.amin(0), 17, 1, 8)
    return mean(F.relu(u - hi - .05) + F.relu(lo - .05 - u), k)      # stricter than .05 took every mark away, but the whole yellow turned to lemon; so "tone" goes with it


def wise(fo, fy, k):
    """How far the student's picture is from the teacher's in the eyes of DINOv2 (0: the same), place by place."""
    out = 0.
    for a, b in zip(fo[Sees.LAYERS:], fy[Sees.LAYERS:]): w = F.adaptive_avg_pool2d(k, a.shape[2:]); out = out + ((1 - F.cosine_similarity(a, b, 1))[:, None] * w).sum() / w.sum().clamp(min=1)
    return out / len(Sees.TAPS)


def more_losses(o, y, fo, fy, start, hint, im, m, area, sure, a):
    """What `more` also looks at. start, hint, m: the painted start, the grey forms and the mask; the others as in losses()."""
    k = (area > .02).float(); free = 1 - sure.clamp(0, 1); out = {"place": place(o, y, torch.cat([hint.mean(1, keepdim=True), im.mean(1, keepdim=True)], 1), m, free)}
    if a.tint: out["tint"], out["tone"] = tint(o, y, start * area + im * (1 - area), k), tone(o, y, k)
    if a.wise: out["wise"] = wise(fo, fy, (area > .1).float())
    out["strong"] = strong(o, y, m, free, a.lean); return out


WEIGHT = dict(pixel=1., eyes=.3, colour=1., form=.03, lines=.1, fine=.03, shade=.05, rim=8., grid=2.5)     # chosen so that sharp lines 4 pixels off cost less than haze


# ---------------------------------------------------------------- check

lum = lambda im: np.asarray(im.convert("L"), np.float32)
blur = lambda a, s: cv2.GaussianBlur(a, (0, 0), s)


def inside(q, eyes=False):
    """The subject without its edge (the edge is the same in all pictures) and, normally, without eyes and smile (they are drawn on already)."""
    m = (np.asarray(q["mask"]) > 200).astype(np.uint8); n = max(5, round(m.sum() ** .5 * .03) | 1); m = cv2.erode(m, np.ones((n, n), np.uint8)) > 0; spots = Image.new("L", q["mask"].size); d = ImageDraw.Draw(spots)
    for x, y, w in q["eyes"]: d.ellipse([x - .75 * w, y - .75 * w, x + .75 * w, y + .75 * w], fill=255)
    if q["smile"]: x, y, w = q["smile"]; d.ellipse([x - .6 * w, y - .5 * w, x + .6 * w, y + .2 * w], fill=255)
    s = np.asarray(spots) > 0; return m & ~s if not eyes else (np.asarray(q["mask"]) > 127) & s


def strength(im, k):
    """Strength of the detail by size, in grey levels: fine (up to about 2 pixels), middle (2 to 5), coarse (5 to 12), form (light and shadow, 12 and more)."""
    g = lum(im); a, b, c, d = blur(g, .8), blur(g, 2), blur(g, 5), blur(g, 12); r = lambda v: float(np.sqrt(np.mean(v[k] ** 2))); low = d[k]
    return dict(finest=r(g - a), fine=r(a - b), middle=r(b - c), coarse=r(c - d), form=float(low.std()))


def edge(im, k):
    """Sharpness that a visitor sees: the average of the strongest tenth of the slopes, in grey levels per pixel."""
    g = blur(lum(im), .7); s = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0) / 8, cv2.Sobel(g, cv2.CV_32F, 0, 1) / 8)[k]; return float(np.sort(s)[-max(1, len(s) // 10):].mean())


def colours(im, k):
    a = np.asarray(im, np.uint8); h = cv2.cvtColor(a, cv2.COLOR_RGB2HSV); s = k & (h[..., 0] > 8) & (h[..., 0] < 40) & (h[..., 1] > 60) & (h[..., 2] > 70); lab = cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)[k]
    return dict(hue=float(2 * h[..., 0][s].mean()) if s.sum() > 100 else float("nan"), light=float(lab[:, 0].mean()), chroma=float(np.hypot(lab[:, 1], lab[:, 2]).mean()), spread=float(np.hypot(lab[:, 1].std(), lab[:, 2].std())), lights=float(np.percentile(lab[:, 0], 97)), darks=float(np.percentile(lab[:, 0], 3)))


def alike(a, b, k):
    """Are the fine lines in the same places? Correlation of the detail between 1 and 5 pixels."""
    f = lambda im: (lambda g: (blur(g, .8) - blur(g, 5))[k])(lum(im)); a, b = f(a), f(b); a, b = a - a.mean(), b - b.mean(); return float((a * b).sum() / max(np.sqrt((a * a).sum() * (b * b).sum()), 1e-6))


def rims(im, q, whole):
    """Dark or bright rims and grooves: the share of a band of 6 pixels on both sides of the subject's edge where the picture is more than 12 grey levels outside the range of values that original, start and teacher have within 4 pixels."""
    three = [cv2.GaussianBlur(np.asarray(p, np.float32), (0, 0), .6) for p in (q["small"], q["start"], q["teacher"])]; n = np.ones((9, 9), np.uint8); lo = np.min([cv2.erode(p, n) for p in three], 0); hi = np.max([cv2.dilate(p, n) for p in three], 0); g = cv2.GaussianBlur(np.asarray(im, np.float32), (0, 0), .6)
    out = np.maximum(np.maximum(lo - g, g - hi), 0).max(2); w = whole.astype(np.uint8); d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)); band = (cv2.dilate(w, d) - cv2.erode(w, d)) > 0; return float((out[band] > 12).mean())


def lost(im, his, k):
    """Patterns that are gone: the share of the teacher's spots, stripes and folds of about 4, 8, 16 and 32 pixels (their energy) in windows where the student has less than half of his strength. The teacher with another seed has .24 .12 .06 .05 against himself. Only inside k, so the edge of the subject is no pattern."""
    m = k.astype(np.float32); out = []; lay = lambda g, s: (lambda n: (n(s) - n(2 * s)) * m)(lambda s: blur(g * m, s) / np.maximum(blur(m, s), 1e-3)); add = lambda v, n: cv2.boxFilter(v, -1, (n, n), normalize=False)[n // 2::n // 2, n // 2::n // 2]
    for s in (1., 2., 4., 8.): n = max(16, int(16 * s)); x, y = (add(lay(lum(p), s) ** 2, n) for p in (im, his)); ok = add(m, n) > .3 * n * n; out.append(float(y[ok & (x < .25 * y)].sum() / max(y[ok].sum(), 1e-6)))
    return out


def red(im, q, whole):
    """Red marks: the share of the painted place that is clearly redder than the teacher and the painted start are anywhere within 8 pixels."""
    c = lambda v: (lambda r, g, _: (r - g) / (r + g + .2))(*np.moveaxis(cv2.blur(np.asarray(v, np.float32) / 255, (3, 3)), -1, 0)); return float((c(im) > cv2.dilate(np.maximum(c(q["teacher"]), c(q["start"])), np.ones((17, 17), np.uint8)) + .08)[whole].mean())


def far(a, b, k): return float(np.abs(np.asarray(a, np.float32) - np.asarray(b, np.float32)).mean(2)[k].mean() / 255)


@torch.no_grad()
def check(net, rows, dev, sheet=None, most=60):
    """On held-back uploads: distance to the teacher, and how much of the teacher's sharpness is there. The close-ups begin with the student's own first painting, as at work."""
    first, got, tiles = {}, [], []; [first.setdefault(x["name"], x) for x in rows if x["i"] == 0]
    for x in rows[:most]:
        f = first.get(x["name"]); s = None
        if x["i"] == 1 and f: o, y, _ = painted(net, f, dev); s = own_start(o, y, f, x)
        o, y, b = painted(net, x, dev, s); pic = lambda v: Image.fromarray((255 * v[0].permute(1, 2, 0).cpu().numpy() + .5).astype(np.uint8)); mine, his, st, im = (pic(v) for v in (o, y, b[:, :3], b[:, 6:9])); q = dict(mask=Image.fromarray((255 * b[0, 9].cpu().numpy()).astype(np.uint8)), eyes=x["eyes"], smile=x["smile"], small=im, start=st, teacher=his); k = inside(q); whole = np.asarray(q["mask"]) > 127
        if k.sum() < 500: continue
        e = inside(q, True); u, v = strength(mine, k), strength(his, k); got.append([far(mine, his, whole), far(mine, his, e) if e.any() else np.nan, edge(mine, k) / edge(his, k), u["fine"] / v["fine"], u["middle"] / v["middle"], alike(mine, his, k), rims(mine, q, whole), colours(mine, k)["hue"], colours(mine, k)["spread"] / max(colours(his, k)["spread"], .1), *lost(mine, his, k), red(mine, q, whole), x["i"]])
        if len(tiles) < 12: tiles.append([p.resize((round(p.width * 320 / p.height), 320), Image.LANCZOS) for p in (st, mine, his)])
    if sheet and tiles:
        wide = max(sum(p.width for p in t) for t in tiles) + 10; S = Image.new("RGB", (2 * wide, 324 * ((len(tiles) + 1) // 2)), "white")
        for n, t in enumerate(tiles):
            u = n % 2 * wide
            for p in t: S.paste(p, (u, n // 2 * 324)); u += p.width
        S.save(sheet, quality=92)     # start, student, teacher
    g = np.array(got, float); say = lambda q: "none" if not len(q) else f"subject {np.nanmean(q[:, 0]):.4f} eyes {np.nanmean(q[:, 1]):.4f} | share of the teacher's edges {np.median(q[:, 2]):.2f}, fine lines {np.median(q[:, 3]):.2f}, middle {np.median(q[:, 4]):.2f}, variety of colour {np.median(q[:, 8]):.2f} | same places {q[:, 5].mean():.2f} | rims {q[:, 6].mean():.1%} | red marks {q[:, 13].mean():.2%} | hue {np.nanmean(q[:, 7]):.1f} | lost patterns of 4 to 32 pixels " + " ".join(f"{v:.2f}" for v in q[:, 9:13].mean(0))
    print("   check, whole:   ", say(g[g[:, -1] == 0]), flush=True); print("   check, close-up:", say(g[g[:, -1] == 1]), flush=True)
    for n, q in (("whole subjects", g[g[:, -1] == 0]), ("close-ups", g[g[:, -1] == 1])):      # the usual ways in which such a training goes wrong
        if len(q) < 10: continue
        bad = [t for t, w in ((f"hue {np.nanmean(q[:, 7]):.1f}, must be 41 to 45", not 41 <= np.nanmean(q[:, 7]) <= 45), (f"eyes {np.nanmean(q[:, 1]):.3f} from the teacher's, more than .09: eyes get lost", np.nanmean(q[:, 1]) > .09), (f"rims {q[:, 6].mean():.1%}, more than 2.5%", q[:, 6].mean() > .025), (f"fine lines {np.median(q[:, 3]):.2f} of the teacher's, more than 1.3: made-up texture", np.median(q[:, 3]) > 1.3), (f"lines in the same places only {q[:, 5].mean():.2f}, less than .42: the shape is not kept", q[:, 5].mean() < .42), (f"{np.nanmean(q[:, 0]):.3f} from the teacher, more than .075: wrong colours or forms", np.nanmean(q[:, 0]) > .075)) if w]
        if bad: print(f"   WARNING ({n}): " + "; ".join(bad), flush=True)


@torch.no_grad()
def by_heart(net, sees, judges, groups, dev, most=16):
    """What the judges say about whole pictures of the teacher and of the student, learned ones and held-back ones; the wise judges, if there are any, in a line of their own. If the teacher's learned pictures get much more than his held-back ones, the judges know them by heart and are of no more use."""
    out = []; first = len(judges.at) + 1
    for rows in groups:
        got = []
        for x in rows[:most]:
            o, y, b = painted(net, x, dev); im = b[:, 6:9]; p = torch.from_numpy(paste(T.grey(f"{x['folder']}/{x['name']}_{x['i']}.png"), x["i"])).to(dev)[None, None].float() / 255; k = (p > .1).float(); o, y = o * p + im * (1 - p), y * p + im * (1 - p)
            with T.soft(dev): fy, fo, fs = zip(*[v.chunk(3) for v in sees(torch.cat([y, o, b[:, :3]]))]); fs = [*fs[:Sees.LAYERS], *sees.look(im)]
            cond = torch.cat([b[:, :3], im, b[:, 9:10]], 1); said = [[float((v * q).sum() / q.sum().clamp(min=1)) for v in judges(e, f, fs, cond, k) for q in [F.adaptive_avg_pool2d(k, v.shape[2:]).ge(.15).float()]] for e, f in ((y, fy), (o, fo))]; got.append([[np.mean(v[:first]), np.mean(v[first:] or 0)] for v in said])
        out.append(np.mean(got, 0))
    if (out[0][0] - out[1][0]).max() > .8: print("   WARNING: the judges know the teacher's learned pictures by heart; more training makes it worse", flush=True)
    for i, who in enumerate(("judges", "wise judges")[:1 + (judges.more is not None)]): print(f"   the {who} say, learned: teacher {out[0][0][i]:.2f}, student {out[0][1][i]:.2f} | held back: teacher {out[1][0][i]:.2f}, student {out[1][1][i]:.2f}", flush=True)


# ---------------------------------------------------------------- training

def train(a):
    """The first training, and every part of the second one: then a.words is set, by more()."""
    W = HERE / a.name; W.mkdir(parents=True, exist_ok=True)
    if (W / "paint.pt").exists():
        print(f"trained already ({W / 'paint.pt'})")
        if not (W / "paint.onnx").exists(): export(a)      # it was stopped between the two files
        return
    dev = T.device(); rows, val, photos = paintings(); random.Random(9).shuffle(val); known_rows = random.Random(9).sample(rows, min(16, len(rows))); print(f"{len(rows)} paintings to learn from ({sum(x['folder'] == str(PAIRS) for x in rows)} of photos), {len(val)} held back, {len(photos)} held-back photos", flush=True); assert len(rows) > 5
    lessons = rows
    if a.words: t = time.time(); hear(rows + val + photos, a.minutes); much = rich(rows); a.minutes = a.minutes and max(1, a.minutes - (time.time() - t) / 60); lessons = Often(rows, much, a.rich); print(f"certain pattern: middle {np.median(much):.4f}, highest tenth {np.percentile(much, 90):.4f}", flush=True)
    torch.manual_seed(a.seed); ck = W / "paint.ckpt"; begin = T.HERE / "paint.pt" if not a.start else Path(a.start); net = Paint3(ROOT / "yolo11s.pt", help=True) if a.words else Paint2(ROOT / "yolo11s.pt"); w = torch.load(begin, map_location="cpu", weights_only=True); miss = net.load_state_dict(w.get("ema", w), strict=False); assert not miss.unexpected_keys and all(k.split(".")[0] in (("dino", "tell", "again", "change", "back", "word", "tells") if a.words else ("keep", "fine")) for k in miss.missing_keys), f"{begin} is no state to begin with here"
    net = net.to(dev); ema = copy.deepcopy(net).requires_grad_(False).eval(); sees = Sees(wise=a.wise > 0).to(dev); judges = Judges(wise=a.wise > 0).to(dev); old = [q for k, q in net.named_parameters() if k.startswith("body.")]; new = [q for k, q in net.named_parameters() if k.startswith(("keep.", "fine."))]; mid = [q for k, q in net.named_parameters() if not k.startswith(("body.", "keep.", "fine."))]
    opt = torch.optim.AdamW(net.groups(a.lr) if a.words else [{"params": old, "k": .1}, {"params": mid, "k": 1.}, {"params": new, "k": 2.}], a.lr, (.5, .99), weight_decay=1e-3); jopt = torch.optim.Adam(judges.parameters(), a.judge_lr, (.5, .99)); step, used, lam, own, known = 0, 0., 0., 0, False
    if ck.exists(): c = torch.load(ck, map_location="cpu", weights_only=True); net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"]); judges.load_state_dict(c["judges"]); jopt.load_state_dict(c["jopt"]); step, used, lam, own = c["step"], c["used"], c["lam"], c["own"]; known = True; print("goes on at step", step, flush=True); del c
    elif a.judges: miss = judges.load_state_dict(torch.load(a.judges, map_location="cpu", weights_only=True)["judges"], strict=False); assert all(k.startswith("more.") for k in miss.missing_keys + miss.unexpected_keys); known = True; print("the judges of", a.judges, "are used again", flush=True)
    t0 = saved = told = time.time(); spent = lambda: used + (time.time() - t0) / 60; first = step; keep = lambda: T.write(ck, dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), judges=judges.state_dict(), jopt=jopt.state_dict(), step=step, used=spent(), lam=float(lam), own=own))
    print(f"{sum(q.numel() for q in net.parameters()) / 1e6:.2f}M weights, judges {sum(q.numel() for q in judges.parameters()) / 1e6:.1f}M", flush=True); check(ema, val, dev, most=60 if step else 12); r = random.Random(step + 1); run = {}; size = data = None; folders = [str(W / "own"), str(HERE / "full/own" if a.words else T.HERE / "own")]; bad = 0; weight = dict(WEIGHT, rim=WEIGHT["rim"] * a.rim, place=1., strong=a.strong, wise=a.wise, tint=a.tint, tone=a.tint / 2); alone = a.alone if not a.judges else 0
    masked = lambda v, k: (v * k).sum() / k.sum().clamp(min=1); near = lambda k, v: F.adaptive_avg_pool2d(k, v.shape[2:]).clamp(0, 1).ge(.15).float()
    while step < (a.until or a.steps):
        at = step / a.steps
        if own < len(a.own) and at >= a.own[own]: own_starts(ema, rows, dev, W / "own"); own += 1
        want = a.size if at < a.large else 512
        if size != want: size = want; batch = a.batch if want < 512 else max(a.parts, a.batch // 2); data = T.stream(item, batch // a.parts, step + size + a.seed, lessons, size, folders); print(f"   now {batch} pictures of {size} pixels at a time", flush=True)
        warm = step < alone; lr = min((step - alone + 1) / a.warm, 1.) if not warm else 0.; lr *= 1. if at < a.late else .05 + .95 * (1 + math.cos(math.pi * (at - a.late) / (1 - a.late))) / 2; [g.update(lr=a.lr * lr * g["k"]) for g in opt.param_groups]
        opt.zero_grad(); jopt.zero_grad(); logs = []
        for q in range(a.parts):      # a step in parts: the same gradient with a part of the memory
            z = next(data); x, y, p, sure, face = as_input(z, dev); im = x[:, 6:9]; w = [z[:, 0, :len(T.THINGS), -1].to(dev).float() / 255] if a.words else []
            with torch.set_grad_enabled(not warm), T.soft(dev): out = net(x, *w)
            out = out.float(); s = size - 32; i, j = r.randrange(33), r.randrange(33); c = lambda v: v[:, :, i:i + s, j:j + s]; o, y, start, hint, im, m, p, sure, face = map(c, (out, y, x[:, :3], x[:, 3:6], im, x[:, 9:10], p, sure, face)); o, y = o * p + im * (1 - p), y * p + im * (1 - p); fog = haze(y, r) * p + im * (1 - p)     # another place each time: a grid cannot hide
            with torch.no_grad(), T.soft(dev): fy, fs, fz = zip(*[v.chunk(3) for v in sees(torch.cat([y, start, fog]))]); fs = [*fs[:Sees.LAYERS], *sees.look(im)]
            with torch.set_grad_enabled(not warm), T.soft(dev): fo = sees(o)
            fo, fy = [v.float() for v in fo], [v.float() for v in fy]; cond = torch.cat([start, im, m], 1); k = (p > .1).float()
            if not known: judges.measure(fy); known = True
            part = {}
            if not warm:
                part = losses(o, y, fo, fy, start, im, p, sure, face, a); part.update(more_losses(o, y, fo, fy, start, hint, im, m, p, sure, a) if a.words else {}); rec = sum(weight[n] * v for n, v in part.items()); judges.requires_grad_(False); v = judges(o, fo, fs, cond, k); adv = -sum(masked(u.clamp(max=1.5), near(k, u)) for u in v) / len(v)
                if q == 0 and (step % 8 == 0 or not lam): g, h = (torch.autograd.grad(e, out, retain_graph=True)[0].norm() for e in (rec, adv)); now = min(float(g / h.clamp(min=1e-9)), 1e4); lam = now if not lam else .9 * lam + .1 * now
                ((rec + a.pull * lam * adv) / a.parts).backward(); del rec, adv, v
            judges.requires_grad_(True); fo = [v.detach() for v in fo]; o = o.detach(); del out; V, U, Z = judges(y, fy, fs, cond, k), judges(o, fo, fs, cond, k), judges(fog, fz, fs, cond, k); each = [masked(F.relu(1 - v), near(k, v)) + .7 * masked(F.relu(1 + u), near(k, u)) + .3 * masked(F.relu(1 + z), near(k, z)) for v, u, z in zip(V, U, Z)]; judge = sum(each) / len(each)
            if a.calm: calm = sum(masked((v - w) ** 2, near(k, v)) for v, w in zip(V[:-1], judges(y, fy, fs, cond, k, .1))) / len(V); judge = judge + a.calm * calm
            (judge / a.parts).backward()
            with torch.no_grad(): said = torch.stack([torch.stack([masked(e[n], near(k, e[n])) for e in (V, U, Z)]) for n in range(len(V))]).mean(0); logs.append({**{n: v.detach() for n, v in part.items()}, "judge": torch.stack(each).mean().detach() / 2, "teacher": said[0], "student": said[1], "haze": said[2]})
            del V, U, Z, each, judge, fo, fy, fs, fz
        if not warm:
            g = torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)
            if torch.isfinite(g): opt.step(); T.follow(ema, net, a.slow * (step - alone + 1), a.mean); bad = 0
            else: bad += 1; print("a gradient that is not a number; step left out", flush=True); assert bad < 20, "20 steps in a row are not numbers: start again, it goes on from the last checkpoint"
        else: g = torch.zeros((), device=dev)
        jopt.step(); step += 1; now = {**{n: sum(v[n] for v in logs) / len(logs) for n in logs[0]}, "clip": g.detach()}; [run.__setitem__(n, v if n not in run else run[n] * .97 + v * .03) for n, v in now.items()]
        if step % 50 == 0 or step in (1, 5, alone + 1): print(f"{step} {spent():.1f} min ({step / a.steps:.0%}, {60 * (spent() - used) / (step - first):.2f} s/step{T.memory()}) " + " ".join(f"{n} {float(v):.4f}" if abs(float(v)) < .1 else f"{n} {float(v):.2f}" for n, v in run.items()) + f" lam {lam:.4f}", flush=True)
        if step % a.snap == 0: T.write(W / "steps" / f"paint_{step:05d}.pt", {k: v.cpu() for k, v in ema.state_dict().items()})
        if time.time() - told > 60 * a.every: check(ema, val, dev, W / "check.jpg"); by_heart(ema, sees, judges, (known_rows, val), dev); told = time.time()
        if time.time() - saved > 420: keep(); saved = time.time()
        if a.minutes and time.time() - t0 > 60 * a.minutes and step < (a.until or a.steps): keep(); check(ema, val, dev, W / "check.jpg"); by_heart(ema, sees, judges, (known_rows, val), dev); T.more()
    keep(); check(ema, val, dev, W / "check.jpg"); by_heart(ema, sees, judges, (known_rows, val), dev); T.write(W / "paint.pt", {k: v.detach().cpu() for k, v in ema.state_dict().items()}); export(a); photos and check(ema, photos, dev, W / "check_photos.jpg")


def more(a):
    """The second training: train() four times with the options of MORE, each part begun with the average network and the judges of the one before. --from N: begin with part N, and with the state --start and the judges --judges. --limit N: only N steps of each part, for a test."""
    name, begun, minutes, install = a.name, time.time(), a.minutes, a.install; old = HERE / name / f"{a.first - 1}/paint.ckpt"; start, judges = Path(a.start or (HERE / "full/mix.pt" if a.first == 1 else old)), Path(a.judges or (HERE / "full/paint.ckpt" if a.first == 1 else old)); a.install = False
    for n in range(a.first, max(MORE) + 1):
        vars(a).update(MORE[n]); a.name, a.start, a.judges = f"{name}/{n}", str(start), str(judges); W = HERE / a.name; a.until = min(a.until or a.steps, a.limit or a.steps)
        if not (W / "paint.pt").exists():
            for f in (start, judges): assert f.exists(), f"{f} is missing: run train and mix first, or give --start and --judges"
            if minutes: a.minutes = minutes - (time.time() - begun) / 60; a.minutes < 1 and T.more()      # --minutes is for all parts together
            print(f"part {n}: {a.until} steps of a plan of {a.steps}, begun with {start}", flush=True); train(a)
        start = judges = W / "paint.ckpt"
    a.install = install; export(a)


def export(a):
    """Of Paint3 only the parts that are used at work go into the file; what helped it to learn stays behind."""
    from student_export import export as save
    W = HERE / a.name; f = Path(a.file) if a.file else W / ("paint.ckpt" if a.last or not (W / "paint.pt").exists() else "paint.pt"); w = torch.load(f, map_location="cpu", weights_only=True, mmap=True); w = w.get("ema", w); words = "word.0.weight" in w; net = (Paint3 if words else Paint2)(ROOT / "yolo11s.pt"); net.load_state_dict({k: v for k, v in w.items() if k in net.state_dict()} if words else w); to = f.with_suffix(".onnx") if a.file else W / "paint.onnx"; to = to if not a.bits else to.with_name(f"{to.stem}_{a.bits}.onnx")
    save(PaintOut(net.eval()), (torch.rand(1, 10, 512, 512), torch.rand(1, len(T.THINGS)))[:1 + words], to, inputs=("x", "words")[:1 + words], free={"x": {2: "h", 3: "w"}}, bits=a.bits or 8)
    if a.install: shutil.copyfile(to, T.MODELS / "paint.onnx"); print(T.MODELS / "paint.onnx", "is written", flush=True)


def mix(a):
    """The average of the weights at several steps of one training."""
    W = HERE / a.name; w = {}
    for n in a.at:
        for k, v in torch.load(W / "steps" / f"paint_{n:05d}.pt", map_location="cpu", weights_only=True).items(): w[k] = w.get(k, 0) + v.float() / len(a.at) if v.is_floating_point() else v
    T.write(W / "mix.pt", w); a.file = W / "mix.pt"; export(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("part", choices=["photos", "train", "mix", "more", "export"]); p.add_argument("--name", help="the folder of a training: full, or for `more` more, if not given; `more` makes NAME/1 to NAME/4 in it"); p.add_argument("--minutes", type=float, default=0); p.add_argument("--steps", type=int, default=9000, help="of `train`. `more` takes this, --lr, --pull, --mean, --own and --every from MORE, whatever is given here"); p.add_argument("--start", help="weights to begin with (normally the first painter; for `more` full/mix.pt)"); p.add_argument("--judges", help="a checkpoint whose judges are used again"); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--size", type=int, default=384); p.add_argument("--batch", type=int, default=6); p.add_argument("--parts", type=int, default=2, help="a step is done in so many parts, for less memory"); p.add_argument("--large", type=float, default=2., help="from this part of the training on: pictures of 512 pixels, half as many"); p.add_argument("--lr", type=float, default=2e-4); p.add_argument("--judge-lr", type=float, default=3e-4); p.add_argument("--pull", type=float, default=1., help="pull of the judges, in parts of the pull of all other losses"); p.add_argument("--alone", type=int, default=150, help="steps in which only the judges learn"); p.add_argument("--calm", type=float, default=0.); p.add_argument("--clip", type=float, default=1.); p.add_argument("--mean", type=float, default=.998, help="how slowly the average network follows")
    p.add_argument("--own", type=float, nargs="*", default=[.25, .5, .75], help="when the student paints its own first pictures again, in parts of the training"); p.add_argument("--snap", type=int, default=1000, help="every so many steps the network is also kept in NAME/steps, 40 MB each (`more`: 160)"); p.add_argument("--file", help="export: another file than NAME/paint.pt, for example NAME/steps/paint_04000.pt; the .onnx is written beside it"); p.add_argument("--every", type=float, default=10, help="minutes between two checks"); p.add_argument("--last", action="store_true"); p.add_argument("--bits", type=int, default=0)
    p.add_argument("--at", type=int, nargs="*", default=[4000, 6000, 8000, 9000], help="mix: these steps"); p.add_argument("--install", action="store_true", help="export, mix, more: copy the file to model/student/paint.onnx (or NAIWA_STUDENT)"); p.add_argument("--limit", type=int, default=0, help="photos: only so many; more: only so many steps in each part; for a test"); p.add_argument("--from", type=int, default=1, dest="first", choices=MORE, help="more: begin with this part")
    p.set_defaults(words=False, warm=200, late=.7, rich=0., strong=0., lean=0., wise=0., rim=1., tint=0., slow=1, until=0)      # as the first training was done; for `more` see MORE
    a = p.parse_args(); a.name = a.name or ("more" if a.part == "more" else "full"); globals()[a.part](a)
