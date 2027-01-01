"""Prepares everything the transform student learns from, trains the first painter, and compares teacher and student. The finder is trained by train_student_cut.py, the painter by train_student_paint.py.

usage, in this order:
  train_student_transform.py uploads            draws photo-like uploads with Stable Diffusion 2.1: pigs, people, cars, teapots ... (75 minutes)
  train_student_transform.py teach              the teacher (transform.py) transforms them and real pictures. Its inputs, results and marks are kept (225 minutes)
  train_student_transform.py lessons            masks, eyes and names of the 奶蛙 pictures and others, for the finder (25 minutes at most)
  train_student_cut.py ...                      the finder: writes cut.onnx
  train_student_transform.py paint              the first painter, still hazy: paint.pt in the folder below, which train_student_paint.py begins with (--steps 13000). It is not installed
  train_student_paint.py ...                    the painter: writes paint.onnx
  train_student_transform.py teach --test       the teacher's results for the test uploads (best of 3, as published)
  train_student_transform.py score              teacher and student (the files in model/student) side by side on the test uploads. Uses no GPU
  train_student_transform.py status             what is there already

With --minutes N a step saves everything after N minutes and ends with exit code 75, "more to do": the same command goes on. A finished step ends with 0, also when it is started again; to train the first painter again: forget-paint.
--budget N changes the minutes of a whole step. Everything is kept in runs/student/transform (or NAIWA_TRANSFORM); the finished files are in model/student (or NAIWA_STUDENT). The test uploads (test.json) are never used for learning.
"""
import argparse, copy, json, math, os, random, sys, time, zlib
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1"); os.environ.setdefault("YOLO_OFFLINE", "1")
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from student_cut import CARS, SORT, SORTS, THINGS
from student_transform import prepare

ROOT = Path(__file__).resolve().parent.parent; HERE = Path(os.environ.get("NAIWA_TRANSFORM", ROOT / "runs" / "student" / "transform")); SD = ROOT / "runs" / "restore" / "sd21"; OLD = ROOT / "runs" / "transform"
UPLOADS, MASKS, PAIRS, LESSONS, TEST, MODELS = HERE / "uploads", HERE / "masks", HERE / "pairs", HERE / "lessons", HERE / "test", Path(os.environ.get("NAIWA_STUDENT", ROOT / "model" / "student"))
WORKERS = int(os.environ.get("NAIWA_WORKERS", 4))


def device(): return os.environ.get("NAIWA_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
def more(): print("time is over, everything is kept; the same command goes on", flush=True); raise SystemExit(75)
def read(f): return json.loads(Path(f).read_text())


def write(f, x):
    """Never leaves half a file behind."""
    f = Path(f); f.parent.mkdir(parents=True, exist_ok=True); t = f.with_name(f.name + ".part")
    if isinstance(x, (dict, list)) and f.suffix == ".json": t.write_text(json.dumps(x, ensure_ascii=False, default=lambda v: v.item()))
    elif isinstance(x, Image.Image): x.save(t, "JPEG" if f.suffix == ".jpg" else "PNG", **({"quality": 97, "subsampling": 0} if f.suffix == ".jpg" else {"compress_level": 3}))
    else: torch.save(x, t)
    t.replace(f)


# ---------------------------------------------------------------- which pictures

TOYS = ["astronaut", "teddy bear", "doll", "toy robot", "snowman", "statue"]
BIG = {"sofa", "bed", "tree", "cloud", "rock", "house", "tower", "airplane", "boat", "bicycle", "motorcycle", "rocket", "fire hydrant", "piano", "umbrella", "balloon"}     # not on a table
COLORS = "red, blue, green, white, black, silver, pink, orange, purple, brown, yellow, striped, wooden, shiny".split(", ")


def describe(n, kind=None):
    """The words for upload n: (what, prompt, words to avoid, width, height, seed)."""
    r = random.Random(f"upload {n}"); p = r.random(); kind = kind or ("animal" if p < .56 else "person" if p < .70 else "toy" if p < .75 else "car" if p < .82 else "thing"); beasts = [w for w in THINGS[:THINGS.index("man")]]; things = [w for w in THINGS[THINGS.index("apple"):] if w not in CARS]
    drawn = r.random() < .2; light = r.choice(["natural light", "natural light", "golden evening light", "overcast sky", "soft window light", "studio light", "bright sun with hard shadows", "at night with flash"]); size = r.choice(["whole body", "whole body", "whole body", "side view", "side view, whole body", "front view", "from above", "close-up of the head", "seen from the front, whole body"])
    outside = ["on grass", "on a farm", "in the snow", "on a beach", "in a forest", "on a dirt road", "in a garden", "in front of mountains", "in a city street", "in the mud", "on rocks"]; inside = ["in a living room", "on a wooden floor", "on a plain white background", "on a plain grey background", "on a sofa", "in a kitchen", "on a carpet"]
    if kind == "animal":
        w = "pig" if r.random() < .2 else r.choice(beasts); swims = w in ("manatee", "seal", "walrus", "whale", "dolphin", "shark", "fish", "octopus", "crab", "turtle", "otter"); look = r.choice(["", "", "", "young ", "old ", "fluffy " if not swims else "", "white ", "black ", "brown ", "spotted ", "fat ", "pink " if w == "pig" else ""])
        pose = r.choice(["standing", "standing", "standing", "walking", "sitting", "lying down", "running", "looking at the camera", "looking to the left", "looking to the right", "eating", "with open mouth", "jumping"]); place = r.choice(["underwater", "in the sea", "on a beach", "in an aquarium"] if swims else outside * 2 + inside); text = f"one {look}{w} {pose} {place}, {size}"
    elif kind == "person":
        w = r.choice(["man", "woman", "child", "man", "woman", "baby"]); job = r.choice([w] * 5 + ["chef", "doctor", "farmer", "firefighter", "football player", "police officer", "old man", "old woman", "student", "singer", "waiter", "nurse", "king", "ninja"]) if w != "baby" else "baby"; wear = r.choice(["a red jacket", "a blue shirt and jeans", "a white shirt", "a green sweater", "a black suit", "a yellow raincoat", "a striped sweater and trousers", "a long coat", "a sports uniform", "a warm winter coat and a scarf", "a flowered dress" if w == "woman" else "a hoodie"])
        face = r.choice(["smiling", "friendly", "serious", "laughing", "surprised", "calm"]); text = f"{r.choice(['portrait of', 'half body portrait of', 'full length portrait of', 'full length portrait of', ''])} one {job} with a {face} face looking at the camera, wearing {wear}, {r.choice(['standing', 'standing', 'walking', 'sitting on a chair', 'with crossed arms', 'waving', 'holding a cup', 'running'])} {r.choice(outside[:9] + inside)}, head and hair visible".strip()
    elif kind == "toy": w = r.choice(TOYS); text = f"one {w} {r.choice(['standing', 'sitting', 'lying'])} {r.choice(outside + inside)}, whole body"
    elif kind == "car": w = r.choice(sorted(CARS) + ["car", "car"]); text = f"one {r.choice(['', 'old ', 'modern ', 'small '])}{r.choice(COLORS[:11])} {w} {r.choice(['parked on a street', 'on a country road', 'in front of a house', 'in the desert', 'in a city', 'on a plain white background', 'in the snow', 'at a station' if w == 'train' else 'in a car park'])}, {r.choice(['side view', 'side view', 'front view', 'seen from the front left', 'three-quarter view'])}"
    else: w = r.choice(things); text = f"one {r.choice([c + ' ' for c in COLORS] + [''] * 14)}{w} {r.choice(outside[:9] if w in BIG else ['on a wooden table', 'on a wooden table', 'on a white table', 'on a plain grey background', 'on a plain white background', 'on the floor', 'in a room', 'on grass', 'on a shelf', 'by a window'])}, {r.choice(['', 'seen from the front, ', 'close-up, ', 'seen from slightly above, '])}whole object in the picture"
    if drawn: style = r.choice(["3D cartoon render of", "children's book drawing of", "watercolor painting of", "flat colour cartoon of", "anime drawing of", "oil painting of", "plush toy of", "clay figure of"]); prompt, avoid = f"{style} {text}", "blurry, cropped, text, frame, collage, many, two, deformed"
    else: prompt, avoid = f"photo of {text}, sharp, {light}", "drawing, cartoon, blurry, cropped, text, frame, collage, many, two, deformed"
    w_, h_ = r.choice([(512, 512)] * 4 + [(448, 576)] * 5 if kind == "person" else [(512, 512)] * 4 + [(576, 448)] * 3 + [(448, 576)] * 2 + [(640, 384)]); return w, prompt, avoid + {"person": ", nude, headless, head out of frame", "animal": ", head out of frame"}.get(kind, ""), w_, h_, 1000 + n


def small_view(f): a = np.asarray(ImageOps.exif_transpose(Image.open(f)).convert("L").resize((24, 24), Image.BOX), np.float32); a = a - a.mean(); return (a / max(float(np.linalg.norm(a)), 1e-6)).ravel()


def lists():
    """test.json: the test uploads, fixed once. real.json: the real pictures that may be learned from."""
    if not (HERE / "test.json").exists():
        docs = sorted(str(f.relative_to(ROOT)) for d in ("new", "real", "fresh", "check") for f in (OLD / d).glob("*.png")); used = np.stack([small_view(f) for f in (OLD / "inputs").glob("*.png")]); zoo = read(ROOT / "dataset_animals/meta.json"); r = random.Random(3); names = sorted(k for k, v in zoo.items() if v["split"] == "test" and v["kind"] == "animal_only"); r.shuffle(names); real, seen = [], set()
        for k in names:  # one of each animal, none that the teacher's settings were chosen on
            f = ROOT / "dataset_animals/images/test" / k
            if len(real) < 15 and zoo[k]["animal"] not in seen and (used @ small_view(f)).max() < .95: real.append(str(f.relative_to(ROOT))); seen.add(zoo[k]["animal"])
        write(HERE / "test.json", {"docs": docs, "real": real, "made": [f"t{i:03d}" for i in range(30)]})
    if not (HERE / "real.json").exists():
        T = read(HERE / "test.json"); used = np.stack([small_view(f) for f in [*(OLD / "inputs").glob("*.png"), *(ROOT / p for p in T["real"] + T["docs"])]]); zoo = read(ROOT / "dataset_animals/meta.json"); meta = read(ROOT / "dataset_v15/meta.json"); r = random.Random(4); groups, out = set(), []
        for f in sorted((ROOT / "dataset_animals/images/train").glob("*.jpg")):
            if zoo[f.name]["split"] == "train" and (used @ small_view(f)).max() < .93: out.append(str(f.relative_to(ROOT)))
        rest = [k for k, v in meta.items() if v["kind"] == "other" and v["split"] == "train" and v["src"] != "commons"]; r.shuffle(rest); more = []
        for k in rest:
            f = ROOT / "dataset_v15/images/train" / k
            if meta[k]["group"] in groups or min(Image.open(f).size) < 200 or (used @ small_view(f)).max() > .93: continue
            groups.add(meta[k]["group"]); more.append(str(f.relative_to(ROOT)))
        write(HERE / "real.json", {"animals": out, "others": more})
    return read(HERE / "test.json"), read(HERE / "real.json")


MADE_TEST = ["animal"] * 15 + ["person"] * 5 + ["car"] * 3 + ["thing"] * 6 + ["toy"]     # what the 30 new test uploads show


def memory():
    """The memory of the GPU that this program holds; what is not in use goes back first."""
    if device() != "mps": return ""
    m = torch.mps.driver_allocated_memory() / 1e9; torch.mps.empty_cache(); return f", {m:.1f} GB"


BUDGET = {"uploads": 75, "teach": 225, "lessons": 25}     # minutes in all, over all pieces; how much gets done in them depends on who else uses the GPU


class Clock:
    """Keeps the time of a step, also over many starts. Ends one piece after --minutes (exit code 75: more to do) and the whole step after --budget (0: that is enough)."""
    def __init__(self, a, name, total):
        self.name, self.file, self.total, self.n, self.t = name, HERE / "minutes.json", total, 0, time.time(); self.used = self.kept().get(name, 0.); self.piece = a.minutes or 1e9; self.budget = BUDGET.get(name, 0) if a.budget is None else a.budget

    def kept(self): return read(self.file) if self.file.exists() else {}
    def now(self): return (time.time() - self.t) / 60

    def check(self):
        """Call it between two pictures."""
        if self.budget and self.used + self.now() > self.budget: self.keep(); print(f"the {self.budget:.0f} minutes for `{self.name}` are used; that is enough (--budget gives it more)", flush=True); raise SystemExit(0)
        if self.now() > self.piece: self.keep(); more()

    def keep(self): write(self.file, {**self.kept(), self.name: round(self.used + self.now(), 2)})

    def tick(self, text="", every=20):
        self.n += 1; m = memory(); s = 60 * self.now()
        if self.n == 1: self.begun = s     # loading takes long, and only once
        if self.n % 5 == 0: self.keep()
        if self.n % every == 0 or self.n in (1, 5): print(f"{self.n} of {self.total}, {s / 60:.0f} min, {(s - self.begun) / max(1, self.n - 1):.1f} s each{m}{text}", flush=True)


# ---------------------------------------------------------------- uploads

@torch.no_grad()
def uploads(a):
    from restore import to_image
    from transform_nets import load_unet, load_vae
    from transformers import CLIPTextModel, CLIPTokenizer
    lists(); jobs = [(TEST / "uploads" / f"t{i:03d}.jpg", describe(900000 + i, k)) for i, k in enumerate(MADE_TEST)] + [(UPLOADS / f"m{n:04d}.jpg", describe(n)) for n in range(a.count)]; jobs = [j for j in jobs if not j[0].exists()]; print(len(jobs), "uploads to draw", flush=True)
    if not jobs: return
    clock = Clock(a, "uploads", len(jobs)); clock.check()
    dev, kind = device(), torch.float16; tok, text = CLIPTokenizer.from_pretrained(f"{SD}/tokenizer"), CLIPTextModel.from_pretrained(f"{SD}/text_encoder", variant="fp16", torch_dtype=kind).to(dev).eval(); says = sorted({s for _, d in jobs for s in d[1:3]}); said = {}
    for i in range(0, len(says), 16): said.update(zip(says[i:i + 16], text(tok(says[i:i + 16], max_length=77, padding="max_length", truncation=True, return_tensors="pt").input_ids.to(dev))[0].cpu()))
    del text; torch.mps.empty_cache() if dev == "mps" else None
    net, vae = load_unet(SD).to(dev, kind).eval(), load_vae(SD, dev, torch.bfloat16); abar = torch.cumprod(1 - torch.linspace(.00085 ** .5, .012 ** .5, 1000, dtype=torch.float64) ** 2, 0); A = lambda i: float(abar[i])
    for f, (what, prompt, avoid, w, h, seed) in jobs:
        ts = torch.linspace(985, 0, a.sd_steps + 1).round().long()[:-1]; z = torch.randn(1, 4, h // 8, w // 8, generator=torch.Generator().manual_seed(seed)).to(dev); old = None; both = torch.stack([said[avoid], said[prompt]]).to(dev, kind)
        for n, i in enumerate(ts):  # DPM-Solver++ (2M); the words to avoid are only used in the first part, which saves a quarter of the time
            s, al = (1 - A(i)) ** .5, A(i) ** .5
            if n < .6 * len(ts): lo, hi = net(torch.cat([z, z]).to(kind), torch.full((2,), int(i), device=dev), both).float().chunk(2); e = lo + 6.5 * (hi - lo)
            else: e = net(z.to(kind), torch.full((1,), int(i), device=dev), both[1:]).float()
            x0 = (z - s * e) / al
            if n + 1 == len(ts): z = x0; break
            j = ts[n + 1]; s2, al2 = (1 - A(j)) ** .5, A(j) ** .5; lam, lam2 = math.log(al / s), math.log(al2 / s2); hh = lam2 - lam; d = x0 if old is None else x0 + (x0 - old[0]) * hh / (2 * (lam - old[1])); z = s2 / s * z - al2 * (math.exp(-hh) - 1) * d; old = (x0, lam)
        im = to_image(vae.to_picture(z.to(torch.bfloat16)).float().cpu() / 2 + .5)
        if np.asarray(im).std() < 4: print("empty picture:", prompt, flush=True)     # would be a number that is not a number
        write(f, im); clock.tick(f" | {prompt[:70]}")
        clock.check()
    clock.keep()


# ---------------------------------------------------------------- the teacher at work

def teacher():
    """transform.Transform that keeps what it saw and did. The word lists are read once and kept, so that the large language parts leave the memory."""
    import transform
    from transform_data import Finder
    assert transform.THINGS == THINGS

    class Watch(Finder):
        seen = glass = None

        def eyes(self, im, mask, *k): self.seen = super().eyes(im, mask, *k); self.asked = True; return self.seen

        def __call__(self, im, *text):
            got = super().__call__(im, *text)
            if text and "windshield" in text[0]: self.glass = [(s, b) for _, s, b in got]
            return got

    class Teacher(transform.Transform):
        def guess(self, im, mask): self.mac = mask; self.all = self.looks(im, mask); return THINGS[int(np.argmax(self.all))]

        def draw(self, im, mask, at, what="", **k):
            out = super().draw(im, mask, at, what, **k); painted, hint, m = prepare(im, mask, at, k.get("nose"), k.get("start"))
            off = np.abs(np.asarray(painted, int) - np.asarray(self.painted, int)); near = [off[max(0, int(y - .5 * w)):int(y + .5 * w) + 1, max(0, int(x - .5 * w)):int(x + .5 * w) + 1] for x, y, w in at[0]] or [off]; assert max(q.max(initial=0) for q in near) <= 8 and off.mean() < 12, "student_transform.prepare differs from the teacher"     # not 0 everywhere: the teacher makes the whole picture a little softer when it paints the eyes
            self.steps.append((dict(eyes=at[0], smile=at[1], nose=k.get("nose"), seed=k.get("seed", 0), kept=kept(out, at[0])), (im, painted, hint, out), m)); return out

    t = Teacher(); store = HERE / "words.pt"; says = [", ".join(s for s in [f"naiwa {w}".strip(), "bright yellow skin, cream belly", transform.FACES["smile"], "sharp 3D render"] if s) for w in ["", *THINGS]] + [transform.AVOID]
    if store.exists(): t.said = {k: v.to(t.dev, t.kind) for k, v in torch.load(store, weights_only=True).items()}
    if any(s not in t.said for s in says):
        for s in says: t.words(s)
        write(store, {k: v.half().cpu() for k, v in t.said.items()}); del t.text, t.tok
    t.looks(Image.new("RGB", (64, 64)), Image.new("L", (64, 64), 255)); t.seer.text_model = torch.nn.Identity(); t.finder = Watch(t.dev)
    from ultralytics import YOLO
    t.judge = YOLO(ROOT / "model/naiwa.pt"); t.module = transform
    if t.dev == "mps": torch.mps.empty_cache()
    return t


def marks(t, g):
    """The teacher's own checks of a result."""
    from transform import face_fault, same_forms, stray_green
    seen = t.judge(g, verbose=False, conf=.01)[0].boxes; return dict(sure=round(float(seen.conf[0]) if len(seen) else 0., 3), still=round(t.still(g), 3), same=round(same_forms(t.small, g, t.mask, t.at[0]), 3), fault=face_fault(g, t.mask), stray=round(stray_green(g, t.mask, t.at[0]), 3))


def points(m): return m["still"] + .4 * m["sure"] - m["fault"] - m["stray"]     # as in transform.main


def lesson(im, mask, words, finder, box, small, asked):
    """What the finder learns from a picture; all places in parts of the picture."""
    w, h = im.size; kx, ky = (box[2] - box[0]) / small[0], (box[3] - box[1]) / small[1]; at = lambda x, y: ((x * kx + box[0]) / w, (y * ky + box[1]) / h); area = lambda b: [round(v, 5) for v in (*at(b[0], b[1]), *at(b[2], b[3]))]
    eyes = [[*(round(v, 5) for v in at(x, y)), round(s * kx / w, 5), round(s * ky / h, 5)] for x, y, s in (finder.seen or [])] if asked else []
    return dict(size=[w, h], box=[round(v / n, 5) for v, n in zip(box, (w, h, w, h))], words=[round(v, 4) for v in words], asked=bool(asked), eyes=eyes, head=area(finder.head) if asked and finder.head else None, nose=area(finder.nose) if asked and finder.nose else None, glass=None)


FAILED = HERE / "failed.json"


def skipping(work, name, *more):
    """One picture that cannot be worked on must not end hours of work: it is written down and left out from then on. Ten in a row mean that something else is wrong."""
    try: got = work(name, *more); skipping.row = 0; return got
    except Exception as e:
        print(f"{name} failed: {type(e).__name__}: {e}", flush=True); skipping.row = getattr(skipping, "row", 0) + 1
        if skipping.row >= 10: raise
        write(FAILED, {**(read(FAILED) if FAILED.exists() else {}), name: f"{type(e).__name__}: {e}"})


def teach(a):
    """Each upload once through the teacher. Keeps for every draw() one long picture (original, start, hint, result), its mask, and a json with places and marks."""
    from transform_data import find_masks
    T, R = lists(); out = TEST / "teacher" if a.test else PAIRS; tries = a.tries or (3 if a.test else 1)
    if a.test: todo = [(("d_" if p in T["docs"] else "r_") + Path(p).parent.name + "_" + Path(p).stem, ROOT / p) for p in T["docs"] + T["real"]] + [(n, TEST / "uploads" / f"{n}.jpg") for n in T["made"]]
    else:
        todo = [(Path(p).stem, ROOT / p) for p in R["animals"] + R["others"][:a.others]] + [(f.stem, f) for f in sorted(UPLOADS.glob("m*.jpg"))]; random.Random(5).shuffle(todo)
    lost = read(FAILED) if FAILED.exists() else {}; missing = [str(f) for _, f in todo if not f.exists()]; todo = [(n, f) for n, f in todo if f.exists() and not (out / f"{n}.json").exists() and n not in lost]; print(len(todo), "uploads to transform", f"({len(missing)} not drawn yet: run `uploads` first)" if missing else "", flush=True)
    if not todo: return
    clock = Clock(a, "teach test" if a.test else "teach", len(todo)); clock.check(); t = teacher(); clean = HERE / "clean"; bad = 0

    def one(name, f):
        c, m = clean / f"{name}.jpg", MASKS / f"{name}.png"; t.module.find_masks = lambda files, folder, boxes=None: [m]; t.steps = []; t.finder.asked = False; t.finder.seen = t.finder.glass = None; t0 = time.time(); best = None
        for g in t.draws(c, tries, 0):
            now = marks(t, g)
            if best is None or points(now) > points(best[1]): best = g, now, t.steps[-1]
        g, first, step = best; final = t.closer(g); last = marks(t, final) if final is not g else first; steps = [step] + ([t.steps[-1]] if final is not g else []); w, h = t.im.size; box = t.box
        row = dict(name=name, source=str(f.relative_to(ROOT)), word=t.kind_of, sort=SORTS[SORT[THINGS.index(t.kind_of)]], none=not m.exists(), first=first, last=last, at=t.at, seconds=round(time.time() - t0, 1), **lesson(t.im, t.mac, t.all, t.finder, box, t.small.size, t.finder.asked), draws=[s[0] for s in steps])
        if t.finder.glass is not None: q = (np.asarray(t.mask) > 127).sum(); kx, ky = (box[2] - box[0]) / t.small.width, (box[3] - box[1]) / t.small.height; row["glass"] = [[round(v, 5) for v in ((b[0] * kx + box[0]) / w, (b[1] * ky + box[1]) / h, (b[2] * kx + box[0]) / w, (b[3] * ky + box[1]) / h)] for s, b in t.finder.glass if s > .25 and (b[2] - b[0]) * (b[3] - b[1]) < .4 * q]
        if len(steps) > 1: from student_transform import close_up; row["close"] = close_up(t.head, t.small.size)
        for i, (_, four, mask) in enumerate(steps):
            strip = Image.new("RGB", (4 * four[0].width, four[0].height)); [strip.paste(p, (j * four[0].width, 0)) for j, p in enumerate(four)]; write(out / f"{name}_{i}.jpg", strip); write(out / f"{name}_{i}.png", mask)
        write(out / f"{name}_all.jpg", t.whole(final)) if a.test else None; write(out / f"{name}.json", row); return row

    for n, (name, f) in enumerate(todo):
        clock.check()
        if n % 40 == 0:  # the Mac finds the subjects of 40 pictures at once
            chunk = []
            for k, g in todo[n:n + 40]:
                c = clean / f"{k}.jpg"
                if not c.exists(): im = ImageOps.exif_transpose(Image.open(g)).convert("RGB"); im.thumbnail((2048, 2048)); write(c, im)
                chunk.append(c)
            find_masks(chunk, MASKS)
        row = skipping(one, name, f)
        if row: bad += not good(row); clock.tick(f" | {name} {row['word']}: {row['last']} | {bad} not good")
    clock.keep()
    if a.test and missing: raise SystemExit("some test uploads are not drawn yet: run `uploads` first, then this again")


def kept(result, eyes):
    """Has the teacher left every marked eye where it was? Sometimes it paints one over, or moves it: learning from that gives half-faded eyes."""
    g = np.asarray(result.convert("RGB")).max(2)
    for x, y, w in eyes:
        q = g[max(0, round(y - .16 * w)):round(y + .16 * w) + 1, max(0, round(x - .16 * w)):round(x + .16 * w) + 1]
        if q.size and np.median(q) > 90: return False
    return True


def good(row, i=None):
    """Is this result worth learning from? i: 0 = the whole subject, 1 = the head close up."""
    ok = lambda m: (m["same"] >= .3 or row["sort"] == "person") and m["stray"] <= .12 and m["sure"] >= .04 and m["fault"] == (0 if row["at"][0] else .4)     # .4: no eyes, as asked. Eyes that nobody asked for cannot be learned. A person's new head is so smooth that `same` says nothing
    return not row["none"] and (ok(row["first"]) if i == 0 else ok(row["last"])) and all(d["kept"] for d in (row["draws"] if i is None else row["draws"][i:i + 1]))


# ---------------------------------------------------------------- lessons for the finder

def lessons(a):
    """奶蛙 pictures and others (never test): the Mac's masks with and without a box, Grounding DINO's eyes, SigLIP's words."""
    from transform import Transform
    from transform_data import find_masks
    meta = read(ROOT / "dataset_v15/meta.json"); T, R = lists(); mine = {Path(p).stem for p in R["others"][:a.others]}; zoo = read(ROOT / "dataset_animals/meta.json"); todo = []
    for k, v in meta.items():
        if v["split"] in ("train", "val") and v["kind"] != "synth" and v["src"] != "commons" and Path(k).stem not in mine: todo.append((v["split"], ROOT / "dataset_v15" / "images" / v["split"] / k, ROOT / "dataset_v15" / "labels" / v["split"] / (Path(k).stem + ".txt")))
    used = np.stack([small_view(ROOT / p) for p in T["docs"] + T["real"]]); zoos = [ROOT / "dataset_animals/images/val" / k for k, v in zoo.items() if v["split"] == "val" and v["kind"] == "animal_only"]; todo += [("val", f, None) for f in zoos if (used @ small_view(f)).max() < .93]     # three of them are test uploads
    random.Random(7).shuffle(todo); todo.sort(key=lambda e: e[0] != "val" and not (e[2] and e[2].exists() and e[2].read_text().strip())); lost = read(FAILED) if FAILED.exists() else {}; todo = [e for e in todo if not (LESSONS / f"{e[1].stem}.json").exists() and e[1].stem not in lost]; print(len(todo), "lessons to prepare", flush=True)
    if not todo: return
    clock = Clock(a, "lessons", len(todo)); clock.check(); dev = device(); t = Transform.__new__(Transform); t.dev = dev; t.looks(Image.new("RGB", (64, 64)), Image.new("L", (64, 64), 255)); t.seer.text_model = torch.nn.Identity(); find = t.find()

    def one(name, i, s, c, m):
        im = Image.open(c).convert("RGB"); w, h = im.size; mask = Image.open(m).convert("L").resize(im.size) if m.exists() else Image.new("L", im.size, 255); b = mask.point(lambda v: 255 * (v > 127)).getbbox() or (0, 0, w, h); p = int(.12 * max(b[2] - b[0], b[3] - b[1])); box = (max(0, b[0] - p), max(0, b[1] - p), min(w, b[2] + p), min(h, b[3] + p))
        words = t.looks(im, mask); small = Transform.fit(t, im.crop(box)); sort = SORTS[SORT[int(np.argmax(words))]]; asked = sort in ("animal", "person"); find.seen = find.eyes(small, mask.crop(box).resize(small.size, Image.LANCZOS)) if asked else None
        row = dict(name=name, split=s, none=not m.exists(), word=THINGS[int(np.argmax(words))], sort=sort, **lesson(im, mask, words, find, box, small.size, asked), boxed=[[boxes[i][j], j] for j in (0, 1) if i in inbox[j] and inbox[j][i].exists()]); write(LESSONS / f"{name}.json", row); return row

    for n in range(0, len(todo), 40):
        part = todo[n:n + 40]; files = []
        for s, f, l in part:
            c = LESSONS / f"{f.stem}.jpg"; im = ImageOps.exif_transpose(Image.open(f)).convert("RGB"); im.thumbnail((1024, 1024), Image.LANCZOS); write(c, im); files.append(c)
        masks = find_masks(files, LESSONS / "masks"); boxes = []
        for (s, f, l), c in zip(part, files):
            rows = [[float(v) for v in q.split()[1:5]] for q in l.read_text().splitlines()] if l and l.exists() else []; boxes.append([[max(0., x - w / 2), max(0., y - h / 2), min(1., x + w / 2), min(1., y + h / 2)] for x, y, w, h in rows if w * h > .01][:2])
        inbox = [[], []]
        for j in (0, 1):
            have = [i for i, b in enumerate(boxes) if len(b) > j]; made = find_masks([files[i] for i in have], LESSONS / f"masks{j}", [boxes[i][j] for i in have]) if have else []; inbox[j] = dict(zip(have, made))
        for i, ((s, f, l), c, m) in enumerate(zip(part, files, masks)):
            row = skipping(one, f.stem, i, s, c, m)
            if row: clock.tick(f" | {f.stem} {row['word']}", 100)
        clock.keep()
        if n + 40 < len(todo): clock.check()


# ---------------------------------------------------------------- training: what all networks share

def held(name): return zlib.crc32(name.encode()) % 20 == 0     # these uploads are only looked at to see how the training goes


def rgb(f): x = cv2.imread(str(f), cv2.IMREAD_COLOR); assert x is not None, f"cannot read {f}"; return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)
def grey(f): return cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, item, *args): self.item, self.args = item, args

    def __iter__(self):
        torch.set_num_threads(1); cv2.setNumThreads(1); r = random.Random(torch.initial_seed())
        while True:
            try: got = self.item(r, *self.args)
            except Exception as e: print("skipped a picture:", type(e).__name__, e, flush=True); continue
            yield got


def stream(item, batch, seed, *args): torch.manual_seed(seed); return iter(torch.utils.data.DataLoader(Stream(item, *args), batch, num_workers=WORKERS, prefetch_factor=3 if WORKERS else None, persistent_workers=WORKERS > 0))


class Pace:
    """How far the training is, 0 to 1: by steps, or by minutes if --budget is given, so that it ends in time however busy the computer is. over() is for one piece of it (--minutes)."""
    def __init__(self, a, steps, used=0., step=0): self.piece, self.budget, self.steps, self.used, self.t, self.step, self.first = a.minutes, a.budget, steps, used, time.time(), step, step

    def spent(self): return self.used + (time.time() - self.t) / 60
    def at(self): return min(1., self.spent() / self.budget if self.budget else self.step / self.steps)
    def over(self): return bool(self.piece) and time.time() - self.t > 60 * self.piece and self.at() < 1
    def lr(self, top, warm=300): return top * min((self.step + 1) / warm, 1) * (.02 + .98 * (1 + math.cos(math.pi * self.at())) / 2)
    def speed(self): return (time.time() - self.t) / max(1, self.step - self.first)


def finished(a, name):
    """Trained already? Then there is nothing to do."""
    if not (HERE / f"{name}.pt").exists(): return False
    print(f"{name} is trained already ({HERE / name}.pt); `forget-{name}` puts that away and begins again", flush=True)
    return True


def forget(name):
    for f in (HERE / f"{name}.pt", HERE / f"{name}.ckpt"):
        if f.exists(): f.replace(f.with_name(f.name + ".old")); print(f.name, "is now", f.name + ".old")


def forget_paint(a): forget("paint")


@torch.no_grad()
def follow(ema, net, i, most=.999):
    k = 1 - min(most, i / (i + 50))
    for p, q in zip(ema.parameters(), net.parameters()): p.lerp_(q, k)
    for p, q in zip(ema.buffers(), net.buffers()): p.copy_(q)


def finite(x, state):
    """False for a step to leave out: its loss, or the size of its gradient, is not a number. Stops the training when many in a row are like that."""
    if torch.isfinite(x): return True
    state["bad"] = state.get("bad", 0) + 1; print("a loss or gradient that is not a number; step left out", flush=True)
    if state["bad"] > 20: raise SystemExit("20 steps in a row are not numbers. Start again: it goes on from the last checkpoint. If it happens again, use a lower --lr.")
    return False


def soft(dev): return torch.autocast(dev, dtype=torch.bfloat16, enabled=dev != "cpu" and not os.environ.get("NAIWA_FULL"))


def overlap(a, b): return float((a & b).sum() / max(1, (a | b).sum()))


# ---------------------------------------------------------------- the first painter

def paint_rows():
    rows = [read(f) for f in sorted(PAIRS.glob("*.json"))]; out = [dict(name=x["name"], i=i, sort=x["sort"], close=x.get("close"), **d) for x in rows for i, d in enumerate(x["draws"]) if good(x, i)]; return [x for x in out if not held(x["name"])], [x for x in out if held(x["name"])]


def four(x):
    """Original, start, hint, result and mask of one draw()."""
    s = rgb(PAIRS / f"{x['name']}_{x['i']}.jpg"); w = s.shape[1] // 4; return [s[:, j * w:(j + 1) * w] for j in range(4)], grey(PAIRS / f"{x['name']}_{x['i']}.png")


def face_map(x, shape):
    """Where mistakes count more: eyes, mouth, nose. 1 elsewhere."""
    w = np.ones(shape, np.float32); dot = lambda u, v, a, b, k: cv2.ellipse(w, (round(u), round(v)), (max(1, round(a)), max(1, round(b))), 0, 0, 360, k, -1); e = x["eyes"]
    if e: u, v, d = (float(np.mean([q[i] for q in e])) for i in range(3)); far = max([math.hypot(q[0] - u, q[1] - v) for q in e]); dot(u, v + .9 * d, far + 1.4 * d, 2.2 * d, 2.)     # the face
    if x["nose"]: a, b, c, d = x["nose"]; dot((a + c) / 2, (b + d) / 2 + .3 * (d - b), .8 * (c - a), 1.1 * (d - b), 3.)      # with the mouth below
    if x["smile"]: dot(x["smile"][0], x["smile"][1] - .15 * x["smile"][2], .65 * x["smile"][2], .35 * x["smile"][2], 5.)
    for u, v, d in e: dot(u, v, .75 * d, .75 * d, 5.)
    return w


def paint_item(r, rows, size):
    """All pictures of one draw() moved, turned and flipped together. The original also gets other colours inside the subject: the teacher does not look at them."""
    x = r.choice(rows); (im, start, hint, y), m = four(x); own = HERE / "own" / f"{x['name']}.jpg"
    if x["i"] == 1 and own.exists() and r.random() < .6: start = rgb(own)     # the student's own first painting instead of the teacher's
    elif x["i"] == 1 and r.random() < .3: start = cv2.GaussianBlur(start, (0, 0), r.uniform(.4, 1.6))
    h, w = m.shape; a = m[..., None].astype(np.float32) / 255; q = im.astype(np.float32)
    if r.random() < .8: g = q.mean(2, keepdims=True); q = g + (q - g) * (0 if r.random() < .2 else r.uniform(.3, 1.6)); q = q @ (np.eye(3, dtype=np.float32) + np.random.default_rng(r.randrange(1 << 30)).normal(0, .18, (3, 3)).astype(np.float32)); im = (np.clip(q, 0, 255) * a + im * (1 - a)).astype(np.uint8)
    ys, xs = np.where(m > 127); e = x["eyes"]
    if e and r.random() < .5: cx, cy = np.mean([q[0] for q in e]), np.mean([q[1] for q in e])
    elif len(ys): i = r.randrange(len(ys)); cx, cy = (xs[i] + xs.mean()) / 2, (ys[i] + ys.mean()) / 2
    else: cx, cy = w / 2, h / 2
    zoom, turn = (r.uniform(.85, 1.25), r.uniform(-12, 12) * (r.random() < .6)) if r.random() < .5 else (1., 0.); half = size / 2 / zoom; put = lambda c, n: n / 2 if n <= 2 * half else min(max(c + r.uniform(-.25, .25) * half, half), n - half); cx, cy = round(put(cx, w)), round(put(cy, h)); M = cv2.getRotationMatrix2D((cx, cy), turn, zoom); M[:, 2] += size // 2 - np.array([cx, cy])
    if r.random() < .5: M[0] = -M[0]; M[0, 2] += size - 1
    how = cv2.INTER_CUBIC if zoom != 1 or turn else cv2.INTER_NEAREST; go = lambda v, border=cv2.BORDER_REPLICATE, how=how: cv2.warpAffine(v, M, (size, size), flags=how, borderMode=border); k = face_map(x, m.shape); inside = cv2.dilate(m, np.ones((17, 17), np.uint8)).astype(np.float32) / 255
    weight = go(np.where(inside > .02, k * inside, 0) + .05, cv2.BORDER_CONSTANT, cv2.INTER_LINEAR); return np.concatenate([*(go(v) for v in (start, hint, im)), go(m, cv2.BORDER_CONSTANT, cv2.INTER_LINEAR)[..., None], go(y)], -1), weight


def as_input(b, dev): b = b.to(dev).permute(0, 3, 1, 2).float() / 255; return b[:, :10], b[:, 10:]


@torch.no_grad()
def paint_all(net, x, dev, start=None):
    """One whole draw() by the student: result and the teacher's, 0..1."""
    (im, s, hint, y), m = four(x); b = torch.from_numpy(np.concatenate([s if start is None else start, hint, im, m[..., None], y], -1))[None]; i, y = as_input(b, dev)
    with soft(dev): o = net(i)
    return o.float().clamp(0, 1), y, i


@torch.no_grad()
def paint_score(net, look, val, dev, sheet=None):
    """On whole uploads that were not learned: how far from the teacher in the subject and around the eyes. In brackets the same for the painted start."""
    s = []; tiles = []
    for n, x in enumerate(val[:48]):
        o, y, i = paint_all(net, x, dev); k = i[:, 9:10]; f = torch.from_numpy(face_map(x, k.shape[2:])).to(dev)[None, None]; f = (f > 4).float() * k; at = lambda p, w: ((p - y).abs().mean(1, keepdim=True) * w).sum() / w.sum().clamp(min=1); mix = lambda p: p * k + y * (1 - k); s.append(torch.stack([at(o, k), at(i[:, :3], k), at(o, f), at(i[:, :3], f), look(mix(o), mix(y)), look(mix(i[:, :3]), mix(y))]).cpu())
        if n < 24: tiles.append(torch.cat([F.interpolate(p, (192, 192), mode="area")[0] for p in (i[:, 6:9], i[:, :3], o, y)], 2))
    if sheet and tiles: tiles += [torch.zeros_like(tiles[0])] * (-len(tiles) % 2); Image.fromarray((torch.cat([torch.cat(tiles[i:i + 2], 2) for i in range(0, len(tiles), 2)], 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)).save(sheet, quality=90)     # original, start, student, teacher
    v = torch.stack(s).mean(0).tolist() if s else [0] * 6; return f"subject {v[0]:.4f} ({v[1]:.4f}) eyes {v[2]:.4f} ({v[3]:.4f}) look {v[4]:.3f} ({v[5]:.3f})"


@torch.no_grad()
def own_starts(net, rows, dev):
    """At work the close-up begins with the student's own first painting, not with the teacher's. So the student paints all uploads once in the middle of the training, and learns from those too."""
    first = {x["name"]: x for x in rows if x["i"] == 0}; n = 0; t = time.time()
    for x in rows:
        if x["i"] != 1 or x["name"] not in first: continue
        o, y, _ = paint_all(net, first[x["name"]], dev); d = (o - y)[0].permute(1, 2, 0).cpu().numpy(); b = x["close"]; (_, start, _, _), _ = four(x); d = cv2.resize(d[b[1]:b[3], b[0]:b[2]], start.shape[1::-1], interpolation=cv2.INTER_CUBIC); k = np.zeros(d.shape[:2], np.float32)
        if x["nose"]: q = x["nose"]; cv2.ellipse(k, (round((q[0] + q[2]) / 2), round((q[1] + q[3]) / 2)), (max(1, round(.6 * (q[2] - q[0]))), max(1, round(.6 * (q[3] - q[1])))), 0, 0, 360, 1., -1); k = cv2.GaussianBlur(k, (0, 0), max(1, .06 * (q[2] - q[0])))
        write(HERE / "own" / f"{x['name']}.jpg", Image.fromarray(np.clip(start + 255 * d * (1 - k[..., None]), 0, 255).astype(np.uint8))); n += 1
    print(f"   {n} own first paintings in {time.time() - t:.0f} s", flush=True)


def paint(a):
    if finished(a, "paint"): return
    from student_transform_nets import Judge, Paint
    from train_restore import Look
    dev = device(); train, val = paint_rows(); steps = a.steps or 13000; lr = a.lr or 5e-4; random.Random(9).shuffle(val); print(f"{len(train)} paintings to learn from, {len(val)} to check", flush=True); assert len(train) > 5, "run teach first"
    torch.manual_seed(0); net, judge, look = Paint(ROOT / "yolo11s.pt").to(dev), Judge().to(dev), Look(str(ROOT / "yolo11m.pt")).to(dev); ema = copy.deepcopy(net).requires_grad_(False).eval(); old = [q for k, q in net.named_parameters() if k.startswith("body.")]; new = [q for k, q in net.named_parameters() if not k.startswith("body.")]; opt, jopt = torch.optim.AdamW([{"params": old, "k": .2}, {"params": new, "k": 1.}], lr, (.9, .99), weight_decay=1e-3), torch.optim.Adam(judge.parameters(), 2e-4, (.5, .99)); ck = HERE / "paint.ckpt"; pace = Pace(a, steps); state = {}; own = 0
    if ck.exists(): c = torch.load(ck, map_location="cpu", weights_only=True); net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"]); judge.load_state_dict(c["judge"]); jopt.load_state_dict(c["jopt"]); pace = Pace(a, steps, c["used"], c["step"]); own = c["own"]; state["met"] = c.get("met", 0); print("goes on at step", c["step"], flush=True); del c
    keep = lambda: write(ck, dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), judge=judge.state_dict(), jopt=jopt.state_dict(), step=pace.step, used=pace.spent(), own=own, met=state.get("met", 0))); print(f"{sum(q.numel() for q in net.parameters()) / 1e6:.1f}M weights | start {paint_score(ema, look, val, dev)}", flush=True)
    size = data = run = None; told = saved = time.time(); bce = F.binary_cross_entropy_with_logits; masked = lambda v, k: (v * k).sum() / k.sum().clamp(min=1)
    while pace.at() < 1:
        want = a.size if pace.at() < .6 or a.size < 256 else 512
        if own < 2 and pace.at() > (.35, .7)[own]: own_starts(ema, train, dev); own += 1
        if size != want: size, batch = want, a.batch or (6 if want < 512 else 3); data = stream(paint_item, batch, pace.step + size, train, size); print(f"   now {batch} pictures of {size} pixels at a time", flush=True)
        [g.update(lr=pace.lr(lr) * g["k"]) for g in opt.param_groups]; b, w = next(data); x, y = as_input(b, dev); w = w.to(dev)[:, None]; k = (F.max_pool2d(x[:, 9:10], 9, 1, 4) > .02).float()
        with soft(dev): out = net(x)
        out = out.float(); mix = out * k + y * (1 - k); pix = ((out - y).abs().mean(1, keepdim=True) * w).sum() / w.sum().clamp(min=1); seen = look(mix, y); avg = sum(F.l1_loss(F.avg_pool2d(mix, n), F.avg_pool2d(y, n)) for n in (16, 64)) / 2; real = fake = torch.zeros((), device=dev); near = F.max_pool2d(k, 8, 8)
        late = pace.at() > a.judge_from
        if late: judge.requires_grad_(False); v = judge(mix, x[:, [0, 1, 2, 3, 4, 5, 9]]).float(); real = masked(bce(v, torch.ones_like(v), reduction="none"), near)
        loss = pix + a.look * seen + avg + (a.judge * real if late and state.get("met", 0) > 150 else 0)
        if not finite(loss, state): opt.zero_grad(); pace.step += 1; continue
        opt.zero_grad(); loss.backward()
        if not finite(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.), state): opt.zero_grad(); pace.step += 1; continue
        state["bad"] = 0; opt.step(); pace.step += 1; follow(ema, net, pace.step)
        if late: judge.requires_grad_(True); c = x[:, [0, 1, 2, 3, 4, 5, 9]]; v, u = judge(y, c).float(), judge(mix.detach(), c).float(); fake = masked(F.relu(1 - v) + F.relu(1 + u), near) / 2; jopt.zero_grad(); fake.backward(); jopt.step(); state["met"] = state.get("met", 0) + 1     # it learns alone for the first 150 steps
        now = torch.stack([pix, seen, avg, real, fake]).detach(); run = now if run is None else run * .98 + now * .02
        if pace.step % 50 == 0 or pace.step <= 3: v = run.tolist(); print(f"{pace.step} {pace.spent():.1f} min ({pace.at():.0%}, {pace.speed():.2f} s/step{memory()}) pixel {v[0]:.4f} look {v[1]:.3f} colour {v[2]:.4f} judge {v[3]:.2f} {v[4]:.2f}", flush=True)
        if time.time() - told > 600 or pace.at() >= 1: print("   check:", paint_score(ema, look, val, dev, HERE / "paint_check.jpg"), flush=True); told = time.time()
        if time.time() - saved > 420: keep(); saved = time.time()
        if pace.over(): keep(); more()
    keep(); write(HERE / "paint.pt", {k: v.cpu() for k, v in ema.state_dict().items()}); print(HERE / "paint.pt", "is written; now: train_student_paint.py", flush=True)


# ---------------------------------------------------------------- teacher and student side by side

def skin_hue(im, mask):
    """The average hue of the yellow skin in degrees; it should be about 42."""
    h = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2HSV); k = (np.asarray(mask.resize(im.size)) > 200) & (h[..., 0] > 8) & (h[..., 0] < 40) & (h[..., 1] > 60) & (h[..., 2] > 70); return float(2 * h[..., 0][k].mean()) if k.sum() > 100 else float("nan")


def score(a):
    """Both results are cut out and measured in the same place with the same rules. Uses only the processor."""
    from transform import face_fault, same_forms, stray_green
    from ultralytics import YOLO
    import student_core
    from student_transform import Transform
    student_core.MODELS = MODELS; look, t, rows = YOLO(ROOT / "model/naiwa.pt"), Transform(), sorted((TEST / "teacher").glob("*.json"), key=lambda f: (f.name[0] != "d", f.name)); out = TEST / "student"; out.mkdir(parents=True, exist_ok=True); rows = rows[:a.limit or None]; assert rows, "run teach --test first"; got, sheet = [], []; student_core.net("cut"), student_core.net("paint"); begun = time.time(); stamp = [int((MODELS / f"{n}.onnx").stat().st_mtime) for n in ("cut", "paint")]

    def measure(im, x, small, mask, eyes):
        w, h = im.size; q = im.crop([round(v * n) for v, n in zip(x["box"], (w, h, w, h))]).resize(small.size, Image.LANCZOS); b = look(q, verbose=False, conf=.01, device="cpu")[0].boxes
        return dict(sure=float(b.conf[0]) if len(b) else 0., same=same_forms(small, q, mask, eyes), fault=face_fault(q, mask), stray=stray_green(q, mask, eyes), hue=skin_hue(q, mask))

    def one(n, f, x):
        up, theirs = Image.open(HERE / "clean" / f"{x['name']}.jpg").convert("RGB"), Image.open(f.with_name(f"{x['name']}_all.jpg")).convert("RGB"); strip = Image.open(f.with_name(f"{x['name']}_0.jpg")).convert("RGB"); w, h = strip.width // 4, strip.height; small, mask = strip.crop((0, 0, w, h)), Image.open(f.with_name(f"{x['name']}_0.png")).convert("L"); W, H = up.size
        s = time.time(); mine = t(up); s = time.time() - s; write(out / f"{x['name']}.jpg", mine); bx = [v * k for v, k in zip(x["box"], (W, H, W, H))]; to = lambda e: (((e[0] / t.small.width * (t.box[2] - t.box[0]) + t.box[0]) - bx[0]) * w / (bx[2] - bx[0]), ((e[1] / t.small.height * (t.box[3] - t.box[1]) + t.box[1]) - bx[1]) * h / (bx[3] - bx[1]), e[2] / t.small.width * (t.box[2] - t.box[0]) * w / (bx[2] - bx[0])); eyes = [to(e) for e in t.at[0]]; true = [tuple(e) for e in x["at"][0]]
        mac = MASKS / f"{x['name']}.png"; m, _ = find_mask(up); far = [min((math.hypot(p[0] - q[0], p[1] - q[1]) / q[2] for p in eyes), default=9.) for q in true]
        q = dict(models=stamp, name=x["name"], sort=x["sort"], mine=t.sort, word=t.word, seconds=s, mask=overlap(m > .5, grey(mac) > 127) if mac.exists() else None, eyes=[len(true), len(eyes), sum(d < .6 for d in far)], far=[d for d in far if d < .6], teacher=measure(theirs, x, small, mask, true), student=measure(mine, x, small, mask, eyes)); print(f"{n + 1} of {len(rows)} {x['name']}: {t.word} {t.sort} {s:.1f} s, mask {q['mask'] or 0:.2f}, sure {q['teacher']['sure']:.2f} {q['student']['sure']:.2f}", flush=True); write(out / f"{x['name']}.json", q); return q
    for n, f in enumerate(rows):
        x = read(f); have = out / f.name; have = read(have) if have.exists() else {}; have = have if have.get("models") == stamp else one(n, f, x); got.append(have); up, theirs, mine = (Image.open(p).convert("RGB") for p in (HERE / "clean" / f"{x['name']}.jpg", f.with_name(f"{x['name']}_all.jpg"), out / f"{x['name']}.jpg"))
        if a.minutes and time.time() - begun > 60 * a.minutes and n + 1 < len(rows): more()
        row = Image.new("RGB", (3 * 300 + 8, 304), "white"); [(p := q.copy()).thumbnail((300, 300)) or row.paste(p, (j * 304, 0)) for j, q in enumerate((up, theirs, mine))]; sheet.append(row)
    write(HERE / "score.json", got)
    for k in range(0, len(sheet), 24): part = sheet[k:k + 24]; S = Image.new("RGB", (2 * 920, (len(part) + 1) // 2 * 304), "white"); [S.paste(q, (i % 2 * 920, i // 2 * 304)) for i, q in enumerate(part)]; S.save(HERE / f"score_{k // 24}.jpg", quality=88)     # upload, teacher, student
    mean = lambda v: float(np.nanmean(v)) if len(v) else float("nan"); line = lambda name, who, q: print(f"{name:9} {who:8} detector {mean([g[who]['sure'] for g in q]):.2f}, at least 75% sure {mean([g[who]['sure'] >= .75 for g in q]):.0%} | same forms {mean([g[who]['same'] for g in q]):.2f} | one face {mean([g[who]['fault'] == 0 for g in q]):.0%} | wrong green {mean([g[who]['stray'] for g in q]):.3f} | hue {mean([g[who]['hue'] for g in q]):.1f}")
    for name, q in [("all", got)] + [(s, [g for g in got if g["sort"] == s]) for s in SORTS]:
        if q: line(name, "teacher", q); line(name, "student", q)
    e = np.array([g["eyes"] for g in got if g["sort"] in SORTS[:2]]).reshape(-1, 3); print(f"mask overlap with the Mac {mean([g['mask'] for g in got if g['mask'] is not None]):.3f} | same sort {mean([g['sort'] == g['mine'] for g in got]):.0%} | eyes of animals and people: teacher {e[:, 0].sum()}, student {e[:, 1].sum()}, same place {e[:, 2].sum()}, {mean(sum([g['far'] for g in got], [])):.2f} of their width away | {np.median([g['seconds'] for g in got]):.1f} s each with {student_core.THREADS} cores")
    e = []
    for f in rows[:30]:      # the painter alone: it gets exactly what the teacher got, and the word of the cutter as at work. Without the rule that comes after it in student_transform.draw()
        name = read(f)["name"]; s = rgb(f.with_name(f"{name}_0.jpg")); w = s.shape[1] // 4; im, start, hint, y = (s[:, j * w:(j + 1) * w] for j in range(4)); m = grey(f.with_name(f"{name}_0.png")); words = find_mask(Image.open(HERE / "clean" / f"{name}.jpg").convert("RGB"))[1]["words"]
        i, y = as_input(torch.from_numpy(np.concatenate([start, hint, im, m[..., None], y], -1))[None], "cpu"); o = torch.from_numpy(student_core.run("paint", i.numpy(), words[None].astype(np.float32))[0]); k = i[:, 9:]; e.append([float(((p - y).abs().mean(1, keepdim=True) * k).sum() / k.sum()) for p in (o, i[:, :3])])
    print("the painter alone, distance from the teacher in the subject: {:.4f} (painted start: {:.4f})".format(*np.mean(e, 0)))
    if a.limit != 1: score_cut(a)


def find_mask(im):
    import student_cut
    return student_cut.find(im)


def score_cut(a, most=120):
    """The finder on the 奶蛙 test pictures with the box that a person drew, against the Mac: what the 3D model needs."""
    from transform_data import find_masks
    meta = read(ROOT / "dataset_v15/meta.json"); names = sorted(k for k, v in meta.items() if v["split"] == "test" and v["kind"].startswith("naiwa"))[:most]; D = ROOT / "dataset_v15"; files, boxes = [], []
    for k in names: rows = [[float(v) for v in q.split()[1:5]] for q in (D / "labels/test" / (Path(k).stem + ".txt")).read_text().splitlines()]; x, y, w, h = max(rows, key=lambda q: q[2] * q[3]); files.append(D / "images/test" / k); boxes.append([max(0., x - w / 2), max(0., y - h / 2), min(1., x + w / 2), min(1., y + h / 2)])
    e, z = [], []
    for f, b, m in zip(files, boxes, find_masks(files, TEST / "masks", boxes)):
        im = Image.open(f).convert("RGB"); q = find_box(im, b)
        if m.exists(): g = grey(m); g = cv2.resize(g, im.size) if g.shape != im.size[::-1] else g; e.append(overlap(q > .5, g > 127))
        else: z.append(float((q > .5).mean()))
    print(f"奶蛙 test pictures with a box: overlap with the Mac {np.mean(e):.3f}, middle {np.median(e):.3f}, below .8: {np.mean(np.array(e) < .8):.0%} of {len(e)}; the Mac found nothing in {len(z)} others")


def find_box(im, b):
    import student_cut
    return student_cut.find(im, b)[0]


def status(a):
    rows = [read(f) for f in PAIRS.glob("*.json")]; print(len(list(UPLOADS.glob("*.jpg"))), "uploads drawn,", len(rows), "transformed,", sum(good(r, 0) for r in rows), "good whole and", sum(good(r, 1) and len(r["draws"]) > 1 for r in rows), "good close-ups,", len(list(LESSONS.glob("*.json"))), "lessons for the finder,", len(list((TEST / "teacher").glob("*.json"))), "test uploads transformed")
    for s in SORTS: q = [r for r in rows if r["sort"] == s]; q and print(f"  {s}: {len(q)}, good {sum(good(r, 0) for r in q)}, average {({k: round(float(np.mean([r['first'][k] for r in q])), 2) for k in q[0]['first']})}, {np.mean([r['seconds'] for r in q]):.1f} s each")
    f = HERE / "paint.pt"; f.exists() and print("the first painter is trained:", f, time.strftime("%d %b %H:%M", time.localtime(f.stat().st_mtime)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("part", choices=["uploads", "teach", "lessons", "paint", "score", "status", "forget-paint"]); p.add_argument("--minutes", type=float, default=0, help="stop after this time with exit code 75; the same command goes on"); p.add_argument("--budget", type=float, default=None, help=f"minutes for the whole step, over all pieces. Normally {BUDGET}; paint goes by --steps if this is not given"); p.add_argument("--count", type=int, default=700, help="uploads to draw")
    p.add_argument("--sd-steps", type=int, default=16); p.add_argument("--others", type=int, default=150, help="how many meme pictures without 奶蛙 the teacher transforms"); p.add_argument("--test", action="store_true"); p.add_argument("--tries", type=int, default=0)
    p.add_argument("--steps", type=int, default=0); p.add_argument("--batch", type=int, default=0); p.add_argument("--lr", type=float, default=0); p.add_argument("--size", type=int, default=384, help="pixels of a painting lesson in the first 60%% of the training"); p.add_argument("--look", type=float, default=.12); p.add_argument("--judge", type=float, default=.012); p.add_argument("--judge-from", type=float, default=.55); p.add_argument("--limit", type=int, default=0, help="score only so many uploads")
    a = p.parse_args(); globals()[a.part.replace("-", "_")](a)
