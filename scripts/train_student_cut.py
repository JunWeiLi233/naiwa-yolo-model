"""Trains the network that finds the subject of a picture: model/student/cut.onnx. It begins with DINOv2-small and YOLO11s (Cut2 in student_transform_nets.py) and copies the masks of Apple's program, the eyes, noses and heads of Grounding DINO and the words of SigLIP 2.

usage, in this order, after `train_student_transform.py uploads`, `teach` and `lessons`, whose pictures are lessons here too:
  train_student_cut.py paint [--count 800] [--minutes 30]    more uploads of the hard kind, drawn by Stable Diffusion: small in the picture, on a branch, in a hand, beside a person or another animal, in a busy place (GPU, about 5 s each)
  train_student_cut.py marks [--minutes 30]                  masks (Apple, no GPU), eyes, noses, heads and words (GPU, about .6 s each) for them and for the pictures that were drawn for the `look` student
  train_student_cut.py cut --name full --steps 10000 --keep 5 [--minutes 30]        the training (GPU, about .8 s a step). The installed file was made like this
  train_student_cut.py finish --name full [--install]        chooses the limits of eyes, noses and heads on the checking pictures, writes NAME/model/cut.onnx, and tells how good it is by kind. With --install the file is copied to model/student too. Uses no GPU
  train_student_cut.py status | train_student_cut.py sheet OUT.jpg       what is there; some lessons as the network sees them

With --minutes N a step saves everything after N minutes and ends with exit code 75, "more to do": the same command goes on. A finished step ends with 0, also when it is started again.
Everything is kept in runs/student/transform_cut2 (or NAIWA_CUT); the lessons of train_student_transform.py (runs/student/transform or NAIWA_TRANSFORM) are only read.
The real photos of runs/student/photos (about 800 to learn from, 101 only for checking) are lessons too; NAIWA_PHOTOS=0 leaves them out. The lists are made again whenever anything in the photos or the marks has changed.
people.json in the folder is written by hand: which photos really show people, which only half, and which are right only with a box.
Only pictures of the split train are learned from, no group with a val or test picture, no near-copy of one (the lists of the detector and the look student, and one more look here).
"""
import argparse, copy, difflib, json, math, os, random, re, shutil, sys, time, urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import student_cut, student_core
import train_student_transform as T
from student_cut import SIDE, SORT, SORTS, THINGS
from train_student_transform import Pace, device, finite, follow, grey, held, memory, more, overlap, read, rgb, small_view, soft, stream, write

ROOT = T.ROOT; W = Path(os.environ.get("NAIWA_CUT", ROOT / "runs/student/transform_cut2")); FIRST = T.HERE      # FIRST: the lessons of train_student_transform.py, only read
HARD, MORE, LOOK, PHOTOS = W / "uploads", W / "lessons", ROOT / "runs/student/look", ROOT / "runs/student/photos"
SHARE = dict(photo=.34, hard=.18, made=.15, naiwa=.08, dragon=.03, other=.14, dream=.08)       # how often a lesson comes from each kind of picture. Real photos (about 900) are what visitors upload: each comes about one and a half times as often as a painted upload
PASTE = dict(photo=.5, hard=.2, made=.35, naiwa=.12, dragon=.12, other=.3, dream=0.)          # how often the subject is put into another picture


# ---------------------------------------------------------------- more uploads of the hard kind

def hard(n, kind=None):
    """The words for hard upload n, as train_student_transform.describe gives them: (what, prompt, words to avoid, width, height, seed)."""
    r = random.Random(f"hard upload {n}"); p = r.random(); beasts = THINGS[:THINGS.index("man")]; pets = "dog dog cat cat rabbit hamster chicken parrot horse cow goat pig sheep turtle duck snake".split(); people = ["a man", "a woman", "a child", "a girl", "a boy", "an old man", "an old woman", "a farmer"]; things = [w for w in THINGS[THINGS.index("apple"):] if w not in T.CARS and w not in ("letter", "number", "cloud", "rock", "tree")]
    low = "frog toad lizard snake turtle salamander crab snail butterfly bee mouse chick bird owl hedgehog squirrel duck".split(); swims = "manatee seal walrus whale dolphin shark fish octopus crab turtle otter crocodile duck swan hippopotamus".split(); perch = "bird parrot owl eagle frog lizard snake squirrel monkey koala sloth butterfly cat chicken".split(); light = r.choice(["natural light", "natural light", "natural light", "overcast sky", "bright sun with hard shadows", "at night with flash", "backlight", "evening light"]); outside = ["on a meadow", "in a forest", "in the snow", "on a beach", "on a dirt road", "in the mountains", "on a farm", "in high grass", "in a river", "between rocks", "in a city street", "in a zoo"]
    if p < .14: w = r.choice(beasts); text = f"one small {w} far away in a wide landscape {r.choice(outside)}, seen from a distance, the {w} is small in the picture"
    elif p < .26: w = r.choice(perch); text = f"one {w} sitting on a {r.choice(['thick branch', 'thin branch with leaves', 'tree trunk', 'wooden fence', 'wire', 'stone wall', 'bush with flowers'])}, {r.choice(['side view', 'close-up', 'from below', 'whole body'])}"
    elif p < .38: w = r.choice(low); text = f"one {w} hidden between {r.choice(['dry leaves', 'high grass', 'green leaves', 'stones', 'moss and roots', 'flowers', 'sand and shells'])}, {r.choice(['close-up', 'from above', 'macro', 'whole body'])}, busy background"
    elif p < .46: w = r.choice(["frog", "turtle", "chick", "hamster", "mouse", "lizard", "bird", "rabbit", "hedgehog", "crab", "fish", "snake", "duck"]); text = f"a hand holding a small {w}, close-up"; kind = "hand"
    elif p < .57: w = r.choice(pets); text = f"{r.choice(people)} {r.choice(['sitting beside', 'kneeling beside', 'standing behind', 'hugging', 'holding', 'walking with', 'feeding'])} a {w} {r.choice(outside + ['in a living room', 'in a garden'])}"; kind = "both"
    elif p < .65: w = r.choice(beasts); text = f"{r.choice(['two', 'two', 'three', 'a group of', 'a mother and a baby'])} {w}{'s' if w not in ('sheep', 'fish', 'mouse', 'goose') else ''} {r.choice(outside)}"
    elif p < .71: w = r.choice(swims); text = f"one {w} swimming in {r.choice(['the sea with waves', 'green water', 'a pond with plants', 'clear blue water', 'a river', 'an aquarium'])}, {r.choice(['half under water', 'from above', 'side view', 'only the head above the water'])}"
    elif p < .76: w = r.choice(beasts); text = f"the face of a {w} filling the whole picture, very close"
    elif p < .86: w = r.choice(things); text = f"one {r.choice([c + ' ' for c in T.COLORS] + [''] * 10)}{w} {r.choice(['on a messy desk', 'in a full kitchen', 'on a shelf with many other things', 'in a shop', 'on a table with plates and cups', 'on grass', 'in a workshop', 'in front of a patterned wall', 'held by a hand'])}, {r.choice(['', 'seen from slightly above, ', 'from a distance, '])}busy background"
    elif p < .92: w = r.choice(sorted(T.CARS) + ["car", "car"]); text = f"one {r.choice(T.COLORS[:11])} {w} {r.choice(['between other cars in a street', 'in front of a crowd', 'in a forest', 'behind a fence', 'in the rain', 'in a garage', 'far away on a road', 'in front of a shop'])}, {r.choice(['side view', 'front view', 'seen from the back', 'three-quarter view'])}"
    else: w = r.choice(["man", "woman", "child"]); text = f"one {w} {r.choice(['in a crowd', 'in a busy market', 'far away on a beach', 'riding a bicycle', 'sitting in a sofa', 'behind a table with food', 'holding a big bag', 'in a forest', 'playing guitar', 'in front of a car', 'cooking in a kitchen'])}, {r.choice(['whole body', 'half body', 'from a distance'])}"
    avoid = "drawing, cartoon, blurry, text, frame, collage, deformed" + (", people" if kind is None and w in beasts else "")
    size = r.choice([(512, 512)] * 3 + [(576, 448)] * 5 + [(448, 576)] * 2 + [(640, 384)] * 2); return w, f"photo of {text}, sharp, {light}", avoid, *size, 700000 + n


def paint(a):
    """The very same painter as for the first uploads, with other words and in this folder. No test uploads are touched."""
    T.HERE, T.describe, T.lists, T.MADE_TEST, T.UPLOADS = W, hard, lambda: None, [], HARD; T.BUDGET["uploads"] = 0; a.sd_steps = 16; T.uploads(a)


# ---------------------------------------------------------------- the teacher's marks for them

def marks(a):
    """Masks, eyes, nose, head and words, exactly as in train_student_transform.lessons, but for painted pictures: they belong to no split. With --no-gpu only the masks."""
    from transform_data import find_masks
    todo = [(f"h{f.stem[1:]}", f) for f in sorted(HARD.glob("m*.jpg"))] + [(f"d{k}_{f.stem}", f) for k, d in enumerate(("dream", "dream_second")) for f in sorted((LOOK / d).glob("????.jpg"))]; (MORE / "masks").mkdir(parents=True, exist_ok=True); lost = read(MORE / "failed.json") if (MORE / "failed.json").exists() else {}
    for n, f in todo:
        if not (MORE / f"{n}.jpg").exists(): im = Image.open(f).convert("RGB"); im.thumbnail((1024, 1024), Image.LANCZOS); write(MORE / f"{n}.jpg", im)
    t0 = time.time(); masks = find_masks([MORE / f"{n}.jpg" for n, _ in todo], MORE / "masks"); print(f"{len(todo)} pictures, {sum(m.exists() for m in masks)} with a mask, {time.time() - t0:.0f} s", flush=True)
    if a.no_gpu: return
    todo = [(n, m) for (n, _), m in zip(todo, masks) if not (MORE / f"{n}.json").exists() and n not in lost]; print(len(todo), "to mark", flush=True)
    if not todo: return
    from transform import Transform
    t0 = time.time(); t = Transform.__new__(Transform); t.dev = device(); t.looks(Image.new("RGB", (64, 64)), Image.new("L", (64, 64), 255)); t.seer.text_model = torch.nn.Identity(); find = t.find(); row = 0
    for i, (n, m) in enumerate(todo):
        try:
            im = Image.open(MORE / f"{n}.jpg").convert("RGB"); w, h = im.size; mask = Image.open(m).convert("L").resize(im.size) if m.exists() else Image.new("L", im.size, 255); b = mask.point(lambda v: 255 * (v > 127)).getbbox() or (0, 0, w, h); p = int(.12 * max(b[2] - b[0], b[3] - b[1])); box = (max(0, b[0] - p), max(0, b[1] - p), min(w, b[2] + p), min(h, b[3] + p)); words = t.looks(im, mask); word = THINGS[int(np.argmax(words))]; sort = SORTS[SORT[THINGS.index(word)]]; asked = sort in ("animal", "person"); small = Transform.fit(t, im.crop(box)); find.seen = find.eyes(small, mask.crop(box).resize(small.size, Image.LANCZOS)) if asked else None
            write(MORE / f"{n}.json", dict(name=n, split="train", none=not m.exists(), word=word, sort=sort, **T.lesson(im, mask, words, find, box, small.size, asked), boxed=[])); row = 0
        except Exception as e:
            print(f"{n} failed: {type(e).__name__}: {e}", flush=True); lost[n] = str(e); write(MORE / "failed.json", lost); row += 1
            if row >= 10: raise
        if i % 50 == 0: print(f"{i + 1} of {len(todo)}, {time.time() - t0:.0f} s{memory()} | {n} {word}", flush=True)
        if a.minutes and time.time() - t0 > 60 * a.minutes: more()


# ---------------------------------------------------------------- which pictures

def free(k, shape):
    """The largest strip of a picture beside its subject: a real place with nothing in it. k: the mask as 160 x 160. In parts of the picture, or None."""
    ys, xs = np.where(k > 40); H, W_ = shape; best = None
    if not len(ys): return None
    x0, y0, x1, y1 = max(0, xs.min() / 160 - .02), max(0, ys.min() / 160 - .02), min(1, (xs.max() + 1) / 160 + .02), min(1, (ys.max() + 1) / 160 + .02)
    for b in ([0, 0, x0, 1], [x1, 0, 1, 1], [0, 0, 1, y0], [0, y1, 1, 1]):
        w, h = (b[2] - b[0]) * W_, (b[3] - b[1]) * H
        if min(w, h) >= 150 and (best is None or w * h > best[0]): best = w * h, [round(float(v), 4) for v in b]
    return best and best[1]


def title(v):
    """The file name of a photo of Wikimedia Commons, plain and without its numbers."""
    a = re.sub(r"\.\w{3,4}$", "", urllib.parse.unquote((v.get("page") or "").split("File:")[-1])).lower().replace("_", " "); return a, re.sub(r"[\d\W_]+", " ", a).strip()


def series(a, b):
    """Do two photos (their titles) belong to one series? The same animal, taken a moment later."""
    if not a[0] or not b[0] or re.fullmatch(r"(px )?(photo|image|img|dsc\w*|pict\w*)", a[1]): return False       # "500px photo (123)" says nothing
    if a[1] == b[1] and len(a[1]) > 3: return True
    m = difflib.SequenceMatcher(None, a[0], b[0]); return m.real_quick_ratio() > .86 and m.quick_ratio() > .86 and m.ratio() > .86


def steady(f):
    """Reads a file that somebody may be writing at this moment."""
    for i in range(10):
        try: return read(f)
        except (json.JSONDecodeError, FileNotFoundError):
            if i == 9: raise
            time.sleep(1)


def photos():
    """Real photos from Wikimedia Commons with their marks (runs/student/photos/README.txt). The split "photos" is only for checking. What keep.json or the lesson itself calls "no" is left out."""
    if os.environ.get("NAIWA_PHOTOS") == "0": return []
    d = PHOTOS / "lessons"; keep = steady(PHOTOS / "keep.json"); page = {v["name"]: v["page"] for v in steady(PHOTOS / "sources.json")}; out = []
    for f in sorted(d.glob("p*.json")):
        x = steady(f); n = x["name"]; use = {x["use"], keep[n]["use"]}; m = d / "masks" / f"{n}.png"
        if "no" in use or not m.exists() or not f.with_suffix(".jpg").exists(): continue
        out.append(dict(x, picture=str(f.with_suffix(".jpg")), masks=[str(m)], split="photos" if "check" in use else "train", of=keep[n]["kind"], page=page.get(n)))
    return out


def newest():
    """When anything about the photos was changed last, and how many there are."""
    if os.environ.get("NAIWA_PHOTOS") == "0": return []
    t = [f.stat().st_mtime for d in (PHOTOS / "lessons", PHOTOS / "lessons/masks") for f in os.scandir(d) if f.is_file()]; return [len(t), round(1000 * max(t + [f.stat().st_mtime for f in (PHOTOS / "keep.json", PHOTOS / "lessons", PHOTOS / "lessons/masks", W / "people.json")]))]


def rows(fresh=False):
    """(to learn from, to check). To check: 339 pictures. Kept in rows_photos.json (without the photos: rows.json) together with the 101 photos that are only for checking; written again when there are more lessons or anything about the photos has changed."""
    store = W / ("rows.json" if os.environ.get("NAIWA_PHOTOS") == "0" else "rows_photos.json"); stamp = newest() + [len(list(p.glob("*.json"))) for p in (FIRST / "pairs", FIRST / "lessons", MORE)] + [len(list((MORE / "masks").glob("*.png")))]
    if store.exists() and not fresh and (x := read(store))["stamp"] == stamp: return x["train"], x["val"]
    from student_detect_pictures import left_out
    from train_student_look import MISSED
    meta = {Path(k).stem: v for k, v in read(ROOT / "dataset_v15/meta.json").items()}; zoo = {Path(k).stem: v for k, v in read(ROOT / "dataset_animals/meta.json").items()}; forbidden = {v["group"] for v in meta.values() if v["split"] != "train"}; no = {Path(n).stem for n in left_out()} | set(MISSED.split()); out = []
    for f in sorted((FIRST / "pairs").glob("*.json")): x = read(f); out.append(dict(x, picture=str(FIRST / "clean" / f"{x['name']}.jpg"), masks=[str(FIRST / "masks" / f"{x['name']}.png")], split="val" if held(x["name"]) else "train", boxed=[]))
    for f in sorted((FIRST / "lessons").glob("*.json")): x = read(f); out.append(dict(x, picture=str(f.with_suffix(".jpg")), masks=[str(FIRST / "lessons" / d / f"{x['name']}.png") for d in ("masks", "masks0", "masks1")]))
    for f in sorted(MORE.glob("[hd]*.jpg")):
        m, j = MORE / "masks" / f"{f.stem}.png", f.with_suffix(".json"); x = read(j) if j.exists() else dict(name=f.stem, none=not m.exists(), word=None, sort=None, words=None, asked=False, eyes=[], head=None, nose=None, glass=None, box=None, size=list(Image.open(f).size)); out.append(dict(x, picture=str(f), masks=[str(m)], split="train", boxed=[]))
    out += photos(); people = read(W / "people.json")
    for x in out:
        for k in ("first", "last", "draws", "at", "seconds", "source", "close"): x.pop(k, 0)
        n = x["name"]; x["asked"] = bool(x["asked"] and not (x["boxed"] and not x["eyes"])); v = meta.get(n, {}); x["kind"] = "photo" if n in zoo or x.get("use") else "made" if n[0] == "m" and n[1:].isdigit() else "hard" if n[0] == "h" and n[1:].isdigit() else "dream" if n[0] == "d" and n[1:2].isdigit() else "naiwa" if v["kind"].startswith("naiwa") else "dragon" if v["kind"] == "nailong" else "other"
        drawn = n[0] == "m" and n[1:].isdigit() and not T.describe(int(n[1:]))[1].startswith("photo of"); x["who"] = None if x["kind"] == "dream" or x["sort"] is None or x["sort"] == "person" and (x["kind"] not in ("made", "hard") or drawn) else x["sort"] == "person"       # would Apple's program see a real person here? None: hard to say
        if n in people["real"]:       # looked at: real people and nothing else of any size
            x["who"] = True
            if x["sort"] != "person" and x["split"] == "train": w = np.where(SORT == SORTS.index("person"), x["words"], 0); x["words"], x["sort"] = (w / w.sum()).tolist() if w.sum() else None, "person"      # SigLIP2 named what they hold or wear: a guitar, a boot
        elif n in people["unsure"]: x["who"] = None       # a person, a rider or a hand is somewhere in the mask
        if n in people["box"] and x["split"] == "train": x["who"], x["only_box"], x["words"] = None, True, None       # a person together with an animal or a thing. Without a box the teacher's rule leaves the person out, with a box all of it is right: so these are only shown with a box
        m = None if x["none"] else grey(x["masks"][0]); x["bad"] = x["patch"] = False
        if m is None: continue
        k = cv2.resize(m, (160, 160), interpolation=cv2.INTER_AREA); x["area"] = float((k > 127).mean()); x["soft"] = float(((k > 25) & (k < 230)).mean() / max((k > 127).mean(), 1e-3)); x["bad"] = x["soft"] > .3 or x["area"] < .002
        x["free"] = free(k, m.shape)
        if x["boxed"]: b = np.zeros(m.shape, bool); [b.__ior__((cv2.resize(q, m.shape[::-1]) if (q := grey(x["masks"][j + 1])).shape != m.shape else q) > 127) for _, j in x["boxed"]]; x["patch"] = bool((b & (m <= 127)).sum() > .1 * b.sum())       # the rule that takes persons away has bitten a hole into 奶蛙: the mask with a box fills it
        if x["box"] is None: ys, xs = np.where(k > 127); x["box"] = [xs.min() / 160, ys.min() / 160, (xs.max() + 1) / 160, (ys.max() + 1) / 160] if len(ys) else [0, 0, 1, 1]
    val = [x for x in out if x["split"] == "val"]; train = [x for x in out if x["split"] == "train"]; n = len(train); why = Counter(); kept = []
    test = read(FIRST / "test.json"); m15 = read(ROOT / "dataset_v15/meta.json"); far = [ROOT / p for p in test["docs"] + test["real"]] + [FIRST / "test/uploads" / f"{k}.jpg" for k in test["made"]] + [ROOT / "dataset_v15/images" / v["split"] / k for k, v in m15.items() if v["split"] != "train" and v["kind"] != "synth"] + [f for s in ("val", "test") for f in (ROOT / "dataset_animals/images" / s).glob("*.jpg")]
    check = [x for x in out if x["split"] == "photos"]; S = np.stack([small_view(f) for f in far if f.exists()] + [small_view(x["picture"]) for x in val + check]); S = np.concatenate([S, S.reshape(-1, 24, 24)[:, :, ::-1].reshape(len(S), -1)]); about = lambda x: x if x.get("use") else zoo.get(x["name"]) or meta.get(x["name"]) or {}
    real = [title(zoo[Path(p).stem]) for p in test["real"]]; seen = [t for x in val + check if (t := title(about(x)))[0]]; groups = {x["group"] for x in check}
    for x in train:
        k = x["name"]; v = meta.get(k); reason = "near-copy on a list" if k in no else "not of the split train" if v and (v["split"] != "train" or v["group"] in forbidden) or k in zoo and zoo[k]["split"] != "train" else "same series as a test upload" if x["kind"] == "photo" and any(series(title(about(x)), t) for t in real) else "same series as a checking photo" if x["kind"] == "photo" and (x.get("group") in groups or any(series(title(about(x)), t) for t in seen)) else "looks like a held-back picture" if float((S @ small_view(x["picture"])).max()) > .88 else "mask half transparent or tiny" if x["bad"] else "Apple's program found nothing" if x["none"] else None
        if reason: why[reason] += 1
        else: kept.append(x)
    print(f"{len(kept)} of {n} pictures to learn from {dict(Counter(x['kind'] for x in kept))}, {len(val)} to check and {len(check)} photos to check; left out: {dict(why)}; masks repaired: {sum(x['patch'] for x in kept)}; only with a box: {sum('only_box' in x for x in kept)}", flush=True); assert not {x["name"] for x in kept} & {x["name"] for x in val + check}
    write(store, dict(stamp=stamp, train=kept, val=val, photos=check)); return kept, val


def fresh_photos():
    """The 101 photos that are only for checking, by what was searched for."""
    rows(); f = W / "rows_photos.json"; return read(f)["photos"] if f.exists() else []


# ---------------------------------------------------------------- one lesson

center = lambda b: ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1])


def open_mask(x, which, W_, H):
    if which == 0 and x["none"]: return np.zeros((H, W_), np.uint8)
    m = grey(x["masks"][which]); m = m if m.shape == (H, W_) else cv2.resize(m, (W_, H), interpolation=cv2.INTER_LINEAR)
    if which == 0 and x["patch"]:
        for _, j in x["boxed"]: m = np.maximum(m, open_mask(x, j + 1, W_, H))
    return m


def scene(x):
    """A picture with everything the teacher says about it, in pixels."""
    im = rgb(x["picture"]); H, W_ = im.shape[:2]; on = lambda p: [p[0] * W_, p[1] * H, p[2] * W_, p[3] * H]
    return dict(im=im, m=open_mask(x, 0, W_, H), places=[[on(e) for e in x["eyes"]], [on(center(x["nose"]))] if x["nose"] else [], [on(center(x["head"]))] if x["head"] else []], asked=x["asked"], glass=None if x["glass"] is None else [on(b) for b in x["glass"]], words=None if x["words"] is None or x["none"] or x["kind"] == "naiwa" else x["words"], sort=x["sort"], own=None)


def put_in(r, a, x, D):
    """The subject of scene a in another picture, large or small. What the teacher would call the subject there: both, but a person beside an animal or a thing is left out. None if it does not work with this picture."""
    ys, xs = np.where(a["m"] > 127); H0, W0 = a["m"].shape
    if x["who"] is None or len(ys) < 400 or x["area"] > .8: return None
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1; place = r.random() < .6; y = r.choice(D["free" if place else "back"][r.choices(("photo", "made", "other"), (.5, .4, .1) if place else (.4, .45, .15))[0]]); b = scene(y); B, bm = b["im"], b["m"]; H, W_ = bm.shape
    if place:       # only a part of the other picture, without its subject
        q = [round(v * n) for v, n in zip(y["free"], (W_, H, W_, H))]; w, h = q[2] - q[0], q[3] - q[1]; w2, h2 = (min(v, round(r.uniform(1, 1.8) * min(w, h))) for v in (w, h)); u, v = q[0] + r.randint(0, w - w2), q[1] + r.randint(0, h - h2); k = min(3., 640 / max(w2, h2)); B, bm = (cv2.resize(t[v:v + h2, u:u + w2], None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC) for t in (B, bm)); H, W_ = bm.shape
    cut_l, cut_t, cut_r, cut_b = x0 < 3, y0 < 3, x1 > W0 - 3, y1 > H0 - 3
    if y["name"] == x["name"] or cut_l and cut_r or cut_t and cut_b: return None
    f = math.exp(r.uniform(math.log(.16), 0)); k = f * min(W_ / (x1 - x0), H / (y1 - y0)) * r.uniform(.85, 1.15)
    if k > 2.5: k = 2.5
    c, cm = a["im"][y0:y1, x0:x1], a["m"][y0:y1, x0:x1]; w, h = max(8, round(k * (x1 - x0))), max(8, round(k * (y1 - y0))); how = cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC; c, cm = cv2.resize(c, (w, h), interpolation=how), cv2.resize(cm, (w, h), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
    if cut_l or not (cut_r or r.random() < .9): u = 0       # where it was cut off by the edge of its own picture, it must be at the edge here too
    elif cut_r: u = W_ - w
    else: u = round(r.uniform(-.1 * w, W_ - .9 * w))
    v = 0 if cut_t else H - h if cut_b else round(r.uniform(-.05 * h, H - .95 * h)); s, t = max(0, u), max(0, v); e, g = min(W_, u + w), min(H, v + h)
    if e - s < 8 or g - t < 8: return None
    c, cm = c[t - v:g - v, s - u:e - u].astype(np.float32), cm[t - v:g - v, s - u:e - u]; al = cm.astype(np.float32)[..., None] / 255; place = B[t:g, s:e].astype(np.float32)
    if r.random() < .5: q = r.uniform(.1, .6); inside = cm > 127; c = np.clip(c + q * (place.reshape(-1, 3).mean(0) - (c[inside].mean(0) if inside.any() else 0)), 0, 255)         # in the light of the new place
    if r.random() < .5: al = np.clip(1.6 * al - .6, 0, 1)      # without the thin rim of the old background
    B = B.copy(); B[t:g, s:e] = (c * al + place * (1 - al)).astype(np.uint8); own = np.zeros((H, W_), np.uint8); own[t:g, s:e] = (255 * al[..., 0]).astype(np.uint8); rest = np.minimum(bm, 255 - own)
    A, R_ = float((own > 127).sum()), float((rest > 127).sum())
    if A < 60: return None
    label, both = np.maximum(own, rest), R_ > .02 * A
    if both and x["sort"] != y["sort"] and not x["who"] and not y["who"]: return None        # an animal beside a sofa: in a real picture the sofa belongs to the room. Two animals, or two things, are one subject
    if both and x["who"] != y["who"]: person, other = (A, R_) if x["who"] else (R_, A); drop = other > .3 * (person + other); label = (rest if x["who"] else own) if drop else label; both = both and not drop
    if (label > 127).sum() < 60 or both and min(A, R_) < .15 * max(A, R_): return None      # Apple's program leaves out what is much smaller than the rest, but not always
    mine = not both and np.array_equal(label, own); go = lambda p: [(p[0] - x0) * k + u, (p[1] - y0) * k + v, p[2] * k, p[3] * k]
    return dict(im=B, m=label, places=[[go(p) for p in q] for q in a["places"]] if mine else [[], [], []], asked=a["asked"] and mine, glass=None, words=a["words"] if mine or both and A > 4 * R_ else None, sort=a["sort"], own=own)


def recolour(r, x):
    """Other light and colours, a little dirt."""
    y = x.astype(np.float32) / 255; y = np.clip(y, 0, 1) ** math.exp(r.uniform(-.4, .4)) * r.uniform(.75, 1.2) + r.uniform(-.06, .06); g = y.mean(2, keepdims=True); y = g + (y - g) * (0 if r.random() < .08 else r.uniform(.5, 1.5))
    if r.random() < .5: y = y * np.float32([r.uniform(.85, 1.15) for _ in range(3)])
    if r.random() < .15: y = cv2.GaussianBlur(y, (0, 0), r.uniform(.5, 1.8))
    if r.random() < .2: y = y + np.random.default_rng(r.randrange(1 << 30)).normal(0, r.uniform(.01, .05), y.shape[:2] + (1,)).astype(np.float32)
    y = (np.clip(y, 0, 1) * 255).astype(np.uint8); return cv2.imdecode(cv2.imencode(".jpg", y, [cv2.IMWRITE_JPEG_QUALITY, r.randint(35, 90)])[1], cv2.IMREAD_COLOR) if r.random() < .2 else y


def item(r, D):
    """One view of a picture: all of it, the part around the subject, what is in a box, or a part of the subject that fills the view. Then a turn, a flip, other colours, sometimes another place."""
    kind = r.choices(list(D["share"]), list(D["share"].values()))[0]; x = r.choice(D["rows"][kind]); a = scene(x); b = put_in(r, a, x, D) if not x["none"] and r.random() < D["paste"][kind] else None; pasted = b is not None; a = b or a; im, m = a["im"], a["m"]; H, W_ = m.shape; ys, xs = np.where(m > 127); full = len(ys) > 50
    view = r.choices(["full", "near", "box", "tight"], [.45, .35, .2, 0] if pasted else [.2, .25, .55, 0] if x["boxed"] else [.33, .4, .2, .07])[0]; box = None; view = "box" if x.get("only_box") and not pasted else view; view = view if full else "full"
    if view == "box":
        if x["boxed"] and not pasted: q, j = r.choice(x["boxed"]); m = open_mask(x, j + 1, W_, H); box = np.array(q) * [W_, H, W_, H]
        else:
            if pasted: m = a["own"]; ys, xs = np.where(m > 127)
            box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], float)
        d = np.array([box[2] - box[0], box[3] - box[1]] * 2); box = np.clip(box + d * [r.uniform(-.04, .04) for _ in range(4)], 0, [W_, H, W_, H]); p = r.uniform(.1, .4) * max(d); part = [box[0] - p, box[1] - p, box[2] + p, box[3] + p]
    elif view == "near": b = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]; p = max(b[2] - b[0], b[3] - b[1]); part = [b[i] + r.uniform(-.21, -.02) * p * (1 if i < 2 else -1) for i in range(4)]
    elif view == "tight": b = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]; k = r.uniform(.45, .8); w, h = k * (b[2] - b[0]), k * (b[3] - b[1]); u, v = r.uniform(b[0], b[2] - w), r.uniform(b[1], b[3] - h); part = [u, v, u + w, v + h]
    else: part = [0, 0, W_, H] if r.random() < .7 else [r.uniform(0, .15) * W_, r.uniform(0, .15) * H, W_ * r.uniform(.85, 1), H * r.uniform(.85, 1)]
    x0, y0, x1, y1 = (int(v) for v in (max(0, part[0]), max(0, part[1]), min(W_, part[2]), min(H, part[3]))); im, m = im[y0:y1, x0:x1], m[y0:y1, x0:x1]; h, w = m.shape; assert min(h, w) > 8, "part too small"
    k = SIDE / max(h, w); z = r.uniform(.8, 1.04) if r.random() < .5 else 1.; turn = r.uniform(-14, 14) if r.random() < .4 else 0.
    if k * z < .95: s = max(k * z, .02); im, m = (cv2.resize(v, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) for v in (im, m)); sx, sy = im.shape[1] / w, im.shape[0] / h
    else: sx = sy = 1.
    if not pasted and view != "tight" and r.random() < .12 and .05 < (m > 127).mean() < .8:     # a plain or blurred background
        q = rgb(r.choice(D["rows"]["made"])["picture"]); h2, w2 = m.shape; q = cv2.GaussianBlur(cv2.resize(q, (w2, h2)), (0, 0), max(w2, h2) * r.uniform(.01, .06)) if r.random() < .5 else np.full_like(im, [r.randint(0, 255) for _ in range(3)]); c = m[..., None].astype(np.float32) / 255; im = (im * c + q * (1 - c)).astype(np.uint8)
    im = recolour(r, im); M = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), turn, k * z / sx); M[:, 2] += SIDE / 2 - np.array([im.shape[1] / 2, im.shape[0] / 2]) + [r.uniform(-1, 1) * 10 * (z != 1) for _ in range(2)]
    if r.random() < .5: M[0] = -M[0]; M[0, 2] += SIDE
    pic = cv2.warpAffine(im, M, (SIDE, SIDE), flags=cv2.INTER_LINEAR, borderValue=(127, 127, 127)); m = cv2.warpAffine(m, M, (SIDE, SIDE), flags=cv2.INTER_LINEAR); to = lambda px, py: M @ [(px - x0) * sx, (py - y0) * sy, 1]; n = SIDE // 4
    corners = lambda b: np.array([to(b[0], b[1]), to(b[2], b[1]), to(b[2], b[3]), to(b[0], b[3])]); asked = np.zeros((SIDE, SIDE), np.float32)
    if box is not None: asked[:] = -1; cv2.fillPoly(asked, [corners(box).round().astype(np.int32)], 1.)
    at, size, known = np.zeros((3, n, n), np.float32), np.zeros((6, n, n), np.float32), np.zeros((3, n, n), bool); Y, X = np.mgrid[:n, :n] + .5; sure = a["asked"] and view in ("full", "near")
    if sure:
        for c, places in enumerate(a["places"]):
            for px, py, pw, ph in places:
                (u, v), pw, ph = to(px, py), pw * k * z, ph * k * z
                if not (2 < u < SIDE - 2 and 2 < v < SIDE - 2): continue
                s = float(np.clip((pw * ph) ** .5 / 4 * (.15 if c < 2 else .08), .7, 3)); g = np.exp(-((X - u / 4) ** 2 + (Y - v / 4) ** 2) / (2 * s * s)); g[int(v / 4), int(u / 4)] = 1; near = (g > .5) & (g >= at[c]); size[2 * c:2 * c + 2, near] = np.log(np.maximum([pw, ph], 2.) / SIDE)[:, None]; known[c] |= near; at[c] = np.maximum(at[c], g)
    glass = np.zeros((n, n), np.float32)
    for q in a["glass"] or []: w_, h_ = q[2] - q[0], q[3] - q[1]; cv2.fillPoly(glass, [(corners([q[0] + .08 * w_, q[1] + .08 * h_, q[2] - .08 * w_, q[3] - .08 * h_]) / 4).round().astype(np.int32)], 1.)
    words = a["words"]; told = words is not None; words = np.float32(words) if told else np.zeros(len(THINGS), np.float32); words = words / max(float(words.sum()), 1e-6); sorts = .3 * np.bincount(SORT, words, 4).astype(np.float32); sorts[SORTS.index(a["sort"]) if told else 0] += .7
    return pic, m, asked, at, size, known, np.array([sure, a["glass"] is not None, told]), glass, words, sorts


def lessons_of(train, a):
    """Which rows, how often, and into which pictures."""
    by = defaultdict(list); [by[x["kind"]].append(x) for x in train]; share = {k: v for k, v in SHARE.items() if by[k]}; few = share.get("hard", 0) * (1 - min(1, len(by["hard"]) / 400)); share.update({"hard": share["hard"] - few, "made": share["made"] + few} if few else {})
    if a.old: [by.pop(k, 0) for k in ("dream", "hard")]; share = {k: len(by[k]) for k in by}
    back = {k: [x for x in by[k] + (by["hard"] if k == "made" else []) if x["who"] is not None and max(x["size"]) >= 300] for k in ("photo", "made", "other")}; return dict(rows=dict(by), share=share, back=back, free={k: [x for x in v if x.get("free")] for k, v in back.items()}, paste={k: 0. if a.old else v for k, v in PASTE.items()})


# ---------------------------------------------------------------- how wrong it is

PARTS = ("mask", "rough", "places", "sizes", "glass", "words", "sorts"); WEIGHTS = (1., .5, .5, .3, .4, .05, .2)
kinds = torch.zeros(4, len(THINGS)); kinds[torch.from_numpy(SORT.astype(np.int64)), torch.arange(len(THINGS))] = 1


def shape_loss(s, m, miss=.5):
    """For each picture as a whole, whatever the size of its subject: what is missing counts miss, what is too much 1 - miss."""
    d = (1, 2, 3); hit = (s * m).sum(d); lost, extra = ((1 - s) * m).sum(d), (s * (1 - m)).sum(d); little = m[0].numel() * 3e-4; return (1 - (hit + little) / (hit + 2 * miss * lost + 2 * (1 - miss) * extra + little)).mean()       # with .5 this is 1 - overlap. The first trial had .6: it lost little, but took too much


def loss_of(out, t):
    from torch.nn.functional import binary_cross_entropy_with_logits as bce
    mask, at, size, glass, what, rough = (o.float() for o in out); m, at_, size_, known, sure, glass_, words, sorts = t; m = m[:, None].float() / 255; near = 5 * (m - F.avg_pool2d(m, 9, 1, 4)).abs(); s = mask.sigmoid(); dx = lambda v: v[..., 1:] - v[..., :-1]; dy = lambda v: v[..., 1:, :] - v[..., :-1, :]
    a = (bce(mask, m, reduction="none") * (1 + near)).mean() + shape_loss(s, m) + 2 * ((s - m).abs() * near).mean() + 2 * ((dx(s) - dx(m)).abs().mean() + (dy(s) - dy(m)).abs().mean())       # the last part: as steep an edge as the teacher's, and no soft stains elsewhere
    c = F.avg_pool2d(m, 4); b = bce(rough, c) + shape_loss(rough.sigmoid(), c)
    p = at.sigmoid(); one = (at_ > .999).float(); k = sure[:, 0].float().view(-1, 1, 1, 1); e = -(k * (one * (1 - p) ** 2 * F.logsigmoid(at) + (1 - one) * (1 - at_) ** 4 * p ** 2 * F.logsigmoid(-at))).sum() / (k * one).sum().clamp(min=4)
    q = known.repeat_interleave(2, 1).float(); f = ((size - size_).abs() * q).sum() / q.sum().clamp(min=1); g = sure[:, 1].float().view(-1, 1, 1, 1); h = (bce(glass, glass_[:, None], reduction="none") * g).sum() / (g.sum() * glass.shape[-1] ** 2).clamp(min=1)
    w = sure[:, 2].float(); many = w.sum().clamp(min=1); l = what.log_softmax(-1); i = (-(words * l).sum(-1) * w).sum() / many; j = (-(sorts * (l.exp() @ kinds.to(l).T).clamp(min=1e-6).log()).sum(-1) * w).sum() / many; return torch.stack([a, b, e, f, h, i, j])


# ---------------------------------------------------------------- the training

def fresh():
    from student_transform_nets import Cut2
    return Cut2(len(THINGS), str(ROOT / "yolo11s.pt"))


def cut(a):
    d = W / a.name; done = d / "cut.pt"
    if done.exists(): print(f"{done} is trained already; delete it and {d}/cut.ckpt to train again", flush=True); return
    dev = device(); train, _ = rows(); D = lessons_of(train, a); steps = a.steps or 14000; lr = a.lr or 1e-3; print({k: (len(D["rows"][k]), round(v, 2)) for k, v in D["share"].items()}, "| pictures to put things into:", {k: (len(v), len(D["free"][k])) for k, v in D["back"].items()}, flush=True)
    torch.manual_seed(0); net = fresh().to(dev); ema = copy.deepcopy(net).requires_grad_(False).eval(); opt = torch.optim.AdamW(net.groups(lr, a.slow), lr, (.9, .99)); ck = d / "cut.ckpt"; pace = Pace(a, steps); state = {}; run = None; print(f"{sum(q.numel() for q in net.parameters()) / 1e6:.1f}M weights", flush=True)
    if ck.exists(): c = torch.load(ck, map_location="cpu", weights_only=True); net.load_state_dict(c["net"]); ema.load_state_dict(c["ema"]); opt.load_state_dict(c["opt"]); pace = Pace(a, steps, c["used"], c["step"]); print("goes on at step", c["step"], flush=True); del c
    keep = lambda: write(ck, dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), step=pace.step, used=pace.spent())); data = stream(item, a.batch, pace.step, D); saved = time.time(); weigh = torch.tensor(WEIGHTS, device=dev)
    while pace.at() < 1:
        net.train(); [g.update(lr=pace.lr(lr) * g["k"]) for g in opt.param_groups]; pic, m, asked, *rest = [v.to(dev) for v in next(data)]; x = torch.cat([pic.permute(0, 3, 1, 2).float() / 255, asked[:, None]], 1)
        with soft(dev): out = net(x, True)
        parts = loss_of(out, (m, *rest)); loss = (parts * weigh).sum(); pace.step += 1; opt.zero_grad()
        if not finite(loss, state): continue
        loss.backward()
        if not finite(torch.nn.utils.clip_grad_norm_(net.parameters(), 5.), state): opt.zero_grad(); continue
        state["bad"] = 0; opt.step(); follow(ema, net, pace.step, .998); run = parts.detach() if run is None else run * .98 + parts.detach() * .02
        if pace.step % 50 == 0 or pace.step <= 3: print(f"{pace.step} {pace.spent():.1f} min ({pace.at():.0%}, {pace.speed():.2f} s/step{memory()}) " + " ".join(f"{k} {v:.3f}" for k, v in zip(PARTS, run.tolist())), flush=True)
        if time.time() - saved > 420: keep(); saved = time.time()
        if a.keep and pace.step % (steps // a.keep) == 0 and pace.at() < 1: write(d / f"cut_{pace.step:05d}.pt", {k: v.half().cpu() if v.is_floating_point() else v.cpu() for k, v in ema.state_dict().items()})        # to see later whether it learned too long: finish --at STEP
        if pace.over(): keep(); more()
    keep(); write(done, {k: v.cpu() for k, v in ema.state_dict().items()}); print(f"{done} is written; now: train_student_cut.py finish --name {a.name}", flush=True)


# ---------------------------------------------------------------- the finished file, and the comparison

def cut_score(rows, limit=None):
    """How close student_cut.find is to the Mac's masks and to Grounding DINO's places. Returns averages, and for limits all places with their certainty."""
    iou, edge, right, eyes, extra, dist, seen, boxed = [], [], [], [0, 0], 0, [], [[], [], []], []
    for x in rows[:limit]:
        im = Image.open(x["picture"]).convert("RGB"); w, h = im.size
        if not x["none"]:
            m = grey(x["masks"][0]); m = cv2.resize(m, (w, h)) if m.shape != (h, w) else m; got, said = student_cut.find(im); a, b = got > .5, m > 127; iou.append(overlap(a, b)); r = max(2, round(max(w, h) / 200)); band = cv2.dilate(b.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) - cv2.erode(b.astype(np.uint8), np.ones((2 * r + 1,) * 2, np.uint8)) > 0
            edge.append(float(np.abs(got - m / 255.)[band].mean())); right.append(SORTS[int(np.bincount(SORT, said["words"], 4).argmax())] == x["sort"])
            if x["asked"]:
                center = lambda q: [(q[0] + q[2]) / 2, (q[1] + q[3]) / 2, q[2] - q[0], q[3] - q[1]]
                for c, (mine, true) in enumerate(((said["eyes"], x["eyes"]), (said["nose"], [center(x["nose"])] if x["nose"] else []), (said["head"], [center(x["head"])] if x["head"] else []))):
                    left = [(q[0] * w, q[1] * h, (q[2] * w * q[3] * h) ** .5) for q in true]; hit = 0
                    for p in mine:
                        near = min(left, key=lambda q: math.hypot(p[0] - q[0], p[1] - q[1]), default=None); ok = near is not None and math.hypot(p[0] - near[0], p[1] - near[1]) < (.6 if c == 0 else .5) * near[2]; seen[c].append((p[4], ok))
                        if ok: left.remove(near); hit += p[4] >= .5; c == 0 and p[4] >= .5 and dist.append(math.hypot(p[0] - near[0], p[1] - near[1]) / near[2])
                        elif c == 0 and p[4] >= .5: extra += 1
                    seen[c] += [(-1., True)] * len(left)
                    if c == 0: eyes[0] += hit; eyes[1] += len(true)
        for b, j in x["boxed"][:1]: m = grey(x["masks"][j + 1]); m = cv2.resize(m, (w, h)) if m.shape != (h, w) else m; boxed.append(overlap(student_cut.find(im, b)[0] > .5, m > 127))
    mean = lambda v: float(np.mean(v)) if v else float("nan"); return dict(mask=mean(iou), poor=mean([v < .8 for v in iou]), edge=mean(edge), boxed=mean(boxed), sort=mean(right), eyes=eyes[0] / max(1, eyes[1]), extra=extra / max(1, eyes[1]), off=mean(dist)), seen


def tell(s): return f"mask overlap {s['mask']:.3f} (below .8: {s['poor']:.0%}, at the edge {s['edge']:.3f} off), in a box {s['boxed']:.3f} | sort right {s['sort']:.0%} | eyes found {s['eyes']:.0%}, wrong {s['extra']:.0%}, {s['off']:.2f} of their width away"


def finish(a):
    """Without GPU. The limits are chosen on the checking pictures."""
    from student_export import export
    from student_transform_nets import CutOut
    d = W / a.name; ck = d / (f"cut_{a.at:05d}.pt" if a.at else "cut.pt")
    if a.at and not ck.exists(): sys.exit(f"{ck} is missing; kept are {[f.name for f in sorted(d.glob('cut_*.pt'))]}")
    if not ck.exists(): ck = d / "cut.ckpt"; print(f"the training is not finished: this is the network of the last checkpoint, {ck}", flush=True)
    state = torch.load(ck, map_location="cpu", weights_only=True); state = {k: v.float() if v.is_floating_point() else v for k, v in state.get("ema", state).items()}; d = d / f"at_{a.at}" if a.at else d; net = fresh(); net.load_state_dict(state); net.eval(); net.limit.zero_(); _, val = rows(); save = lambda: export(CutOut(net), (torch.rand(1, 4, SIDE, SIDE),), d / "model/cut.onnx", outputs=("mask", "at", "size", "glass", "words"))
    student_core.MODELS = d / "model"; save(); student_core.net.cache_clear(); t = time.time(); _, seen = cut_score(val); chosen = {}
    for c, q in enumerate(seen):  # the limit that agrees best with Grounding DINO
        true = sum(ok for _, ok in q); best = max((2 * sum(ok and s >= u for s, ok in q) / max(1, true + sum(s >= u for s, _ in q)), -abs(u - .4), u) for u in np.arange(.05, .85, .025)); net.limit[c] = math.log(best[2] / (1 - best[2])); name = ("eyes", "noses", "heads")[c]; chosen[name] = round(float(best[2]), 3); print(f"{name}: limit {best[2]:.2f}, F1 {best[0]:.2f}", flush=True)
    save(); student_core.net.cache_clear(); write(d / "limits.json", chosen); print(f"the {len(val)} checking pictures:", tell(cut_score(val)[0]), f"({time.time() - t:.0f} s)", flush=True); new = fresh_photos()
    if a.install: shutil.copyfile(d / "model/cut.onnx", T.MODELS / "cut.onnx"); print(T.MODELS / "cut.onnx", "is written", flush=True)
    for k, name in ((None, "all"), ("animal", "animals"), ("person", "people"), ("car", "vehicles"), ("thing", "things")): part = [x for x in new if k in (None, x["of"])]; part and print(f"photos, only for checking, {name}, {len(part)}:", tell(cut_score(part)[0]), flush=True)


def status(a):
    train, val = rows(); print(len(list(HARD.glob("*.jpg"))), "hard uploads drawn,", len(list(MORE.glob("[hd]*.json"))), "marked;", len(train), "pictures to learn from", dict(Counter(x["kind"] for x in train)), len(val), "to check and", len(fresh_photos()), "photos to check"); [print(f) for f in sorted(W.glob("*/cut.*"))]


def sheet(a):
    """Lessons as the network sees them: the picture, and the same with the mask, eyes (green), nose (blue), head (yellow)."""
    train, _ = rows(); D = lessons_of(train, a); r = random.Random(a.seed); tiles = []
    if a.only: D["share"] = {a.only: 1}
    t = time.time()
    while len(tiles) < 40:
        try: pic, m, asked, at, size, known, sure, glass, words, sorts = item(r, D)
        except AssertionError as e: print(e); continue
        q = pic.copy(); q[m < 128] = q[m < 128] // 4 + [120, 0, 100]; e = np.float32(asked); q[e > 0] = np.clip(q[e > 0] * 1.0 + [0, 0, 0], 0, 255); edge = cv2.morphologyEx((e > 0).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)); q[edge > 0] = (255, 255, 255)
        for c, colour in enumerate(((0, 255, 0), (0, 200, 255), (255, 230, 0))):
            for v, u in zip(*np.where(at[c] > .999)): w, h = np.exp(size[2 * c:2 * c + 2, v, u]) * SIDE; cv2.rectangle(q, (int(4 * u + 2 - w / 2), int(4 * v + 2 - h / 2)), (int(4 * u + 2 + w / 2), int(4 * v + 2 + h / 2)), colour, 2)
        q = cv2.putText(q.astype(np.uint8).copy(), (THINGS[int(words.argmax())] + " " + SORTS[int(sorts.argmax())] if sure[2] else "-") + (" marks" if sure[0] else ""), (4, 16), 0, .5, (255, 255, 255), 1); tiles.append(cv2.resize(np.concatenate([pic, q], 1), (400, 200), interpolation=cv2.INTER_AREA))
    print(f"{(time.time() - t) / 40 * 1000:.0f} ms a lesson"); Image.fromarray(np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, 40, 4)], 0)).save(a.out, quality=88)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("part", choices=["paint", "marks", "cut", "finish", "status", "sheet"]); p.add_argument("out", nargs="?"); p.add_argument("--minutes", type=float, default=0); p.add_argument("--budget", type=float, default=None, help="minutes for the whole training instead of --steps"); p.add_argument("--count", type=int, default=800); p.add_argument("--no-gpu", action="store_true")
    p.add_argument("--name", default="full"); p.add_argument("--steps", type=int, default=0); p.add_argument("--batch", type=int, default=16); p.add_argument("--lr", type=float, default=0); p.add_argument("--slow", type=float, default=.08, help="how fast DINOv2 learns, compared with the new parts"); p.add_argument("--old", action="store_true", help="only the lessons of train_student_transform.py, each equally often, nothing put into other pictures"); p.add_argument("--seed", type=int, default=0); p.add_argument("--keep", type=int, default=0, help="keep the network this many times during the training"); p.add_argument("--at", type=int, default=0, help="finish: the network kept at this step, written to NAME/at_STEP"); p.add_argument("--only"); p.add_argument("--install", action="store_true", help="finish: copy the file to model/student (or NAIWA_STUDENT)")
    a = p.parse_args(); globals()[a.part](a)
