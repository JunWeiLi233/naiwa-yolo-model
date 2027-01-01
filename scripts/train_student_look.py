"""Train the look student: ONE small network that does the work of three teachers (similar pictures, tags and names, collections).

usage: train_student_look.py all --for test|use [--minutes 30]      every step below, one after the other; steps that are done are skipped. This is all that is needed
The installed look.onnx was made by these two, one after the other:
       train_student_look.py all --for test --name second --merge 9 --also runs/student/transform/uploads
       train_student_look.py all --for use --name second --merge 9 --also runs/student/transform/uploads
(`tasks --for test` was done once more with --out runs/student/look/stage2/final_test, so the second command had --plan with that folder too.) The limits in the installed look.npz were chosen once more afterwards, together with the second network: `rules` in train_student_second.py.

The steps:
       train_student_look.py boxes                       where 奶蛙 is in every real picture, as the detector of the teachers sees it
       train_student_look.py dream [--count 104]         extra pictures of brands, characters and artworks, painted by Stable Diffusion; few of them are here
       train_student_look.py crops --for ...             stage 1: a long, fixed list of parts of all allowed pictures, many of them distorted or with words on them
       train_student_look.py answers --for ...           what SigLIP 2 and DINOv2 say about each of them
       train_student_look.py general --for ... [--rounds N]        the small network learns to say the same
       train_student_look.py pairs --for ...             stage 2: whole pictures and their part with 奶蛙, clean and distorted, as SigLIP 2 sees them
       train_student_look.py tasks --for ... [--steps 1000]         the task blocks learn the final answers of the three teachers; all limits are chosen; look.onnx and look.npz are written.
                                                         Half of what they see are pairs without labels, about which only the teachers are asked (more_rows): new distortions, two pictures in one, screenshots, collages, paintings
       train_student_look.py score [--split test|val] [--boxes teacher|student]      teacher and student on the same pictures

--for test    never sees a picture of the split "test" of dataset_v15 or anything made from one, and learns from teachers that did not either. For the scores
--for use     all pictures and the published teachers. Goes on from the general network of --for test, so that one comes first. This is the one to install: at the end look.onnx and look.npz are copied to model/student
--minutes N   works for about N minutes, saves everything and ends with code 75; the same command goes on later. It ends with 0 when all is done, and with 1 after an error
--out FOLDER  with tasks and score: the finished files are in this folder; the general network still comes from the folder of the version, and nothing is installed
--small       a tiny run in its own folder, only to see that everything works
--name NAME   another version, in runs/student/look/test_NAME (or use_NAME), with far more variety in stage 1; everything else stays as it is. all, dream, crops, answers, general, tasks and score know it.
              It never sees the same list of crops for long: it learns from lots, about 60,000 new crops each. Every lot is made by the processor while the GPU learns from the one before, answered by SigLIP 2 and DINOv2, seen --passes times and deleted.
              It also uses the made-up pictures of the detector (runs/student/detect/pictures, dataset_gallery_train) and more paintings (dream_NAME). With --for test it is stricter: nothing from val, no near-copy (near_copies.json)
              and no made-up picture of which nobody wrote down what is in it, in both stages. So `score --split val` shows how it does on pictures it has not seen (the teachers have)
--merge 9          with --name: 2 x 2 places are merged after 9 blocks instead of 3 (6 is possible too). The student then keeps far more of what DINOv2 knows. It is slower to run: on two slow cores 127 ms instead of 78 for the two views of a picture,
                   1.1 s instead of 0.6 for 17 views (with names); the file and the memory stay the same. The finished files say themselves which network they are
--also FOLDER ...  with --name: more pictures that were painted from words alone, for stage 1; they are copied (for the installed one: the uploads of train_student_transform.py)
--plan FOLDER      with tasks --for use: the folder whose choices.json (views and limits for names, chosen without the pictures that were learned) is used; normally that of --for test with the same --name
--start first      begin with the general network of the version without a name instead of DINOv2-small. Quicker, but that one has learned from near-copies of test pictures: only for trials
Stopping at any time is safe too: at most five minutes are lost (--fresh starts one step again; not together with --minutes). Everything is in runs/student/look. Needs PyTorch and transformers; the finished files do not.

The network: patches and the first 3 blocks of DINOv2-small at 16 x 16 places, every 2 x 2 places are merged, then 6 blocks at 8 x 8 (--merge 9, the installed one: 9 blocks at 16 x 16, then merged). From there it has two ends of 3 blocks each:
the general end gives SigLIP's vector for any view (names, people, covers), the task end gives the theme vector, the tags and the collection for the two views of a picture.
Stage 1 uses no labels, so it is shared by all folds of the cross-validation. For --for test it leaves out the split "val" too: val pictures show how well it copies pictures it has never seen.
"""
import argparse, copy, functools, json, math, os, queue, random, re, sys, threading, time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ["HF_HUB_OFFLINE"] = "1"
import cv2, numpy as np, torch, torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

import train_collections as tc, train_similar as ts, train_tags as tt
from gallery_check import ROOT, open_picture
from similar import Block, Net, views
from tag import BROAD, MAYBE, Top, encode, hint_scores, name_scores, siglip, tiles

SMALL = "--small" in sys.argv
HOME = Path(os.environ.get("LOOK_HOME", ROOT / "runs/student/look")) / ("small" if SMALL else "")
DATA = ROOT / "dataset_v15"; COPIES = ROOT / "runs/student/detect/near_copies.json"
TEACHERS = dict(test=ROOT / "runs/student/teachers", use=ROOT / "model")
EARLY, MID, LAST = (0, 1, 2), (3, 4, 5, 6, 7, 8), (9, 10, 11)      # which blocks of DINOv2-small the student starts from; the last ones twice, for its two ends. Leaving some out saves little and starts much worse
COUNT = dict(naiwa=32, other=8, synth=2, extra=2, words=7, dream=12)       # crops per picture in stage 1. One costs SigLIP as much time as four lessons cost the student. The first 15 of a 奶蛙 picture are the exact views and tiles that are used later
ROUNDS = dict(test=12, use=3)       # how many times stage 1 sees each crop
FRESH = dict(naiwa=17, other=6, synth=2, extra=2, more=2, words=5, dream=8)       # with --name: NEW crops per picture in every lot. The exact views of 奶蛙 pictures come on top, once per lot, because stage 2 needs them
LOTS = dict(test=6, use=2)          # with --name: how many lots
PAINT = 570             # with --name: how many more pictures are painted
MORE = dict(fresh=4, mix=5, made=2500)        # stage 2: more pairs without labels. New distortions and mixtures with another picture, for each 奶蛙 picture; and how many of the detector's made-up pictures
STAGE2 = dict(k=32, old=8, new=48, rate=3e-4, drop=.1, share=.5, tag=.4, title=.4, soft=0.)      # one step: two versions each of `k` labelled pictures, `old` other pairs, `new` of the pairs without labels. share: how much the labels count against the teachers' answers
STRICT = 1.3            # limits for names, against the teacher's way of setting them. Chosen in cross-validation: as many right ones among the given names as the teacher, and as many found
VERSIONS = 8            # stage 2: clean, mirrored and distorted versions of every 奶蛙 picture
SETS = {"whole + 奶蛙 part": [14], "and 2 x 2 parts": [1, 2, 3, 4, 14], "and 3 x 3 parts": list(range(5, 14)) + [14], "all parts": list(range(1, 15))}     # which of the views 0-13 (tag.tiles) and 14 (奶蛙) are compared with names; 0 is always there
dev = "mps" if torch.backends.mps.is_available() and not os.environ.get("LOOK_CPU") else "cuda" if torch.cuda.is_available() else "cpu"
if SMALL: COUNT = {k: 16 if k == "naiwa" else 2 for k in COUNT}; VERSIONS = 3; FRESH = {k: 2 for k in FRESH}


def read(p): return json.loads(Path(p).read_text())
def write(p, x): p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_name(p.name + ".new"); t.write_text(json.dumps(x, ensure_ascii=False)); t.replace(p)
def keep(p, x): p = Path(p); p.parent.mkdir(parents=True, exist_ok=True); t = p.with_name(p.name + ".new"); torch.save(x, t); t.replace(p)
def age(p): return p.stat().st_mtime if p.exists() else 0
def say(*a): print(*a, flush=True)
def half(m): return m.eval().to(dev, torch.float16) if dev != "cpu" else m.eval()         # a teacher that calculates in 16 bits: on a Mac four times as fast as autocast


END = float("inf")          # set by --minutes


class More(Exception):
    """The time is up and everything needed is saved; the same command goes on later."""


def up(): return time.time() > END
def memory(): return torch.mps.driver_allocated_memory() / 1e9 if dev == "mps" else 0.


def pause():
    if up(): raise More


def place(a, use): """The folder of a version."""; return HOME / (f"{use}_{a.name}" if a.name else use)
def finished(a, use): """The folder of its finished files."""; return a.out or place(a, use)


# ---------------------------------------------------------------- the network

class Look(torch.nn.Module):
    def __init__(self, tags=1, titles=1, d=384, merge=3):
        super().__init__(); L, blocks = torch.nn.Linear, lambda k: torch.nn.ModuleList(Block(d, d // 64) for _ in k)
        self.cls = torch.nn.Parameter(torch.zeros(1, 1, d)); self.pos = torch.nn.Parameter(torch.zeros(1, 257, d)); self.patch = torch.nn.Conv2d(3, d, 14, 14)
        self.early, self.mid, self.last, self.norm = blocks(EARLY), blocks(MID), blocks(LAST), torch.nn.LayerNorm(d, 1e-6)
        self.vector = L(2 * d, 768); self.more = torch.nn.Sequential(L(2 * d, 512), torch.nn.GELU(), L(512, 768)); self.crop = L(2 * d, d)        # SigLIP's overall vector and DINOv2's
        self.vector_mean, self.crop_mean = L(2 * d, 768), L(2 * d, d)          # only for training: the average vectors of the teachers
        self.task, self.task_norm = blocks(LAST), torch.nn.LayerNorm(d, 1e-6); self.sizes = 512, tags, titles; self.answer = L(8 * d, sum(self.sizes)); self.drop = 0.
        torch.nn.init.zeros_(self.more[2].weight); torch.nn.init.zeros_(self.more[2].bias); self.merge = 3; merge != 3 and self.later(merge)

    def later(self, merge): self.merge = int(merge); self.register_buffer("merged", torch.tensor(float(merge)))        # 2 x 2 places are merged after 6 or 9 blocks instead of 3: nearer to DINOv2, slower. It is written in the file, so whoever loads the weights gets the right network

    def load_state_dict(self, state, *a, **k): "merged" in state and self.later(state["merged"]); return super().load_state_dict(state, *a, **k)

    def start(self, x):
        """x: (views, 3, 224, 224), 0 to 255. (views, 65, 384) for both ends."""
        x = (x.float() / 255 - x.new_tensor([.485, .456, .406], dtype=torch.float32).view(3, 1, 1)) / x.new_tensor([.229, .224, .225], dtype=torch.float32).view(3, 1, 1)
        x = self.patch(x.to(self.patch.weight.dtype)).flatten(2).transpose(1, 2); x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1) + self.pos
        for i, b in enumerate([*self.early, *self.mid]):
            if i == self.merge: x = Net.merge(x)
            x = b(x)
        return Net.merge(x) if self.merge == 9 else x

    def summary(self, h):
        for b in self.last: h = b(h)
        h = self.norm(h); return torch.cat([h[:, 0], h[:, 1:].mean(1)], 1)

    def general(self, g):
        """Per view, length 1: SigLIP's overall vector, its average vector, DINOv2's overall and average vector."""
        g = g.float(); return [F.normalize(y, dim=1) for y in (self.vector(g) + self.more(g), self.vector_mean(g), self.crop(g), self.crop_mean(g))]

    def tasks(self, h, g):
        """h: (pictures, 2 views, 65, 384), g: (pictures, 2, 768) from summary. Theme vector of length 1, and what speaks for each tag and each title (before the sigmoid)."""
        b = h.shape[0]; h = h.flatten(0, 1)
        for l in self.task: h = l(h)
        h = self.task_norm(h); part = lambda a: F.normalize(a, dim=-1); d = h.shape[-1]
        f = torch.cat([part(h[:, 0].float()), part(h[:, 1:].mean(1).float())], 1).reshape(b, -1); g = torch.cat([part(g[..., :d].float()), part(g[..., d:].float())], -1).reshape(b, -1)
        y = self.answer(F.dropout(8 * torch.cat([f, g], 1), self.drop, self.training)); t, a, c = y.split(self.sizes, 1)
        return torch.cat([part(t[:, :256]), part(t[:, 256:])], 1) / 2 ** .5, a, c


class Light:
    """A copy of the student that calculates in 16 bits, except for its last layers. On a Mac this is several times as fast as autocast. The real weights stay as they are and learn from the gradients of the copy."""
    SCALE = 256.            # 16 bits round tiny gradients to zero
    def __init__(self, net, exact=False):
        self.net = net; self.copy = w = copy.deepcopy(net)
        if dev != "cpu" and not exact:
            for m in (w.patch, w.early, w.mid, w.last, w.norm, w.task, w.task_norm): m.to(torch.float16)
            for p in (w.cls, w.pos): p.data = p.data.half()
        self.pairs = [(a, b) for a, b in zip(net.parameters(), w.parameters()) if a.requires_grad]

    @torch.no_grad()
    def fetch(self): torch._foreach_copy_([b for _, b in self.pairs], [a for a, _ in self.pairs]); return self.copy

    def learn(self, loss, opt):
        """One step of the real weights. Nothing here waits for the GPU, which matters when others use it too. Returns 1 if a number got too large and the step was left out."""
        for a, b in self.pairs: b.grad = None
        (self.SCALE * loss).backward(); mine = [a for a, b in self.pairs if b.grad is not None]
        for a, b in self.pairs: a.grad = b.grad.float().div_(self.SCALE) if b.grad is not None else None
        ok = torch.isfinite(torch.nn.utils.clip_grad_norm_(mine, 1.))
        for a in mine: a.grad = torch.where(ok, a.grad, 0.)
        opt.step(); return (~ok).float()


class Out(torch.nn.Module):
    """What the .onnx file does. x: the two views of one picture, then as many parts of it as wanted, whole numbers 0 to 255."""
    def __init__(self, net): super().__init__(); self.net = net

    def forward(self, x):
        h = self.net.start(x); g = self.net.summary(h); v, _, c, _ = self.net.general(g); t, a, b = self.net.tasks(h[:2][None], g[:2][None])
        return v, t[0], c[1], a[0].sigmoid(), b[0].sigmoid()


def fresh(merge=3):
    """The student before training: blocks of DINOv2-small, and copies of the last ones for the task end."""
    old = ts.backbone("small"); net = Look(merge=merge); net.cls.data, net.pos.data = old.cls.data, old.pos.data; net.patch.load_state_dict(old.patch.state_dict())
    for new, k in ((net.early, EARLY), (net.mid, MID), (net.last, LAST), (net.task, LAST)):
        for b, i in zip(new, k): b.load_state_dict(old.blocks[i].state_dict())
    for n in (net.norm, net.task_norm): n.load_state_dict(old.norm.state_dict())
    return net


# ---------------------------------------------------------------- pictures

def meta(): return read(DATA / "meta.json")


def labelled(folder, split, name):
    """Boxes of a label file, as fractions x0, y0, x1, y1 and a confidence of 1."""
    f = folder / "labels" / split / f"{Path(name).stem}.txt"; rows = [list(map(float, l.split()))[1:5] for l in f.read_text().splitlines() if l.strip()] if f.exists() else []
    return [[x - w / 2, y - h / 2, x + w / 2, y + h / 2, 1.] for x, y, w, h in rows]


def sources(part):
    """[file, kind, boxes] of every picture of one split (train, val or test), and of the generated ones that were made from this split only."""
    if part == "dream": return [[str(f), "dream", []] for f in sorted((HOME / "dream").glob("*.jpg"))]
    m = meta(); found = read(HOME / "boxes.json"); test = {n for n, v in m.items() if v["split"] == "test"}; groups = {str(m[n]["group"]) for n in test}; out = []
    def clean(n, v, d):
        if part != "test" and (n in test and d == DATA or v.get("src") in test or str(v.get("group")) in groups): sys.exit(f"{d.name}/{n} comes from a test picture")
        return n
    for n, v in m.items():
        if v["split"] != part: continue
        clean(n, v, DATA); real = v["kind"] != "synth"; kind = "synth" if not real else "naiwa" if v["kind"].startswith("naiwa") else "other"
        if real and n not in found: sys.exit("run the step boxes first")
        out.append([str(DATA / "images" / part / n), kind, found[n] if real else labelled(DATA, part, n)])
    if part != "train":         # screenshots, collages, animals and crowds made from this split's pictures
        for d in (ROOT / "dataset_gallery", ROOT / "dataset_hard", ROOT / "dataset_animals"):
            for n, v in read(d / "meta.json").items():
                if v["split"] == part: clean(n, v, d); assert v.get("src") not in m or m[v["src"]]["split"] == part, n; out.append([str(d / "images" / part / n), "extra", labelled(d, part, n)])
    if SMALL: r = random.Random(1); out = [o for k in ("naiwa", "other", "synth", "extra") for o in r.sample([o for o in out if o[1] == k], min(sum(o[1] == k for o in out), 10 if k == "naiwa" else 2))]
    return out


def boxes():
    """What the teachers' detector finds in each real picture. The same rule as gallery_check.Checker."""
    from gallery_check import Checker
    path = HOME / "boxes.json"; done = read(path) if path.exists() else {}; m = meta(); todo = [n for n, v in m.items() if v["kind"] != "synth" and n not in done]; say(f"boxes: {len(done)} pictures done, {len(todo)} to do")
    if not todo: return
    if SMALL: done = {n: [b[:5] for b in labelled(DATA, m[n]["split"], n)] for n in todo}; return write(path, done)      # quick, and good enough for a trial
    ck = Checker(); ck.model.overrides["device"] = dev; t = time.time()
    for i, n in enumerate(todo, 1):
        done[n] = ck.check(DATA / "images" / m[n]["split"] / n)["boxes"]
        if i % 400 == 0 or i == len(todo) or up(): write(path, done); say(f"  {i} of {len(todo)}, {time.time() - t:.0f} s"); i < len(todo) and pause()


NOT_LETTERS = re.compile("wingding|webding|symbol|dingbat|braille|emoji|lastresort|ornament|adtnumeric|keyboard|camera|nastaliq|khmer|lao|myanmar|bodoni orn|gb18030", re.I)


def fonts():
    """(fonts for Latin letters, fonts that also have Chinese)."""
    path = HOME / "fonts.json"
    if path.exists(): return read(path)
    latin, chinese = [], []; files = [f for d in ("/System/Library/Fonts", "/Library/Fonts", "/System/Library/AssetsV2", "/usr/share/fonts", "C:/Windows/Fonts") if Path(d).exists() for f in sorted(Path(d).rglob("*")) if f.suffix.lower() in (".ttf", ".ttc", ".otf")]
    for f in files:
        if NOT_LETTERS.search(f.stem): continue
        try: font = ImageFont.truetype(str(f), 40); look = lambda c: (font.getmask(c).size, bytes(font.getmask(c))); none = look("\uffff"); has = lambda s: all(look(c) != none and font.getmask(c).getbbox() for c in s) and len({look(c) for c in s}) == len(s)
        except Exception: continue
        try:
            if has("adeKNs"): latin.append(str(f)); chinese += [str(f)] * has("蛙微抖团华")
        except Exception: continue
    if not latin: sys.exit("no fonts found")
    write(path, [latin, chinese or latin]); return [latin, chinese or latin]


@functools.lru_cache(4096)
def covers(font, word):
    """Has this font all letters of the word?"""
    f = ImageFont.truetype(font, 40); none = (f.getmask("\uffff").size, bytes(f.getmask("\uffff"))); return all((f.getmask(c).size, bytes(f.getmask(c))) != none for c in word if c != " ")


def font_for(word, letters, rng):
    """A font that can write the word."""
    pool = letters[1] if re.search("[\u3000-\u9fff]", word) else letters[0]; some = rng.sample(pool, min(8, len(pool))); return next((f for f in some if covers(f, word)), some[0])


def vocabulary():
    """(words that stand on brands and characters, everyday words)."""
    names = [v for n, i in read(ROOT / "data/tag_names.json").items() if i["kind"] in ("品牌", "角色") for v in {n, *re.findall(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff]+", i["text"][-1].split("cosplaying ")[-1])} if v.strip()]
    plain = [w for k, v in read(ROOT / "data/search_words.json").items() for w in [k, *v] if 1 < len(w) < 15]; return sorted({n.strip() for n in names}), sorted(set(plain))


def written(im, rng, boxes, word, font):
    """The picture with a word on it, most often on the body of 奶蛙 like a print on a shirt, and where the word is."""
    word = rng.choice([str, str, str.upper, str.title])(word); f = ImageFont.truetype(font, 110); e = rng.choice([0, 0, 0, 4, 8]); box = f.getbbox(word, stroke_width=e); w, h = max(8, box[2] - box[0]), max(8, box[3] - box[1]); pad = rng.choice([4, 4, 24])
    colour = lambda: rng.choice([(255, 255, 255), (0, 0, 0), (20, 20, 20), (230, 30, 40), tuple(rng.randrange(256) for _ in range(3))]); a = colour(); b = colour()
    while sum(abs(p - q) for p, q in zip(a, b)) < 200: b = tuple(rng.randrange(256) for _ in range(3))
    layer = Image.new("RGBA", (w + 2 * pad, h + 2 * pad), (*b, 255 if pad > 4 else 0)); ImageDraw.Draw(layer).text((pad - box[0], pad - box[1]), word, font=f, fill=(*a, 255), stroke_width=e, stroke_fill=(*b, 255))
    W, H = im.size
    if boxes and rng.random() < .7: x0, y0, x1, y1 = (v * s for v, s in zip(rng.choice(boxes)[:4], (W, H, W, H))); cx, cy, room = (x0 + x1) / 2 + rng.uniform(-.1, .1) * (x1 - x0), y0 + rng.uniform(.5, .85) * (y1 - y0), (x1 - x0) * rng.uniform(.25, .8)
    else: cx, cy, room = rng.uniform(.15, .85) * W, rng.uniform(.1, .9) * H, W * rng.uniform(.15, .8)
    k = max(room, 24) / layer.width; k = min(k, .5 * H / layer.height); layer = layer.resize((max(12, int(layer.width * k)), max(8, int(layer.height * k))), Image.LANCZOS)
    if rng.random() < .6: layer = layer.rotate(rng.gauss(0, 9), Image.BICUBIC, expand=True)
    if rng.random() < .3: layer.putalpha(layer.getchannel("A").point(lambda v, s=rng.uniform(.7, 1): int(v * s)))
    x, y = int(min(max(cx - layer.width / 2, 0), max(0, W - layer.width))), int(min(max(cy - layer.height / 2, 0), max(0, H - layer.height))); im = im.copy(); im.paste(layer, (x, y), layer); return im, (x, y, x + layer.width, y + layer.height)


def worse(im, rng, mirror=.5):
    """What happens to pictures on their way through the internet: other light, small copies, compression, borders, captions."""
    u = rng.uniform
    if rng.random() < mirror: im = ImageOps.mirror(im)
    if rng.random() < .1: im = im.rotate(u(-15, 15), Image.BICUBIC, expand=False, fillcolor=tuple(rng.randrange(256) for _ in range(3)))
    if rng.random() < .5: a = np.asarray(im, np.float32) * u(.55, 1.35) * np.array([u(.8, 1.2) for _ in range(3)], np.float32) + u(-20, 20); im = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    if rng.random() < .06: im = ImageOps.grayscale(im).convert("RGB")
    if rng.random() < .3: k = u(40, 150) / max(im.size); im = im.resize((max(8, int(im.width * k)), max(8, int(im.height * k))), rng.choice([Image.BILINEAR, Image.LANCZOS, Image.NEAREST])) if k < 1 else im
    if rng.random() < .1: im = im.filter(ImageFilter.GaussianBlur(u(.3, .012 * max(im.size) + .4)))
    if rng.random() < .15: k = u(.05, .5); w, h = im.size; b = Image.new("RGB", (int(w * (1 + k * u(0, 1))) + 1, int(h * (1 + k)) + 1), rng.choice([(255, 255, 255), (0, 0, 0), tuple(rng.randrange(256) for _ in range(3))])); b.paste(im, (int(u(0, b.width - w)), int(u(0, b.height - h)))); im = b
    if rng.random() < .3: im = Image.fromarray(cv2.imdecode(cv2.imencode(".jpg", np.asarray(im), [cv2.IMWRITE_JPEG_QUALITY, rng.randrange(12, 80)])[1], cv2.IMREAD_COLOR))
    return im


def square(im): return np.asarray(im.resize((224, 224), Image.BICUBIC), np.uint8).transpose(2, 0, 1)


def part_of(im, rng, boxes):
    """A random part: like a tile, like the 奶蛙 part, or anything."""
    w, h = im.size; r = rng.random()
    if r < .25 and boxes: b = rng.choice(boxes); x0, y0, x1, y1 = (v + rng.uniform(-.12, .12) * (b[2] - b[0] if i % 2 == 0 else b[3] - b[1]) for i, v in enumerate(b[:4]))
    else:
        s = rng.choice([.45, .675]) if r < .45 else rng.uniform(.25, 1); a = 1 if r < .45 else rng.uniform(.75, 1.33); p, q = min(1, s * a), min(1, s / a); x0, y0 = rng.uniform(0, 1 - p), rng.uniform(0, 1 - q); x1, y1 = x0 + p, y0 + q
    x0, y0 = int(min(max(x0, 0), .95) * w), int(min(max(y0, 0), .95) * h); return im.crop((x0, y0, max(x0 + 8, int(min(x1, 1) * w)), max(y0 + 8, int(min(y1, 1) * h))))


def crop_list(im, kind, boxes, count, rng, other, words, letters, exact=True, mix=.2):
    """`count` squares of one picture. other: opens another picture of the same split, for mixtures, which teach a student a lot about its teacher. exact: the first ones are the exact views. mix: how many are mixtures."""
    out = []
    if kind == "words":
        for _ in range(count):
            word = rng.choice(words[0] if rng.random() < .65 else words[1]); font = font_for(word, letters, rng)
            base = im if rng.random() < .8 else Image.new("RGB", (400, 400), tuple(rng.randrange(256) for _ in range(3))); new, (x0, y0, x1, y1) = written(base, rng, boxes, word, font)
            if rng.random() < .75: s = max(x1 - x0, y1 - y0) * rng.uniform(1.05, 3.5); cx, cy = (x0 + x1) / 2 + rng.uniform(-.2, .2) * s, (y0 + y1) / 2 + rng.uniform(-.2, .2) * s; W, H = new.size; new = new.crop((int(max(0, cx - s / 2)), int(max(0, cy - s / 2)), int(min(W, max(cx + s / 2, 16))), int(min(H, max(cy + s / 2, 16)))))
            out.append(square(worse(new, rng, .1) if rng.random() < .35 else new))
        return out
    if exact: exact = [*views(im, boxes).numpy(), *tiles(im).numpy()[1:]] if kind == "naiwa" else [square(im)]; out = exact[:count]
    while len(out) < count:
        a = part_of(im, rng, boxes) if rng.random() < .8 else im; r = rng.random()
        if r < mix / 2: b = other(); k = rng.uniform(.3, .7); out.append((k * square(worse(a, rng)) + (1 - k) * square(part_of(b, rng, []))).astype(np.uint8)); continue
        if r < mix: b = square(other()); a = square(worse(a, rng)).copy(); x, y = rng.randrange(20, 190), rng.randrange(20, 190); at = rng.choice([np.s_[:, :y], np.s_[:, :, :x], np.s_[:, y:, x:], np.s_[:, :y, x:]]); a[at] = b[at]; out.append(a); continue
        out.append(square(worse(a, rng) if rng.random() < .8 else a))
    return out


# ---------------------------------------------------------------- stage 1: crops, answers, training

def crop_work(job):
    """One worker's picture: makes its crops and writes them where they belong."""
    global STORE
    part, i, file, kind, box, first, count, others, words, letters = job; key = f"{part}/{i}"
    if STORE.get("part") != part: STORE = dict(part=part, x=np.lib.format.open_memmap(HOME / f"crops/{part}_x.npy", "r+"))
    rng = random.Random(key)
    def small(f):
        im = open_picture(f); im.thumbnail((1200, 1200), Image.BICUBIC); return im
    im = open_picture(file)
    if kind == "words": im.thumbnail((1200, 1200), Image.BICUBIC)
    STORE["x"][first:first + count] = np.stack(crop_list(im, kind, box, count, rng, lambda: small(rng.choice(others)), words, letters)); return i


STORE = {}


def make_crops(part):
    """crops/PART_x.npy: the squares; crops/PART.json: where each picture's squares are."""
    from multiprocessing import get_context
    d = HOME / "crops"; d.mkdir(parents=True, exist_ok=True); path = d / f"{part}.json"
    if path.exists() and (d / f"{part}_done").exists(): return say(f"crops of {part}: done")
    rows = sources(part)
    if not rows: return say(f"crops of {part}: no pictures")
    rows += [[f, "words", b] for f, k, b in rows if k in ("naiwa", "other")]; count = [COUNT[k] for _, k, _ in rows]; first = np.cumsum([0] + count).tolist(); letters = fonts()
    if part == "val": letters = [l[::6] for l in letters]         # val words are written in fonts that training never uses
    else: letters = [[f for i, f in enumerate(l) if i % 6] or l for l in letters]
    words = vocabulary(); x = d / f"{part}_x.npy"; log = d / f"{part}_log"; done = set(map(int, log.read_text().split())) if path.exists() and x.exists() and log.exists() else set()
    if not done: log.write_text(""); np.lib.format.open_memmap(x, "w+", np.uint8, (first[-1], 3, 224, 224)).flush(); write(path, dict(rows=[r[:2] for r in rows], first=first))
    rng = random.Random(part); pool = [r[0] for r in rows if r[1] != "words"]; jobs = [(part, i, f, k, b, first[i], count[i], rng.sample(pool, min(6, len(pool))), words, letters) for i, (f, k, b) in enumerate(rows) if i not in done]
    say(f"crops of {part}: {first[-1]} from {len(rows)} pictures, {len(jobs)} pictures to do; {x.stat().st_size / 1e9:.1f} GB"); t = time.time()
    with get_context("spawn").Pool(3) as p, open(log, "a") as out:
        for n, i in enumerate(p.imap_unordered(crop_work, jobs, 4), 1):
            out.write(f"{i}\n")
            if n % 1000 == 0 or n == len(jobs) or up(): out.flush(); say(f"  {n} of {len(jobs)} pictures, {time.time() - t:.0f} s"); n < len(jobs) and pause()
    (d / f"{part}_done").write_text("")


GENERAL = """dog, cat, cow, horse, sheep, rabbit, tiger, lion, bear, panda, monkey, elephant, duck, chicken, penguin, fish, frog, turtle, snake, dinosaur, dragon, bird, butterfly, man, woman, child, baby, crowd, face, hand, eyes, mouth, statue, robot, doll, snowman, apple, banana, pear, egg, bread, hamburger, pizza, cake, ice cream, noodles, rice,
coffee, tea, beer, bottle, cup, lamp, chair, sofa, bed, table, book, phone, laptop, camera, guitar, piano, bag, shoe, hat, umbrella, ball, flower, tree, cloud, rock, house, tower, bridge, street, car, bus, train, airplane, boat, bicycle, rocket, letter, number, logo, sign, poster, screenshot, comic, painting, drawing, sculpture, photo of the sea, forest, desert, mountain, city at night, rain, snow,
fire, moon, stars, sunset, kitchen, office, classroom, gym, stage, bathroom, garden, temple, museum, police officer, doctor, cook, soldier, king, queen, monk, angel, devil, ghost, wizard, pirate, clown, superhero, dancer, singer, athlete, bride, suit, dress, hoodie, sunglasses, crown, sword, gun, flag, money, gift, heart, christmas tree, lantern, fireworks, text on a white background, chinese characters""".replace("\n", " ").split(", ")


@torch.no_grad()
def say_texts(whole):
    """SigLIP's vectors of many phrases. The student must place pictures correctly along these directions, above all along the names."""
    path = HOME / "texts.pt"
    if path.exists(): return
    from transformers import AutoTokenizer
    from tag import ENCODER, REVISION
    tok = AutoTokenizer.from_pretrained(ENCODER, revision=REVISION); names = [t for i in read(ROOT / "data/tag_names.json").values() for t in i["text"]]; titles = [t for v in read(ROOT / "data/collection_titles.json").values() for t in v]
    texts = [t.lower() for t in names + titles + [f"a photo of a {g}" for g in GENERAL]]; one = next(whole.parameters()).device; out = []
    for i in range(0, len(texts), 64): out.append(F.normalize(whole.get_text_features(**{k: v.to(one) for k, v in tok(texts[i:i + 64], padding="max_length", max_length=64, truncation=True, return_tensors="pt").items()}).pooler_output.float(), dim=1).cpu())
    keep(path, dict(texts=texts, x=torch.cat(out)))


@torch.no_grad()
def ask(vision, x):
    """tag.encode for a SigLIP in 16 bits."""
    kind = next(vision.parameters()).dtype; return encode(SimpleNamespace(embeddings=lambda y: vision.embeddings(y.to(kind)), encoder=vision.encoder, post_layernorm=vision.post_layernorm, head=vision.head), x.to(dev))


@torch.no_grad()
def answers(parts):
    """crops/PART_sig.npy and PART_dino.npy: each teacher's overall and average vector, length 1 each, for every crop."""
    d = HOME / "crops"; todo = [p for p in parts if (d / f"{p}.json").exists() and not (d / f"{p}_answered").exists()]
    if not todo and (HOME / "texts.pt").exists(): return say("answers: done")
    whole = siglip().to(dev); say_texts(whole); vision = half(whole.vision_model); del whole; dino = half(ts.backbone("small"))
    for p in todo:
        x = np.load(d / f"{p}_x.npy", mmap_mode="r"); n = len(x); log = d / f"{p}_at"; at = int(log.read_text()) if log.exists() else 0; out = [np.lib.format.open_memmap(d / f"{p}_{k}.npy", "r+" if at else "w+", np.float16, (n, s)) for k, s in (("sig", 1536), ("dino", 768))]; t = time.time(); start = at
        while at < n:
            b = torch.from_numpy(np.array(x[at:at + 64])); b = torch.cat([b, b[-1:]]) if len(b) % 2 else b; m = min(64, n - at)
            f = ask(vision, b[None])[1][0].float(); g = dino.plain(dino.early(b.to(dev, next(dino.parameters()).dtype))).float().view(len(b), -1)
            out[0][at:at + m], out[1][at:at + m] = f[:m].cpu().numpy(), g[:m].cpu().numpy(); at += m
            if at // 64 % 100 == 0 or at == n or up(): [o.flush() for o in out]; log.write_text(str(at)); say(f"answers for {p}: {at} of {n}, {(at - start) / (time.time() - t):.0f} per second"); at < n and pause()
        (d / f"{p}_answered").write_text("")


class Crops:
    """All crops of some parts, with their answers, as one long list on disk."""
    def __init__(self, parts):
        d = HOME / "crops"; parts = [p for p in parts if (d / f"{p}_answered").exists()]; self.x, self.sig, self.dino = ([np.load(d / f"{p}_{k}.npy", mmap_mode="r") for p in parts] for k in ("x", "sig", "dino")); self.start = np.cumsum([0] + [len(x) for x in self.x]); self.n = int(self.start[-1])
        self.kind = np.concatenate([np.repeat([r[1] for r in j["rows"]], np.diff(j["first"])) for p in parts for j in [read(d / f"{p}.json")]]); self.nth = np.concatenate([np.arange(b - a) for p in parts for j in [read(d / f"{p}.json")] for a, b in zip(j["first"], j["first"][1:])])

    def get(self, i, *keys):
        i = np.sort(i); w = np.searchsorted(self.start, i, "right") - 1; out = []
        for k in keys: s = getattr(self, k); out.append(torch.from_numpy(np.stack([s[p][j - self.start[p]] for p, j in zip(w, i)])))
        return out


class Goal(torch.nn.Module):
    """How far a vector is from the teacher's. 1 = no better than always saying the average. Measured three ways: plainly, with small differences counting more, and along the texts."""
    def __init__(self, t, texts=None):
        super().__init__(); t = t.float(); c = t - t.mean(0); lam, v = torch.linalg.eigh(c.T.double() @ c.double() / len(c)); P = (v * lam.clamp(min=float(lam.max()) * 1e-5) ** -.25).float()
        self.register_buffer("mean", t.mean(0)); self.register_buffer("all", c.square().sum(1).mean()); self.register_buffer("P", P / (c @ P).square().sum(1).mean() ** .5); self.register_buffer("T", (texts.T / (c @ texts.T).std(0) / len(texts) ** .5) if texts is not None else P[:, :0])

    def forward(self, s, t): e = s - t; return e.square().sum(1).mean() / self.all, (e @ self.P).square().sum(1).mean(), (e @ self.T).square().sum(1).mean()


def split_answers(sig, dino): return [t.float() for t in (sig[:, :768], sig[:, 768:], dino[:, :384], dino[:, 384:])]


WEIGHTS = 1., .5, .7, .4      # SigLIP's overall and average vector, DINOv2's


def general_loss(net, goals, x, sig, dino):
    out = net.general(net.summary(net.start(x))); parts = [g(s, t) for g, s, t in zip(goals, out, split_answers(sig, dino))]
    return sum(w * (p[0] + p[1]) / 2 for w, p in zip(WEIGHTS, parts)) + parts[0][2], torch.stack([parts[0][0], parts[0][2], parts[2][0]]).detach()


@torch.no_grad()
def general_check(net, data, goals, n=500):
    """Unexplained part of the teachers' answers on pictures stage 1 has not seen, for the exact views of 奶蛙 pictures, for words, and for the rest."""
    net = Light(net).copy; rng = np.random.default_rng(0); out = {}
    for name, ok in (("奶蛙", (data.kind == "naiwa") & (data.nth < 15)), ("words", data.kind == "words"), ("other", (data.kind != "naiwa") & (data.kind != "words"))):
        i = np.where(ok)[0]; i = rng.permutation(i)[:n]; got = []
        if not len(i): continue
        for k in range(0, len(i), 64):
            x, s, d = data.get(i[k:k + 64], "x", "sig", "dino"); x, s, d = x.to(dev), s.to(dev), d.to(dev)
            o = net.general(net.summary(net.start(x))); t = split_answers(s, d); a = [g(p, q) for g, p, q in zip(goals, o, t)]; got.append([len(x) * float(v) for v in (a[0][0], a[0][2], a[2][0], F.cosine_similarity(o[0], t[0]).mean())])
        out[name] = (np.sum(got, 0) / len(i)).round(3).tolist()
    return out


@torch.no_grad()
def first_heads(net, data, goals):
    """The linear layers start from the best answer that needs no training."""
    i = np.random.default_rng(0).permutation(data.n)[:300 if SMALL else 4000]; G, S = [], []; fast = Light(net).copy
    for k in range(0, len(i), 64): x, s, d = data.get(i[k:k + 64], "x", "sig", "dino"); G.append(fast.summary(fast.start(x.to(dev))).float().cpu()); S.append(torch.cat([s, d], 1).float())
    G, S = torch.cat(G).double(), torch.cat(S).double(); m, n = G.mean(0), S.mean(0); k = len(G) * 4 // 5; size = (G - m).square().sum(0).mean() * torch.eye(G.shape[1], dtype=G.dtype); solve = lambda A, B, calm: torch.linalg.solve(A.T @ A + calm * size, A.T @ B).T
    calm = min((.003, .01, .03, .1, .3, 1, 3), key=lambda c: float((S[k:] - n - (G[k:] - m) @ solve(G[:k] - m, S[:k] - n, c).T).square().sum())); W = solve(G - m, S - n, calm); b = n - W @ m      # calm: how careful it has to be, chosen on a fifth of the crops
    for l, (a, z) in ((net.vector, (0, 768)), (net.vector_mean, (768, 1536)), (net.crop, (1536, 1920)), (net.crop_mean, (1920, 2304))): l.weight.copy_(30 * W[a:z].float()); l.bias.copy_(30 * b[a:z].float())      # the length does not matter, but with a short vector every step of training would be a big one


def ahead(make, n=3):
    """Prepares the next batches in the background."""
    q = queue.Queue(n)
    def work():
        try:
            for b in make: q.put(b)
            q.put(None)
        except Exception as e: q.put(e)
    threading.Thread(target=work, daemon=True).start()
    while (b := q.get()) is not None:
        if isinstance(b, Exception): raise b
        yield b


def shaken(x):
    """The crops a little lighter or darker, so that none is ever seen twice. Moving them would be wrong: even one hundredth of the width changes a tenth of what SigLIP says."""
    u = lambda: torch.rand(len(x), 1, 1, 1, device=x.device) * .12 - .06; return (x.float() * (1 + u()) + 100 * u()).clamp(0, 255)


def general(a, use):
    """Stage 1. The learning rate follows the number of steps, which is kept when the training goes on after a stop."""
    out = HOME / use; out.mkdir(parents=True, exist_ok=True); final, path = out / "general.pt", out / "general_last.pt"
    first = HOME / "test" / "general.pt"
    if final.exists() and not a.fresh and (use == "test" or age(final) > age(first)): return say(f"general network for {use}: done")
    go_on = use == "use" and first.exists(); state = torch.load(path, map_location="cpu", weights_only=True) if path.exists() and not a.fresh else None
    if use == "use" and not go_on and not state: sys.exit("the general network of --for test comes first")
    learn = ["train", "dream"] if use == "test" else ["train", "val", "test", "dream"]; data, val = Crops(learn), Crops(["val"]); torch.manual_seed(0); say(f"stage 1 for {use}: {data.n} crops {dict(Counter(data.kind.tolist()))}"); size = 16 if SMALL else a.batch; round_ = max(data.n // size, 1); at, before = 0, 0.; steps = 40 if SMALL else int(round_ * (a.rounds or ROUNDS[use]))
    s, d = data.get(np.random.default_rng(1).permutation(data.n)[:12000], "sig", "dino"); texts = torch.load(HOME / "texts.pt", weights_only=True)["x"].float(); goals = torch.nn.ModuleList(Goal(t, texts if i == 0 else None) for i, t in enumerate(split_answers(s, d))).to(dev)
    net = Look()
    if state: net.load_state_dict(state["net"])
    elif go_on: net.load_state_dict({k: v.float() for k, v in torch.load(first, weights_only=True).items()})
    else: net = fresh().to(dev); first_heads(net, data, goals)
    net = net.to(dev).train(); [p.requires_grad_(False) for n, p in net.named_parameters() if n.startswith(("task", "answer"))]; ema = copy.deepcopy(net); ends = "vector", "more", "crop", "vector_mean", "crop_mean"; body, heads = ([p for n, p in net.named_parameters() if p.requires_grad and (n.split(".")[0] in ends) == e] for e in (False, True))
    decay = lambda ps, lr: [dict(params=[p for p in ps if p.ndim > 1], lr=lr, weight_decay=.03), dict(params=[p for p in ps if p.ndim < 2], lr=lr, weight_decay=0.)]; rate = (2e-4 if go_on else 4e-4) * (size / 128) ** .5
    opt = torch.optim.AdamW(decay(body, rate) + decay(heads, 2.5 * rate), betas=(.9, .98)); base = [g["lr"] for g in opt.param_groups]; warm = 5 if SMALL else 500; work = Light(net, a.exact)
    if state: opt.load_state_dict(state["opt"]); ema.load_state_dict(state["ema"]); at, steps, before = state["at"], state["steps"], state["minutes"]; say(f"going on at step {at} of {steps}, after {before:.0f} min")
    del state; say(f"{steps} steps of {size} crops, {steps / round_:.1f} rounds")
    def batches():
        order = None
        for k in range(at, steps):
            r, j = divmod(k, round_); order = np.random.default_rng(100 + r).permutation(data.n) if order is None or j == 0 else order; yield data.get(order[j * size:(j + 1) * size], "x", "sig", "dino")
    minutes = lambda: before + (time.time() - clock) / 60
    def save(): keep(path, dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), at=at, steps=steps, minutes=minutes()))
    if not at: say("before training, on val:", general_check(ema, val, goals), "= unexplained SigLIP, unexplained along the texts, unexplained DINOv2, cosine with SigLIP")
    clock = saved = shown = time.time(); seen, bad, last, every = [], 0, at, 10 if SMALL else 200
    for x, s, d in ahead(batches()):
        k = min(1, (at + 1) / warm) * (.02 + .98 * .5 * (1 + math.cos(math.pi * at / steps)))
        for g, b in zip(opt.param_groups, base): g["lr"] = b * k
        loss, show = general_loss(work.fetch(), goals, shaken(x.to(dev)), s.to(dev), d.to(dev)); bad = bad + work.learn(loss, opt); at += 1
        with torch.no_grad(): m = min(.999, (1 + at) / (10 + at)); torch._foreach_lerp_([*ema.parameters()], [p.detach() for p in net.parameters()], 1 - m)
        if at % 10 == 0:
            seen.append([float(loss.detach()), *show.tolist()])
            if bad > 20: sys.exit("numbers got too large in more than 20 steps; run again with --exact to go on in full precision")
        if at % every == 0: v = np.mean(seen, 0).round(3).tolist(); say(f"step {at}/{steps}  loss {v[0]}  SigLIP {v[1]}  texts {v[2]}  DINOv2 {v[3]}  {minutes():.1f} min  {(time.time() - shown) / (at - last):.2f} s/step  {memory():.1f} GB"); shown, last, seen = time.time(), at, []
        if up() and at < steps: save(); say(f"  saved at step {at} of {steps}, {(time.time() - shown) / max(1, at - last):.2f} s/step  {memory():.1f} GB"); raise More
        if time.time() - saved > 300: save(); say(f"  saved at step {at}; val:", general_check(ema, val, goals)); saved = shown = time.time(); last = at
    say("at the end, on val" + (" (which it has learned from)" if use == "use" else "") + ":", general_check(ema, val, goals, 2000)); keep(final, {k: v.half().cpu() for k, v in ema.state_dict().items()}); path.unlink(missing_ok=True)


# ---------------------------------------------------------------- stage 1 of a version with a --name: new crops all the time

SINGLE = "screenshot", "tight_crop", "low_quality", "bad_light", "caption_cover"         # made-up pictures of gallery_set.py with one source. In its collages and small_in_scene there are more, which it did not write down


# more near-copies of val or test pictures, found by eye and not in near_copies.json: another moment of the same animation, or the same drawing or photo with other colours, clothes or words
MISSED = """aag_0047 aag_0187 aag_0188 aag_0237 aag_0238 bqb_0055 bqb_0935 bqb_1150 bqb_1153 george_0225 local_0016 local_0017
local_0057 mine_0066 mine_0376 mine_0894 mine_2883 mine_3026 nw_0147 wc_0214 wc_0215 wc_0217 wc_0219 whx_0050
whxnl_0071 whxnl_0228 whxnl_0231 whxnl_0232 whxnl_0245 whxnl_0247 whxnl_0248"""


def left_out():
    """Training pictures that show nearly the same as a val or test picture."""
    from student_detect_pictures import left_out as names
    return names() | {f"{n}.jpg" for n in MISSED.split()}


@functools.lru_cache(1)
def origins():
    """A function: which pictures of dataset_v15 are in this file? [] for a painting, None if nobody knows."""
    from student_detect_pictures import OUT, book
    m, made = meta(), book(); one = {d: read(ROOT / d / "meta.json") for d in ("dataset_gallery_train", "dataset_gallery_train11")}
    def of(f):
        f = Path(f); n, d = f.name, f.parents[2]; up = one.get("dataset_gallery_train11" if d == DATA else d.name, {}).get(n)
        if f.parent.parent == HOME and f.parent.name.startswith("dream"): return []
        if d == OUT: return made[n]["src"]
        if up: return [up["src"]] if up["kind"] in SINGLE else None
        return [n] if d == DATA and m[n]["kind"] != "synth" else None
    return of


@functools.lru_cache(1)
def learnable():
    """A function: may the version for test learn from this file? Only if all pictures in it are known, and each is of the split train, in a group without val and test pictures, and no near-copy of one."""
    m = meta(); of = origins(); held = {v["group"] for v in m.values() if v["split"] != "train"}; fine = {n for n, v in m.items() if v["split"] == "train" and v["group"] not in held} - left_out(); return lambda f: (s := of(f)) is not None and fine.issuperset(s)


def wide_rows(a, use):
    """[file, kind, boxes] of everything the lots are made of. Written once per version, so that every lot has the same size."""
    path = HOME / f"crops_{a.name}" / f"{use}.json"
    if path.exists(): return read(path)
    import shutil
    from student_detect_pictures import OUT, book
    up = ROOT / "dataset_gallery_train"; rows = [r for p in (["train"] if use == "test" else ["train", "val", "test"]) for r in sources(p)] + [[str(d / "images/train" / n), "more", labelled(d, "train", n)] for d, names in ((OUT, book()), (up, read(up / "meta.json"))) for n in list(names)[::600 if SMALL else 1]]
    also = HOME / f"dream_{a.name}_also"         # copied, because others may tidy up their folders
    for d in a.also:
        also.mkdir(parents=True, exist_ok=True); [shutil.copyfile(f, also / f"{d.name}_{f.name}") for f in sorted(d.glob("*.jpg")) if not (also / f"{d.name}_{f.name}").exists()]
    rows += [[str(f), "dream", []] for f in sorted(also.glob("*.jpg"))] + [[str(f), "dream", []] for d in ("dream", f"dream_{a.name}") for f in sorted((HOME / d).glob("????.jpg"))]; every = len(rows)
    if use == "test":
        fine = learnable(); rows = [r for r in rows if fine(r[0])]
        m, of, no = meta(), origins(), left_out(); bad = {n for n, v in m.items() if v["split"] != "train"} | set(no); groups = {m[n]["group"] for n in m if m[n]["split"] != "train"}         # the same rule once more, said the other way round
        for f, _, _ in rows: assert not bad.intersection(of(f)) and not groups.intersection(m[n]["group"] for n in of(f)), f
    say(f"version {a.name} for {use}: {len(rows)} pictures {dict(Counter(r[1] for r in rows))}" + (f"; {every - len(rows)} others are left out, because something in them is of val or test, nearly the same, or not known" if use == "test" else "")); rows += [[f, "words", b] for f, k, b in rows if k in ("naiwa", "other")]; write(path, rows); return rows


def lot_work(job):
    """One helper's picture of a lot: new parts of it, always other ones."""
    global STORE
    path, seed, i, file, kind, box, first, count, others, words, letters, mix = job
    if STORE.get("part") != path: STORE = dict(part=path, x=np.lib.format.open_memmap(path, "r+"))
    rng = random.Random(f"{seed}/{i}")
    def small(f): im = open_picture(f); im.thumbnail((1200, 1200), Image.BICUBIC); return im
    STORE["x"][first:first + count] = np.stack(crop_list(small(file), kind, box, count, rng, lambda: small(rng.choice(others)), words, letters, exact=False, mix=mix)); return i


def make_lot(d, use, k, rows, mix, helpers=3):
    """d/USE_00K_x.npy: lot number k, new crops of every picture. The same number gives the same crops."""
    from multiprocessing import get_context
    name = f"{use}_{k:03d}"; x, log, ready = (d / f"{name}_{e}" for e in ("x.npy", "log", "done"))
    if ready.exists(): return
    count = [FRESH[r[1]] for r in rows]; first = np.cumsum([0] + count).tolist(); done = set(map(int, log.read_text().split())) if x.exists() and log.exists() else set()
    if not done: log.write_text(""); np.lib.format.open_memmap(x, "w+", np.uint8, (first[-1], 3, 224, 224)).flush(); write(d / f"{name}.json", dict(rows=[r[:2] for r in rows], first=first))
    letters = [[f for i, f in enumerate(l) if i % 6] or l for l in fonts()]; words = vocabulary(); rng = random.Random(f"{d.name}/{name}"); pool = [r[0] for r in rows if r[1] != "words"]
    jobs = [(str(x), f"{d.name}/{name}", i, f, w, b, first[i], count[i], rng.sample(pool, min(6, len(pool))), words, letters, mix) for i, (f, w, b) in enumerate(rows)]; jobs = [j for j in jobs if j[2] not in done]; t = time.time()      # the dice first, so that a stop changes nothing
    with get_context("spawn").Pool(helpers, os.nice, (10,)) as p, open(log, "a") as out:
        for n, i in enumerate(p.imap_unordered(lot_work, jobs, 8), 1):
            out.write(f"{i}\n")
            if n % 500 == 0 or n == len(jobs) or up(): out.flush(); n < len(jobs) and pause()
    ready.write_text(""); say(f"  lot {k + 1} is made: {first[-1]} new crops from {len(rows)} pictures, {x.stat().st_size / 1e9:.1f} GB, {time.time() - t:.0f} s")


class Ahead(threading.Thread):
    """Makes a lot while the GPU does something else."""
    def __init__(self, *job): super().__init__(daemon=True); self.job, self.wrong = job, None; self.start()
    def run(self):
        try: make_lot(*self.job)
        except More: pass
        except BaseException as e: self.wrong = e
    def ready(self):
        self.join()
        if self.wrong: raise self.wrong


def forget(d, name): [f.unlink() for f in d.glob(f"{name}[._]*")]


def next_lot(a, use, ask=True):
    """The lot that `general` needs next, made (and answered) without it. Not needed: general does it too."""
    d = HOME / f"crops_{a.name}"; d.mkdir(parents=True, exist_ok=True); path = place(a, use) / "general_last.pt"; k = 0
    if path.exists(): s = torch.load(path, map_location="cpu", weights_only=True); k = s["at"] // s["lot"]
    make_lot(d, use, k, wide_rows(a, use), a.mix)
    if ask: answers([str(d / f"{use}_{k:03d}")])


def general_wide(a, use):
    """Stage 1 with new crops: lot after lot. Each lot is seen --passes times, the exact views of the 奶蛙 pictures once with it. The check on val is the one of `general`, with the same scale, so the numbers can be compared."""
    global END
    out = place(a, use); out.mkdir(parents=True, exist_ok=True); final, path = out / "general.pt", out / "general_last.pt"; mine = place(a, "test") / "general.pt"; d = HOME / f"crops_{a.name}"; d.mkdir(parents=True, exist_ok=True)
    if final.exists() and not a.fresh and (use == "test" or age(final) > age(mine)): return say(f"general network of {out.name}: done")
    if a.fresh: path.unlink(missing_ok=True)
    state = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None; begin = mine if use == "use" else HOME / "test/general.pt" if a.start == "first" else None
    if begin and not state and not begin.exists(): sys.exit(f"{begin} comes first")
    if begin and use == "test": say("NOT FOR A TEST SCORE: it begins with a network that has learned from near-copies of val and test pictures")
    old = ["train"] if use == "test" else ["train", "val", "test"]; need = {*old, "val", "dream"}; [make_crops(p) for p in sorted(need) if not (HOME / f"crops/{p}_done").exists()]; answers(sorted(need)); part = lambda k: str(d / f"{use}_{k:03d}"); rows = wide_rows(a, use); fine = {r[0] for r in rows if r[1] == "naiwa"}; known = Crops(old)
    names = [f for p in old for j in [read(HOME / f"crops/{p}.json")] for (f, _), n in zip(j["rows"], np.diff(j["first"])) for _ in range(n)]; exact = np.array([i for i in np.where((known.kind == "naiwa") & (known.nth < 15))[0] if names[i] in fine]); passes, size = a.passes, 16 if SMALL else a.batch; fresh_ = sum(FRESH[r[1]] for r in rows)
    each = (fresh_ + len(exact) // passes) // size; lot = each * passes; lots = int(a.rounds or (3 if SMALL else LOTS[use])); steps = lot * lots; at, before = 0, 0.; torch.manual_seed(0)
    # two scales: the one of the first version for the report, and one from these crops for the training
    first, val, texts = Crops(["train", "dream"]), Crops(["val"]), torch.load(HOME / "texts.pt", weights_only=True)["x"].float(); scale = lambda c: torch.nn.ModuleList(Goal(t, texts if i == 0 else None) for i, t in enumerate(split_answers(*c.get(np.random.default_rng(1).permutation(c.n)[:12000], "sig", "dino")))).to(dev); report = scale(first)
    say(f"stage 1 of {out.name}: {lots} lots of {fresh_} new crops {dict(Counter({w: FRESH[w] * n for w, n in Counter(r[1] for r in rows).items()}))}, each seen {passes} times, and {len(exact)} exact views once with every lot: {steps} steps of {size}")

    def answered(k):
        """Lot k, with the teachers' answers."""
        if not Path(part(k) + "_answered").exists():
            make_lot(d, use, k, rows, a.mix); pause(); answers([part(k)])
            if dev == "mps": import gc; gc.collect(); torch.mps.empty_cache()
        return Crops([*old, part(k)])
    helper = None; net = Look()
    try:
        data = answered(state["at"] // state["lot"] if state else 0) if not state or state["at"] < state["steps"] else None
        if state and state["lot"] != lot: sys.exit(f"{path} was made with lots of another size ({state['lot']} steps instead of {lot}): start again with --fresh")
        if state: steps = state["steps"]; lots = steps // lot; net.load_state_dict(state["net"]); goals = copy.deepcopy(report); goals.load_state_dict(state["goals"])
        else:
            goals = scale(Crops([part(0)]))
            if begin: net.load_state_dict({k: v.float() for k, v in torch.load(begin, weights_only=True).items()})
            else: net = fresh(a.merge).to(dev); first_heads(net, Crops([part(0)]), goals)
        net = net.to(dev).train(); [p.requires_grad_(False) for n, p in net.named_parameters() if n.startswith(("task", "answer"))]; ema = copy.deepcopy(net); ends = "vector", "more", "crop", "vector_mean", "crop_mean"; body, heads = ([p for n, p in net.named_parameters() if p.requires_grad and (n.split(".")[0] in ends) == e] for e in (False, True))
        decay = lambda ps, lr: [dict(params=[p for p in ps if p.ndim > 1], lr=lr, weight_decay=.03), dict(params=[p for p in ps if p.ndim < 2], lr=lr, weight_decay=0.)]; rate = (a.rate or (2e-4 if begin else 4e-4)) * (size / 128) ** .5
        opt = torch.optim.AdamW(decay(body, a.body * rate) + decay(heads, 2.5 * rate), betas=(.9, .98)); base = [g["lr"] for g in opt.param_groups]; warm = 5 if SMALL else min(500, steps // 20); work = Light(net, a.exact)
        if state: opt.load_state_dict(state["opt"]); ema.load_state_dict(state["ema"]); at, before = state["at"], state["minutes"]; say(f"going on at step {at} of {steps}, after {before:.0f} min")
        del state; [forget(d, f"{use}_{k:03d}") for k in range(at // lot)]; minutes = lambda: before + (time.time() - clock) / 60; clock = saved = shown = time.time(); seen, bad, last, every = [], 0, at, 10 if SMALL else 200
        def save(): keep(path, dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), goals=goals.state_dict(), at=at, steps=steps, lot=lot, minutes=minutes()))
        def batches(k, j):
            """The rest of lot k from its step j on."""
            for p in range(j // each, passes):
                own = np.concatenate([exact[p::passes], np.arange(known.n, data.n)]); own = np.random.default_rng([100, k, p]).permutation(own)
                for i in range(j - p * each if p == j // each else 0, each): yield data.get(own[i * size:(i + 1) * size], "x", "sig", "dino")
        if not at: say("before training, on val:", general_check(ema, val, report), "= unexplained SigLIP, unexplained along the texts, unexplained DINOv2, cosine with SigLIP")
        for k in range(at // lot, lots):
            data = answered(k); helper = Ahead(d, use, k + 1, rows, a.mix, 2) if k + 1 < lots else None; shown, last = time.time(), at
            for x, s, t in ahead(batches(k, at - k * lot)):
                f = min(1, (at + 1) / warm) * (.02 + .98 * .5 * (1 + math.cos(math.pi * at / steps)))
                for g, b in zip(opt.param_groups, base): g["lr"] = b * f
                loss, show = general_loss(work.fetch(), goals, shaken(x.to(dev)), s.to(dev), t.to(dev)); bad = bad + work.learn(loss, opt); at += 1
                with torch.no_grad(): m = min(.999, (1 + at) / (10 + at)); torch._foreach_lerp_([*ema.parameters()], [p.detach() for p in net.parameters()], 1 - m)
                if at % 10 == 0:
                    seen.append([float(loss.detach()), *show.tolist()])
                    if bad > 20: sys.exit("numbers got too large in more than 20 steps; run again with --exact to go on in full precision")
                if at % every == 0: v = np.mean(seen, 0).round(3).tolist(); say(f"step {at}/{steps}, lot {k + 1}, time {(at - 1 - k * lot) // each + 1}  loss {v[0]}  SigLIP {v[1]}  texts {v[2]}  DINOv2 {v[3]}  {minutes():.1f} min  {(time.time() - shown) / (at - last):.2f} s/step  {memory():.1f} GB"); shown, last, seen = time.time(), at, []
                if up() and at < steps: save(); say(f"  saved at step {at} of {steps}, {(time.time() - shown) / max(1, at - last):.2f} s/step  {memory():.1f} GB; val:", general_check(ema, val, report)); raise More
                if time.time() - saved > 300: save(); say(f"  saved at step {at}; val:", general_check(ema, val, report)); saved = shown = time.time(); last = at
            if helper: helper.ready()
            save(); data = None; forget(d, f"{use}_{k:03d}")
        say("at the end, on val" + (" (which it has learned from)" if use == "use" else "") + ":", general_check(ema, val, report), "and on more of it:", general_check(ema, val, report, 2000)); keep(final, {k: v.half().cpu() for k, v in ema.state_dict().items()}); path.unlink(missing_ok=True)
    finally:
        if helper and helper.is_alive(): END = 0; helper.join()


def paint(a): dream(a.count, where=f"dream_{a.name}", wishes=more_wishes, seed=100000) if a.name else dream(a.count)


# ---------------------------------------------------------------- stage 2: pairs of views, final answers, tasks

def keys():
    """{group: the picture of it that has labels}, the same as in the teachers' training."""
    m = meta(); return {m[n]["group"]: n for n in read(ROOT / "data/site_tags.json")}


def pair_list(part):
    """[file, kind, boxes, owner, labels fit too, versions]. owner: the labelled picture that shows the same."""
    m, key = meta(), keys(); r = random.Random(5); out = []
    if part == "words": return [[str(HOME / "words" / w["file"]), "words", w["boxes"], None, False, 1] for w in read(HOME / "words/list.json")]
    rows = sources(part); real = lambda f: m[Path(f).name]
    for f, k, b in rows:
        if k == "naiwa": own = key.get(real(f)["group"]); out.append([f, k, b, own, own is not None, VERSIONS])
        if k == "dream": out.append([f, k, b, None, False, 1])
    up = ROOT / ("dataset_gallery_train11" if part == "train" else "dataset_gallery"); um = read(up / "meta.json") if part != "dream" else {}
    for n, v in um.items():         # screenshots and the like: the same theme, but the tags may have changed
        if v["split"] == part and v["has"] == "naiwa" and v["src"] in m: assert m[v["src"]]["split"] == part, n; out.append([str(up / "images" / part / n), "upload", labelled(up, part, n), key.get(m[v["src"]]["group"]), False, 1])
    some = lambda ok, n: r.sample(l := [x for x in rows if ok(x)], min(n, len(l))); out += [[f, k, b, None, False, 1] for f, k, b in some(lambda x: x[1] == "synth" and "uptrain" not in x[0] and x[2], 300) + some(lambda x: x[1] == "other", 150 if part == "train" else 0)]
    return [o for o in out if o[1] == "naiwa"] + [o for o in out if o[1] != "naiwa"][::40] if SMALL else out


def make_words(count=300):
    """奶蛙 pictures of the split val with a brand or a character written on them, in fonts that training never uses: how often is the name found?"""
    d = HOME / "words"
    if (d / "list.json").exists(): return
    d.mkdir(parents=True, exist_ok=True); rng = random.Random(9); info = read(ROOT / "data/tag_names.json"); names = [n for n, i in info.items() if i["kind"] == "品牌"] * 2 + [n for n, i in info.items() if i["kind"] == "角色"]; base = [s for s in sources("val") if s[1] == "naiwa" and s[2]]; letters = [l[::6] for l in fonts()]; out = []
    for i in range(20 if SMALL else count):
        name = names[i % len(names)]; f, _, b = rng.choice(base); word = rng.choice(sorted({name, *re.findall(r"[\u4e00-\u9fff]+|[^\u4e00-\u9fff]+", info[name]["text"][-1].split("cosplaying ")[-1])})).strip() or name
        im = open_picture(f); im.thumbnail((1000, 1000), Image.BICUBIC); im = written(im, rng, b, word, font_for(word, letters, rng))[0]; im.save(d / f"{i:04d}.jpg", quality=93); out.append(dict(file=f"{i:04d}.jpg", name=name, word=word, boxes=b))
    write(d / "list.json", out)


def pair_views(row, others, seed, small):
    """All versions of one picture (versions, 2 views, 3, 224, 224), and its 14 tiles if they are wanted (small)."""
    f, _, b, _, _, n = row; im = open_picture(f); clean = views(im, b); out = [clean]; r = random.Random(seed)
    for v in range(1, n):
        if v == 1: out.append(clean.flip(-1)); continue
        c = [[x + r.uniform(-.05, .05) * (q[2] - q[0] if i % 2 == 0 else q[3] - q[1]) for i, x in enumerate(q[:4])] + q[4:] for q in b]; y = ts.distort(views(im, c), others, seed * 100 + v)
        if r.random() < .3: y = torch.stack([torch.from_numpy(cv2.imdecode(cv2.imencode(".jpg", x.permute(1, 2, 0).numpy(), [cv2.IMWRITE_JPEG_QUALITY, r.randrange(15, 75)])[1], cv2.IMREAD_COLOR)).permute(2, 0, 1) for x in y])
        out.append(y)
    return torch.stack(out), tiles(im) if small else None


def known_tiles(part):
    """What SigLIP said in stage 1 about the 14 tiles of each 奶蛙 picture: {file: (14, 768)}."""
    d = HOME / "crops"
    if not (d / f"{part}_answered").exists(): return {}
    j = read(d / f"{part}.json"); s = np.load(d / f"{part}_sig.npy", mmap_mode="r"); return {f: np.array(s[[a, *range(a + 2, a + 15)], :768]) for (f, k), a in zip(j["rows"], j["first"]) if k == "naiwa"}


@torch.no_grad()
def pairs(part):
    """pairs/PART_*: the views (x), what SigLIP's middle layer (mid) and its last layer (flat) say about them, and about the 14 tiles of the clean picture (tile).
    Only pictures with labels or names need real tiles; for the others the 奶蛙 part stands for all of them."""
    d = HOME / "pairs"; path = d / f"{part}.json"
    if (d / f"{part}_done").exists(): return say(f"pairs of {part}: done")
    if part == "words": make_words()
    if not path.exists(): write(path, pair_list(part))
    rows = read(path)
    if not rows: return (d / f"{part}_done").write_text("")
    first = np.cumsum([0] + [r[5] for r in rows]); n = int(first[-1]); log = d / f"{part}_at"; at = int(log.read_text()) if log.exists() else 0; store = {k: np.lib.format.open_memmap(d / f"{part}_{k}.npy", "r+" if at else "w+", t, s) for k, t, s in (("x", np.uint8, (n, 2, 3, 224, 224)), ("mid", np.float16, (n, 2, 49, 768)), ("flat", np.float16, (n, 2, 1536)), ("tile", np.float16, (len(rows), 14, 768)))}
    say(f"pairs of {part}: {n} from {len(rows)} pictures, {at} pictures done"); vision = half(siglip().vision_model); some = random.Random(3).sample(rows, min(48, len(rows)))
    with ThreadPoolExecutor(4) as ex:
        others = torch.stack(list(ex.map(lambda r: views(open_picture(r[0]), r[2]), some))); known = known_tiles(part); want = lambda r: r[1] in ("naiwa", "words") and r[0] not in known; t = time.time(); start = at
        def work():
            for i in range(at, len(rows), 8): yield i, list(ex.map(lambda j: pair_views(rows[j], others, j, want(rows[j])), range(i, min(i + 8, len(rows)))))
        for i, got in ahead(work(), 2):
            for j, (x, parts) in enumerate(got, i):
                m, f = ask(vision, x); g = ask(vision, parts[None])[1][0, :, :768].float().cpu().numpy() if parts is not None else None
                s = np.s_[first[j]:first[j + 1]]; store["x"][s], store["mid"][s], store["flat"][s], store["tile"][j] = x.numpy(), m.float().cpu().numpy(), f.float().cpu().numpy(), g if g is not None else known[rows[j][0]] if rows[j][0] in known else f[0, [0] + [1] * 13, :768].float().cpu().numpy()
            at = i + len(got)
            if at % 80 == 0 or at == len(rows) or up(): [s.flush() for s in store.values()]; log.write_text(str(at)); say(f"  {at} of {len(rows)} pictures, {(at - start) / (time.time() - t):.1f} per second") if at % 400 == 0 or at == len(rows) or up() else None; at < len(rows) and pause()
    (d / f"{part}_done").write_text("")


def behind(d, fine):
    """Which pairs have a picture as their blurred background that may not be learned from? The dice of `pairs` and of its distortions are thrown again, with a white square in place of those pictures."""
    out = np.zeros(d.n, bool)
    for p, start in zip(d.parts, d.start):
        rows = read(HOME / f"pairs/{p}.json"); some = random.Random(3).sample(rows, min(48, len(rows))); mark = torch.zeros(len(some), 1, 3, 16, 16); mark[torch.tensor([not fine(r[0]) for r in some])] = 255; x = torch.zeros(2, 3, 16, 16); first = start + np.cumsum([0] + [r[5] for r in rows])
        for j, r in enumerate(rows):
            for v in range(2, r[5]): out[first[j] + v] = not torch.equal(*(ts.distort(x, m, j * 100 + v) for m in (mark, torch.zeros_like(mark))))
    return out


class Pairs:
    """The pairs of some parts as one list. pic: number of the picture, version: 0 is the clean one."""
    def __init__(self, parts):
        d = HOME / "pairs"; self.parts = [p for p in parts if (d / f"{p}_at").exists()]; rows = {p: read(d / f"{p}.json") for p in self.parts}; self.pics = [r for p in self.parts for r in rows[p]]; self.of = np.array([p for p in self.parts for _ in rows[p]])
        n = [r[5] for r in self.pics]; self.pic = np.repeat(np.arange(len(n)), n); self.version = np.concatenate([np.arange(k) for k in n]); self.clean = (np.cumsum([0] + n)[:-1])[self.pic]; self.kind = np.array([r[1] for r in self.pics])[self.pic]
        self.name = np.array([Path(r[0]).name for r in self.pics]); self.owner = np.array([r[3] or "" for r in self.pics])[self.pic]; self.fits = np.array([bool(r[4]) for r in self.pics])[self.pic]; self.start = np.cumsum([0] + [sum(r[5] for r in rows[p]) for p in self.parts]); self.n = len(self.pic)

    def each(self, key, size=32):
        """Batches in order, from disk."""
        for p in self.parts:
            x = np.load(HOME / f"pairs/{p}_{key}.npy", mmap_mode="r")
            for i in range(0, len(x), size): yield torch.from_numpy(np.array(x[i:i + size]))

    def tiles(self): return torch.cat([torch.from_numpy(np.load(HOME / f"pairs/{p}_tile.npy")) for p in self.parts]).float()


@torch.no_grad()
def teach(parts, folder, out, first=None):
    """The teachers' final answers for all pairs: theme and crop vectors, what speaks for each tag and title (hints included), and SigLIP's vectors of both views. Kept per part in out/teach_PART.pt. first: another folder where they may be already."""
    all_ = []; vision = None
    for part in Pairs(parts).parts:
        d = Pairs([part]); cache = out / f"teach_{part}.pt"; stamp = [str(folder), d.n, *[round((folder / f"{f}.pt").stat().st_mtime) for f in ("similar", "tags", "collections")]]
        if first and (first / cache.name).exists() and (old := torch.load(first / cache.name, weights_only=True))["stamp"] == stamp: all_.append(old); continue
        if cache.exists() and (old := torch.load(cache, weights_only=True))["stamp"] == stamp: all_.append(old); continue
        pause(); say(f"asking the teachers in {folder} about {d.n} pairs of {part}"); got = dict(stamp=stamp); vision = vision or siglip().vision_model; tile = d.tiles(); pic = torch.from_numpy(d.pic)
        for key, file in (("tags", "tags"), ("titles", "collections")):
            s = torch.load(folder / f"{file}.pt", map_location="cpu", weights_only=True); top = Top(vision, len(s["words"])); top.load_state_dict({k: v.float() for k, v in s["top"].items()}); half(top); kind = top.out.weight.dtype; z = []
            for h in d.each("mid", 64):
                z.append(top(h.to(dev, kind)).float().cpu())
            plain = torch.cat([((f.float().flatten(1) - s["mean"]) / s["std"]) @ s["weight"].float() + s["bias"] for f in d.each("flat", 512)]); got[key] = (1 - s["mix"]) * torch.cat(z) + s["mix"] * plain + s.get("hint", 1.) * hint_scores(tile, s)[pic]
        s = torch.load(folder / "similar.pt", map_location="cpu", weights_only=True); net = Net(); net.load_state_dict({k: v.float() for k, v in s["net"].items()}); half(net); two = []
        for x in d.each("x", 32):
            t, c = net(x.to(dev, kind)); two.append((t.float().cpu(), c.float().cpu()))
        got["theme"], got["crop"] = (F.normalize(torch.cat(g), dim=1) for g in zip(*two)); got["views"] = torch.cat([f[..., :768].float() for f in d.each("flat", 512)]); keep(cache, got); all_.append(got)
    return {k: torch.cat([a[k] for a in all_]) for k in all_[0] if k != "stamp"}


@torch.no_grad()
def student_view(net, d, out, stamp):
    """The student's shared part for all pairs, kept on disk (h), and its general answers: summaries (G), SigLIP vectors (V) and crop vectors (C)."""
    file, notes = out / "h.npy", out / "view.pt"
    if file.exists() and notes.exists() and (old := torch.load(notes, weights_only=True))["stamp"] == stamp: return np.load(file, mmap_mode="r"), old["G"], old["V"], old["C"]
    h = np.lib.format.open_memmap(file, "w+", np.float16, (d.n, 2, 65, 384)); G, V, C = [], [], []; at = 0; net = Light(net).copy.eval()
    for x in d.each("x", 32):
        y = net.start(x.flatten(0, 1).to(dev)); g = net.summary(y).float()
        v, _, c, _ = net.general(g); n = len(x); h[at:at + n] = y.float().cpu().numpy().reshape(n, 2, 65, 384); at += n; G.append(g.view(n, 2, -1).cpu()); V.append(v.view(n, 2, -1).cpu()); C.append(c.view(n, 2, -1)[:, 1].cpu())
    h.flush(); got = dict(stamp=stamp, G=torch.cat(G), V=torch.cat(V), C=torch.cat(C)); keep(notes, got); return np.load(file, mmap_mode="r"), got["G"], got["V"], got["C"]


def more_rows(a, use):
    """Pairs without labels: [kind, file, boxes, second file or "", its boxes, seed, all pictures of dataset_v15 in them]. fresh: new distorted versions of 奶蛙 pictures. mix: two pictures in one. made, gallery: screenshots, collages, posters ... of the detector and of gallery_set.py.
    paint: paintings, whole and with an invented part. For test only what learnable() allows."""
    from student_detect_pictures import OUT, book
    of, m, r = origins(), meta(), random.Random(2025); fine = learnable() if use == "test" else lambda f: of(f) is not None; real = [s for p in (["train"] if use == "test" else ["train", "val", "test"]) for s in sources(p) if s[1] in ("naiwa", "other") and fine(s[0])]; wa = [s for s in real if s[1] == "naiwa"]; rest = [s for s in real if s[1] == "other"]
    paint = [str(f) for d in ([f"dream_{a.name}", f"dream_{a.name}_also"] if a.name else ["dream"]) for f in sorted((HOME / d).glob("*.jpg"))]; assert all(of(f) == [] for f in paint); out = []; made = [str(OUT / "images/train" / n) for n, v in book().items() if v["what"] == "naiwa"]; made = [f for f in made if fine(f)]; r.shuffle(made); up = ROOT / "dataset_gallery_train"
    gallery = [f for n, v in read(up / "meta.json").items() if v["has"] == "naiwa" and fine(f := str(up / "images/train" / n))]; box = lambda f: labelled(Path(f).parents[2], "train", Path(f).name); add = lambda kind, a, ab, b="", bb=(): out.append([kind, a, ab, b, list(bb), len(out), sorted({*of(a), *(of(b) if b else [])})])
    for f, _, b in wa:
        for _ in range(MORE["fresh"]): add("fresh", f, b)
    for f, _, b in wa:
        for _ in range(MORE["mix"]):
            u = r.random()
            if u < .4: g, _, c = r.choice(wa)
            elif u < .7 and paint: g, c = r.choice(paint), []
            elif u < .85: g, _, c = r.choice(rest)
            else: g = r.choice(made); c = box(g)
            add("mix", f, b, g, c)
    for f in made[:MORE["made"]]: add("made", f, box(f))
    for f in gallery: add("gallery", f, box(f))
    for f in paint:
        add("paint", f, []); s, t = r.uniform(.45, .95), r.uniform(.45, .95); x, y = r.uniform(0, 1 - s), r.uniform(0, 1 - t); add("paint", f, [[x, y, x + s, y + t, 1.]])
    if use == "test":           # the same rule once more, said the other way round
        held = {v["group"] for v in m.values() if v["split"] != "train"}; no = left_out()
        for o in out:
            for n in o[6]: assert m[n]["split"] == "train" and m[n]["group"] not in held and n not in no, o
    return out[::40] if SMALL else out


def more_views(row, back):
    """The two views of such a pair, (2, 3, 224, 224)."""
    kind, a, ab, b, bb, seed, _ = row; r = random.Random(f"more {seed}")
    def small(f): im = open_picture(f); im.thumbnail((1200, 1200)); return im
    x = views(small(a), [[x + r.uniform(-.05, .05) * (q[2] - q[0] if i % 2 == 0 else q[3] - q[1]) for i, x in enumerate(q[:4])] + list(q[4:]) for q in ab] if kind in ("fresh", "mix") else ab)
    if kind == "fresh" or kind == "mix" and r.random() < .5 or kind in ("made", "gallery", "paint") and r.random() < .25: x = ts.distort(x, back, 7_000_000 + seed)
    if kind == "mix":
        y = views(small(b), bb); y = y.flip(-1) if r.random() < .5 else y
        if r.random() < .5: k = r.uniform(.3, .7); x = (k * x.float() + (1 - k) * y.float()).byte()
        else: x = x.clone(); p, q = r.randrange(50, 175), r.randrange(50, 175); at = r.choice([np.s_[:, :, :p], np.s_[:, :, :, :q], np.s_[:, :, p:, q:], np.s_[:, :, :p, q:]]); x[at] = y[at]
    if r.random() < .3: x = torch.stack([torch.from_numpy(cv2.imdecode(cv2.imencode(".jpg", v.permute(1, 2, 0).numpy(), [cv2.IMWRITE_JPEG_QUALITY, r.randrange(15, 75)])[1], cv2.IMREAD_COLOR)).permute(2, 0, 1) for v in x])
    return x.numpy()


def more_wake(back, path):
    torch.set_num_threads(1); cv2.setNumThreads(1); STORE.update(back=back, more=np.lib.format.open_memmap(path, "r+"))      # one thread: with more, the rounding is not always the same
    try: os.nice(10)
    except OSError: pass


def more_work(job): i, row = job; STORE["more"][i] = more_views(row, STORE["back"]); return i


@torch.no_grad()
def more_pairs(a, use, net, d, s, c, folder, stamp):
    """Makes these pairs (processor) and asks the teachers and the student's shared part about them: (rows, answers, shared part). The same calculation as in pairs, teach and student_view. For the hints the 奶蛙 part stands for all tiles, except in new versions of a known picture.
    Everything stays in a folder beside the versions; it is needed again only if stage 2 is repeated."""
    from multiprocessing import get_context
    where = (a.out.resolve().parent if a.out else HOME) / f"more_{a.name or 'first'}_{use}"; where.mkdir(parents=True, exist_ok=True); path, x, h, done = where / "more.json", where / "more_x.npy", where / "more_h.npy", where / "more.pt"
    if not (where / "more_done").exists():
        rows = more_rows(a, use); write(path, rows); say(f"  {len(rows)} more pairs without labels: {dict(Counter(r[0] for r in rows))}"); back = torch.stack([views(open_picture(f), []) for f in sorted((HOME / "dream").glob("*.jpg"))[:48]] or [torch.full((2, 3, 224, 224), 128, dtype=torch.uint8)]); np.lib.format.open_memmap(x, "w+", np.uint8, (len(rows), 2, 3, 224, 224)).flush()
        with get_context("spawn").Pool(4, more_wake, (back, x)) as p: [None for _ in p.imap_unordered(more_work, sorted(enumerate(rows), key=lambda j: j[1][1]), 16)]
        (where / "more_done").write_text("")
    rows = read(path)
    if done.exists() and h.exists() and (old := torch.load(done, weights_only=True))["stamp"] == stamp: return rows, old, np.load(h, mmap_mode="r")
    pause(); clock = time.time(); whole = siglip().vision_model; tops = []
    for w in (s, c): top = Top(whole, len(w["words"])); top.load_state_dict({k: v.float() for k, v in w["top"].items()}); tops.append(half(top))
    two = Net(); two.load_state_dict({k: v.float() for k, v in torch.load(folder / "similar.pt", map_location="cpu", weights_only=True)["net"].items()}); half(two); vision = half(whole); kind = next(two.parameters()).dtype; light = Light(net).copy.eval(); real = d.tiles(); pic = {r[0]: i for i, r in reversed(list(enumerate(d.pics)))}
    X = np.load(x, mmap_mode="r"); H = np.lib.format.open_memmap(h, "w+", np.float16, (len(rows), 2, 65, 384)); got = {k: [] for k in ("tags", "titles", "theme", "G")}
    for i in range(0, len(rows), 32):
        b = torch.from_numpy(np.array(X[i:i + 32])); m, f = ask(vision, b); f = f.float().cpu(); tile = torch.stack([real[pic[r[1]]] if r[0] == "fresh" else q for r, q in zip(rows[i:i + 32], f[:, [0] + [1] * 13, :768])])
        for key, w, top in (("tags", s, tops[0]), ("titles", c, tops[1])): got[key].append((1 - w["mix"]) * top(m.to(kind)).float().cpu() + w["mix"] * (((f.flatten(1) - w["mean"]) / w["std"]) @ w["weight"].float() + w["bias"]) + w.get("hint", 1.) * hint_scores(tile, w))
        got["theme"].append(F.normalize(two(b.to(dev, kind))[0].float().cpu(), dim=1)); y = light.start(b.flatten(0, 1).to(dev)); got["G"].append(light.summary(y).float().view(len(b), 2, -1).cpu()); H[i:i + len(b)] = y.float().cpu().numpy().reshape(len(b), 2, 65, 384)
    H.flush(); got = {k: torch.cat(v) for k, v in got.items()}; keep(done, dict(stamp=stamp, **got)); del vision, tops, two, whole, light
    if dev == "mps": torch.mps.empty_cache()
    say(f"  asked the teachers about {len(rows)} more pairs, {time.time() - clock:.0f} s"); return rows, got, np.load(h, mmap_mode="r")


class Lessons:
    """What the task end learns from: the pairs, the teachers' answers and the labels."""
    def __init__(self, d, t, h, G, s, c):
        self.d, self.h, self.G, self.t = d, h, G, t; m = meta(); tags, looks, sorts = (read(ROOT / "data" / f"{f}.json") for f in ("site_tags", "similar_tags", "site_collections")); self.names = list(tags); at = {n: i for i, n in enumerate(self.names)}; self.split = np.array([m[n]["split"] for n in self.names]); self.words, self.titles = s["words"], c["words"]
        self.Y = torch.tensor([[float(w in tags[n]) for w in self.words] for n in self.names]); self.J = torch.tensor([[[1. if v[0] == w else .5 if w in v else 0. for w in self.titles] for v in sorts[n]] for n in self.names]); self.Q = torch.tensor([[float(w in tags[n]) for w in s["names"]] for n in self.names])
        self.union, self.score = ts.relevance([looks[n] for n in self.names]); self.own = np.array([at.get(o, -1) for o in d.owner]); place = {n: i for i, n in enumerate(d.name)}; first = np.cumsum([0] + [r[5] for r in d.pics]); self.row = np.array([first[place[n]] if n in place else -1 for n in self.names])        # row: the clean pair of each labelled picture
        clean = torch.from_numpy(d.clean); self.theme = F.normalize(t["theme"] + t["theme"][clean], dim=1); self.tags, self.titles_ = ((t[k] + t[k][clean]) / 2 for k in ("tags", "titles"))      # a distorted picture should still get the clean one's answer
        self.sort = np.array(["old"] * d.n, dtype=object); self.fit = torch.from_numpy(self.d.fits).float(); self.inside = [{int(o)} - {-1} for o in self.own]         # inside: the labelled pictures that can be seen in each pair

    def add(self, rows, M, h):
        """More pairs, behind the others. The new versions of a labelled picture are used like its old ones."""
        d, t = self.d, self.t; m, key = meta(), keys(); at = {n: i for i, n in enumerate(self.names)}; label = lambda n: at.get(key.get(m[n]["group"]), -1); clean = {d.pics[p][0]: int(np.searchsorted(d.pic, p)) for p in range(len(d.pics))}; k = np.array([r[0] == "fresh" for r in rows]); same = torch.tensor([clean[r[1]] for r in rows if r[0] == "fresh"]).long(); k_ = torch.from_numpy(k); theme, tags, titles = M["theme"].clone(), M["tags"].clone(), M["titles"].clone()
        theme[k_] = F.normalize(theme[k_] + t["theme"][same], dim=1); tags[k_] = (tags[k_] + t["tags"][same]) / 2; titles[k_] = (titles[k_] + t["titles"][same]) / 2
        own = np.array([label(r[6][0]) if r[0] == "fresh" else -1 for r in rows]); self.own = np.concatenate([self.own, own]); self.sort = np.concatenate([self.sort, [r[0] for r in rows]]); self.fit = torch.cat([self.fit, torch.from_numpy(k & (own >= 0)).float()]); self.inside += [{label(n) for n in r[6]} - {-1} for r in rows]
        self.theme, self.tags, self.titles_, self.G = torch.cat([self.theme, theme]), torch.cat([self.tags, tags]), torch.cat([self.titles_, titles]), torch.cat([self.G, M["G"]]); self.more = h

    def ready(self):
        """Everything goes to the GPU, 100 KB per pair: the disk would be the slowest part."""
        parts = [self.h] + ([self.more] if hasattr(self, "more") else []); H = torch.empty(sum(map(len, parts)), *self.h.shape[1:], dtype=torch.float16, device=dev); at = 0
        for p in parts:
            for i in range(0, len(p), 1024): x = torch.from_numpy(np.array(p[i:i + 1024])); H[at:at + len(x)] = x.to(dev); at += len(x)
        self.h = H; self.on = {k: v.to(dev) for k, v in dict(G=self.G, theme=self.theme, tags=self.tags, titles=self.titles_, Y=self.Y, J=self.J.mean(1), fit=self.fit, union=self.union).items()}; return self

    def without(self, some):
        """The pairs in which none of these labelled pictures can be seen."""
        some = {int(i) for i in some}; return np.array([some.isdisjoint(q) for q in self.inside])


def learn_tasks(net, L, ok, steps, note="", seed=0):
    """The task end learns from the pairs in ok. In each step: two versions each of labelled pictures, some of the other old pairs, and many of the new ones without labels."""
    o = STAGE2; rate = o["rate"]; torch.manual_seed(0); m = Look(len(L.words), len(L.titles)); own = m.answer; m.load_state_dict({**{k: v for k, v in net.state_dict().items() if not k.startswith("answer")}, "answer.weight": own.weight.data * .1, "answer.bias": torch.cat([torch.zeros(512), torch.full((len(L.words),), -2.5), torch.full((len(L.titles),), -3.)])})
    for a, b in zip(m.task, m.last): a.load_state_dict(b.state_dict())
    m.task_norm.load_state_dict(m.norm.state_dict()); m = m.to(dev).train(); m.drop = o["drop"]; [p.requires_grad_(n.startswith(("task", "answer"))) for n, p in m.named_parameters()]; torch.manual_seed(seed); rng = np.random.default_rng(seed)
    first = ok & np.isin(L.sort, ["old", "fresh"]); by = {}; [by.setdefault(L.own[i], []).append(i) for i in np.where(first & (L.own >= 0))[0]]; who = list(by); k = min(len(who), 8 if SMALL else o["k"]); pools = [(np.where(first & (L.own < 0))[0], o["old"]), (np.where(ok & ~np.isin(L.sort, ["old", "fresh"]))[0], o["new"])]; body = [*m.task.parameters(), *m.task_norm.parameters()]; goal = Goal(L.theme[torch.from_numpy(ok & (L.sort == "old"))]).to(dev)
    opt = torch.optim.AdamW([dict(params=body, lr=rate), dict(params=m.answer.parameters(), lr=4 * rate)], weight_decay=.05); warm = torch.optim.lr_scheduler.OneCycleLR(opt, [rate, 4 * rate], total_steps=steps, pct_start=.1); work = Light(m); kind = work.copy.task_norm.weight.dtype; t = time.time(); seen = []; on = SimpleNamespace(**L.on)
    for n in range(1, steps + 1):
        g = rng.choice(len(who), k, replace=False); i = np.array([rng.choice(by[who[j]]) for _ in range(2) for j in g] + [q for p, c in pools if c and len(p) for q in rng.choice(p, min(len(p), c), replace=False)]); j = torch.from_numpy(i).to(dev); w = torch.from_numpy(L.own[i]).to(dev); fits = on.fit[j][:, None] * o["share"]; near = w.clamp(min=0)
        e, a, b = work.fetch().tasks(L.h[j].to(kind), on.G[j]); want = on.theme[j]; x = goal(e, want); S, W = e @ e.T, want @ want.T; p, q = e[:k], e[k:2 * k]; share = on.union[w[:k]][:, w[:k]] ** 1.5
        theme = (x[0] + x[1]) / 2 + (S - W).square().mean() / W.var() + .1 * sum(ts.alike(s, share, .1) for s in (p @ q.T, p @ p.T, q @ q.T)) / 3 + .03 * F.cross_entropy(p @ q.T / .07, torch.arange(k, device=dev))
        aim = lambda z, y: fits * (y[near] * .96 + .01) + (1 - fits) * z[j].sigmoid()
        tag, title = (F.binary_cross_entropy_with_logits(z.float(), y, reduction="none").sum(1).mean() for z, y in ((a, aim(on.tags, on.Y)), (b, aim(on.titles, on.J)))); loss = theme + o["tag"] * tag + o["title"] * title
        if o["soft"]:       # besides yes or no for each title: which one of all? And which of the 8 broad tags?
            y8, b8 = on.J / on.J.sum(1, keepdim=True), len(BROAD); loss = loss + o["soft"] * (F.cross_entropy(b.float(), fits * y8[near] + (1 - fits) * on.titles[j].softmax(1)) + F.cross_entropy(a[:, :b8].float(), fits * on.Y[near][:, :b8] + (1 - fits) * on.tags[j][:, :b8].softmax(1)))
        work.learn(loss, opt); warm.step(); seen.append(torch.stack([x[0].detach(), tag.detach(), title.detach()])) if n % 10 == 0 or SMALL else None
        if n % max(1, steps // 3) == 0 and seen: v = torch.stack(seen).mean(0).tolist(); say(f"  {note} step {n} of {steps}: theme {v[0]:.3f}  tags {v[1]:.3f}  titles {v[2]:.3f}  {(time.time() - t) / n:.3f} s/step"); seen = []
    m.drop = 0.; return m.eval()


@torch.no_grad()
def tell(m, L, i):
    """(theme, chance of each tag, chance of each title) for the pairs i."""
    out = [m.tasks(L.h[torch.from_numpy(k).to(dev)].float(), L.G[k].to(dev)) for k in np.array_split(np.asarray(i), max(1, len(i) // 64))]; e, a, b = (torch.cat([o[j].float().cpu() for o in out]) for j in range(3)); return e, a.sigmoid(), b.sigmoid()


@torch.no_grad()
def tile_vectors(net, pics):
    """The student's vectors of the 14 tiles and the 奶蛙 part of clean pictures: (pictures, 15, 768)."""
    out = []; load = lambda r: torch.cat([tiles(im := open_picture(r[0])), views(im, r[2])[1:]])
    with ThreadPoolExecutor(4) as ex:
        for k in range(0, len(pics), 16):
            x = torch.stack(list(ex.map(load, pics[k:k + 16]))); y = [net.general(net.summary(net.start(b.to(dev))))[0].cpu() for b in x.flatten(0, 1).split(60)]; out.append(torch.cat(y).view(len(x), 15, 768))
    return torch.cat(out)


def agree(own, theirs, limit):
    """The limit for the student's numbers that says yes most nearly where the teacher's numbers reach theirs. Returns it and how well both agree (F1)."""
    p, i = own.sort(descending=True); y = (theirs[i] >= limit).float().cumsum(0); n = torch.arange(1, len(p) + 1); f = 2 * y / (n + y[-1]).clamp(1); k = int(f.argmax()); return float(p[k] + p[min(k + 1, len(p) - 1)]) / 2, float(f[k])


def level(own, theirs, limit):
    """The limit that lets as many of the student's numbers pass as the teacher's limit lets pass of the teacher's."""
    n = int((theirs >= limit).sum()); p = own.flatten().sort(descending=True).values; return float(p[max(n - 1, 0)] + p[min(n, len(p) - 1)]) / 2


def given_right(g, T): return f"{int((g & T).sum())} of {int(g.sum())} given right, found {int((g & T).sum())} of {int(T.sum())}"


def tasks(a, use):
    """Stage 2: folds for the limits, then the final network, then the files."""
    out, base = finished(a, use), place(a, use); out.mkdir(parents=True, exist_ok=True); folder = TEACHERS[use]; honest = use == "test"; final = out / "look.npz"
    if final.exists() and not a.fresh and age(final) > age(base / "general.pt"): return say(f"tasks for {use}: done")        # a newer general network needs new tasks
    d = Pairs(["train", "val", "dream", "words"] if honest else ["train", "val", "test", "dream", "words"]); t = teach(d.parts, folder, out, (a.name or a.out) and HOME / use); s, c = (torch.load(folder / f"{f}.pt", map_location="cpu", weights_only=True) for f in ("tags", "collections"))
    net = Look(); net.load_state_dict({k: v.float() for k, v in torch.load(base / "general.pt", map_location="cpu", weights_only=True).items()}); net = net.to(dev).eval(); steps = 6 if SMALL else a.steps; stamp = [steps, d.n, *(round(f.stat().st_mtime) for f in (base / "general.pt", *(folder / f"{x}.pt" for x in ("similar", "tags", "collections"))))]; h, G, V, C = student_view(net, d, out, stamp); L = Lessons(d, t, h, G, s, c); say(f"stage 2 for {use}: {d.n} pairs, {sum(L.row >= 0)} pictures with labels")
    known = L.row >= 0; row = L.row; b = len(BROAD); usable = (d.kind != "words")
    if a.name and honest:           # val pictures are only looked at, and near-copies are left out
        fine = learnable(); usable &= np.array([p != "val" and fine(r[0]) for p, r in zip(d.of, d.pics)])[d.pic]; usable &= ~behind(d, fine); near = left_out(); known &= np.array([n not in near for n in L.names]); say(f"  {int(usable.sum())} pairs may be learned from, {int((known & (L.split == 'train')).sum())} pictures with labels among them; {int((known & (L.split == 'val')).sum())} of val are only looked at")
    rows, M, more = more_pairs(a, use, net, d, s, c, folder, stamp[1:]); L.add(rows, M, more); L.ready(); usable = np.concatenate([usable, np.ones(len(rows), bool)]); stamp += [len(rows), json.dumps(STAGE2)]; say(f"  {int(usable.sum())} pairs with the ones without labels")
    # each limit comes from pictures the task end had not learned from
    groups = np.random.default_rng(0).permutation(sorted(np.array(L.names)[known])); fold = {n: i % tt.FOLDS for i, n in enumerate(groups)}; f = np.array([fold.get(n, -1) for n in L.names]); P, R = torch.zeros(len(f), len(L.words)), torch.zeros(len(f), len(L.titles)); hits = []; clock = time.time(); part = out / "folds.pt"; old = torch.load(part, weights_only=False) if part.exists() and not a.fresh else dict(done=[])
    if old["done"] and old["stamp"] == stamp: P, R, hits = old["P"], old["R"], old["hits"]
    else: old = dict(done=[])
    for k in range(tt.FOLDS):
        if k in old["done"]: continue
        pause()
        m = learn_tasks(net, L, usable & L.without(np.where(f == k)[0]), steps, f"part {k + 1} of {tt.FOLDS},"); e, p, q = tell(m, L, row[known]); mine = f[known] == k; P[np.where(known)[0][mine]], R[np.where(known)[0][mine]] = p[mine], q[mine]
        hits.append((mine.sum(), *ts.evaluate(e.numpy(), t["crop"][row[known]].numpy(), L.score[known][:, known], f[known], k), *ts.evaluate(t["theme"][row[known]].numpy(), t["crop"][row[known]].numpy(), L.score[known][:, known], f[known], k))); old["done"].append(k); keep(part, dict(done=old["done"], stamp=stamp, P=P, R=R, hits=hits)); say(f"part {k + 1} of {tt.FOLDS} ready, {time.time() - clock:.0f} s")
    w = np.array(hits); say("similar, each picture by a student that had not learned from it: right among the first 5: {:.2f}   all 5 right: {:.0%}   (the teacher, on pictures it has learned from: {:.2f}, {:.0%})".format(*(w[:, 0] @ w[:, 1:] / w[:, 0].sum())))
    P, R, Y, J, Q, f = P[known], R[known], L.Y[known], L.J[known], L.Q[known], f[known]; lim = tt.limits(P, Y, a.goal); half_ = f % 2 == 0; cross = torch.zeros(P.shape, dtype=torch.bool); new = L.split[known] == "val"
    for goal in sorted({.9, .92, .94, .96, .97} - {a.goal}) + [a.goal]:
        for x in (half_, ~half_): cross[x] = tt.given(P[x], tt.limits(P[~x], Y[~x], goal))
        y = Y > 0; say(f"--goal {goal}: {float((cross & y).sum() / cross.sum().clamp(1)):.1%} of the given tags right, {float((cross & y).sum() / y.sum()):.1%} of all tags found")
    tt.score("cross-validation (limits chosen on the other half)", cross, Y, L.words)
    if honest and new.any(): tt.score("only the val pictures of these, which stage 1 had not seen either", cross[new], Y[new], L.words)
    tz = t["tags"][row[known]].sigmoid(); tg = tt.given(tz, s["limits"]); say(f"  with its own limits the student gives the same broad tag as the teacher for {float((P[:, :b].argmax(1) == tz[:, :b].argmax(1)).float().mean()):.0%}, and the same tags with F1 {float(2 * (cross & tg).sum() / (cross.sum() + tg.sum()).clamp(1)):.2f}")
    pick = R.argmax(1); either, _ = tc.report("cross-validation", pick, J, L.titles); right = either[torch.arange(len(pick)), pick]
    if honest and new.any(): say("  only the val pictures of these: F1 {:.3f}, average {:.3f}".format(*tc.f1(pick[new], J[new].amax(1) > 0, J[new].sum(1).argmax(1))[:2]))
    say(f"  the same title as the teacher: {float((pick == t['titles'][row[known]].argmax(1)).float().mean()):.0%}")
    q, i = R.amax(1).sort(); share = right[i].flip(0).cumsum(0).flip(0) / torch.arange(len(q), 0, -1); fine = share >= max(tc.SURE, float(right.float().mean()) + .03); sure = float(q[fine.nonzero()[0]]) if fine.any() else 1.
    say(f"sure from {sure:.2f}: {float((q >= sure).float().mean()):.0%} of the pictures, {float(right[i][q >= sure].float().mean()):.1%} of them right")
    pause()     # names: how many parts of the picture have to be looked at? And the limits for the student's own vectors
    kinds, text = s["kind"], s["text"].float(); tile = d.tiles(); at = d.pic[row[known]]; wp = np.where(d.kind[np.searchsorted(d.pic, np.arange(len(d.pics)))] == "words")[0]; WT = torch.tensor([[float(n == w["name"]) for n in s["names"]] for w in read(HOME / "words/list.json")])[:len(wp)] > 0
    own, wown = tile_vectors(net, [d.pics[i] for i in at]), tile_vectors(net, [d.pics[i] for i in wp]); theirs, wtheirs = name_scores(tile[at], text), name_scores(tile[wp], text); plan = out / "choices.json" if honest else (a.plan or place(a, "test")) / "choices.json"; choice = read(plan) if not honest and plan.exists() else None
    if choice and "stricter" not in choice: choice["floor"] = {k: v * (1 if k == str(MAYBE) else STRICT) for k, v in choice["floor"].items()}; say(f"  {plan} is from before the stricter limits for names: they are made {STRICT} times as strict here")
    if not honest and not choice: say("no choices of --for test; choosing on pictures this student has learned from")
    calm = lambda q, lim: q >= lim; fresh_ = torch.from_numpy(new) if new.any() else torch.ones(len(f), dtype=torch.bool); tt_limit, tt_margin = dict(tt.NAME_LIMIT), tt.MARGIN; gt = torch.zeros(Q.shape, dtype=torch.bool); results = {}
    for k in range(tt.FOLDS): gt[f == k] = theirs[f == k] >= tt.name_limits(theirs[f != k], Q[f != k], kinds)
    say("names, limits set on other pictures. Teacher, 14 parts:", given_right(gt, Q > 0), "| written on pictures:", given_right(wtheirs >= s["name_limits"], WT))
    for name, parts in SETS.items():
        if choice and parts != choice["parts"]: continue
        qs, qw = name_scores(own[:, [0] + parts], text), name_scores(wown[:, [0] + parts], text); a_, b_ = torch.cat([qs[fresh_], qw]), torch.cat([theirs[fresh_], wtheirs]); floor = choice["floor"] if choice else {str(v): level(a_, b_, v) * (1 if v == MAYBE else STRICT) for v in (MAYBE, *sorted(set(tt_limit.values())))}; scale = floor[str(max(tt_limit.values()))] / max(tt_limit.values())
        tt.NAME_LIMIT, tt.MARGIN = {k: floor[str(v)] for k, v in tt_limit.items()}, tt_margin * scale; g = torch.zeros(Q.shape, dtype=torch.bool)
        for k in range(tt.FOLDS): g[f == k] = qs[f == k] >= tt.name_limits(qs[f != k], Q[f != k], kinds)
        nl = tt.name_limits(qs, Q, kinds); tt.NAME_LIMIT, tt.MARGIN = tt_limit, tt_margin; gw = qw >= nl; results[name] = dict(parts=parts, floor=floor, limits=nl, good=int((g & (Q > 0)).sum() - (g & (Q == 0)).sum()), words=int((gw & WT).sum() - (gw & ~WT).sum())); say(f"  student, {name}: {given_right(g, Q > 0)} | written: {given_right(gw, WT)} | teacher's limit {max(tt_limit.values())} becomes {floor[str(max(tt_limit.values()))]:.3f}")
    most = results.get("all parts") or list(results.values())[-1]; best = next(k for k, r in results.items() if r["words"] >= .95 * most["words"] and r["good"] >= most["good"] or r is most); r = results[best]; say(f"chosen for names: {best}")
    # when are two pictures the same, or people made up the same? As the teacher says, with limits for the student's vectors
    see = np.where((d.of[d.pic] == "val") & (d.kind == "naiwa"))[0] if (d.of == "val").any() else np.where(d.kind == "naiwa")[0]; see = see[::max(1, len(see) // 2500)]; up = torch.triu(torch.ones(len(see), len(see), dtype=torch.bool), 1); dot = lambda x: (x[see] @ x[see].T)[up]
    same = {k: agree(dot(x), dot(y), lim_) for k, x, y, lim_ in (("same", C, t["crop"], ts.SAME), ("same_look", V[:, 1], t["views"][:, 1], tt.SAME_LOOK), ("alike", V[:, 0], t["views"][:, 0], .9))}; say("limits for copies:", {k: f"{v[0]:.3f} (agrees with the teacher: F1 {v[1]:.2f})" for k, v in same.items()}); same = {k: v[0] for k, v in same.items()}
    if choice: same = {k: choice[k] for k in same}
    if honest: write(plan, dict(parts=r["parts"], floor=r["floor"], **same, stricter=STRICT))
    say("the final task end learns from everything it may"); m = learn_tasks(net, L, usable, steps, "final,").cpu().float(); keep(out / "look.pt", {k: v.half() for k, v in m.state_dict().items()})
    from student_export import export
    export(Out(m), (torch.randint(0, 255, (3, 3, 224, 224), dtype=torch.uint8),), out / "look.onnx", ("x",), ("vectors", "theme", "crop", "tags", "titles"), {"x": {0: "n"}, "vectors": {0: "n"}}, 8)
    np.savez(final.with_name("look.new.npz"), words=np.array(L.words), names=np.array(s["names"]), kind=np.array(kinds), titles=np.array(L.titles), limits=lim.numpy(), name_limits=r["limits"].numpy(), maybe=r["floor"][str(MAYBE)], sure=sure, text=text.numpy().astype(np.float16), parts=np.array(r["parts"]), **same); final.with_name("look.new.npz").replace(final); [(out / n).unlink(missing_ok=True) for n in ("h.npy", "view.pt")]
    if use == "use" and not SMALL and not a.out:
        import shutil
        (ROOT / "model/student").mkdir(parents=True, exist_ok=True); [shutil.copy2(out / n, ROOT / "model/student" / n) for n in ("look.onnx", "look.npz")]; say("installed in model/student")
    say(f"saved {out / 'look.onnx'} and look.npz, {(time.time() - clock) / 60:.1f} min")


# ---------------------------------------------------------------- extra pictures

def wishes():
    """What to paint: first every artwork and character twice, because most of them are on no picture here, then brands and everyday things."""
    info = read(ROOT / "data/tag_names.json"); first, more = [], []
    for n, i in info.items():
        t = re.sub(r"[\u3000-\u9fff]+", "", i["text"][-1]).strip()
        if i["kind"] == "名作": w = t.split("parody of ")[-1].split(" with a yellow")[0]; first += [w, f"{w}, with a cute yellow cartoon frog as the main figure"]; more.append(f"{w}, oil painting")
        elif i["kind"] == "角色": w = t.split("cosplaying ")[-1]; first += [f"{w}, movie still", f"{w}, cartoon illustration"]; more.append(f"a cute yellow cartoon frog dressed up as {w}, 3d render")
        elif i["kind"] == "品牌": more += [f"a t-shirt with a large {t} logo", f"the {t} logo on a sign, product photo"]
    more += [t for v in read(ROOT / "data/collection_titles.json").values() for t in v] + [f"a photo of a {g}" for g in GENERAL]; random.Random(4).shuffle(more); return first + more


PLACES = "in a city street|on a beach|in a forest|in a living room|on a plain white background|on a stage with lights|in the snow|at night in the rain|in a kitchen|in front of mountains|in a classroom|on a plain blue background".split("|")
STYLES = "3d render, soft light|flat sticker with a white border|children's book illustration|photo of a plush toy|clay figure|frame of an animation film|watercolor|photo|pixel art|pencil drawing|oil painting|anime drawing".split("|")
WHO = "cute yellow cartoon frog|chubby yellow cartoon creature with a round belly|yellow cartoon animal|cute cartoon cat|cartoon girl|cartoon man".split("|")


def more_wishes(times=6):
    """What to paint for a version with a --name: characters, artworks, brands and the scenes of the collections in turns. Only names and titles from data/, nothing about any picture. 578 wishes, then again with other places and styles."""
    r = random.Random(28); return [w for _ in range(times) for w in some_wishes(r)]


def some_wishes(r):
    info = read(ROOT / "data/tag_names.json"); groups = dict(people=[], art=[], brands=[], scenes=[])
    for i in info.values():
        t = re.sub(r"[\u3000-\u9fff]+", "", i["text"][-1]).strip(); w = t.split("cosplaying ")[-1].split("parody of ")[-1].split(" with a yellow")[0]; frog = WHO[0]
        if i["kind"] == "角色": groups["people"] += [f"{w} {r.choice(PLACES)}, {r.choice(STYLES)}", f"close-up of the face of {w}, {r.choice(STYLES)}", f"a {frog} cosplaying {w} {r.choice(PLACES)}, 3d render", f"a {r.choice(WHO[1:])} dressed up as {w}, {r.choice(STYLES)}", f"a person in a {w} costume {r.choice(PLACES)}, photo", f"a small toy of {w} on a desk, product photo", f"{w} {r.choice(['running', 'jumping', 'sitting', 'dancing', 'fighting', 'waving'])}, whole body, {r.choice(STYLES)}"]
        if i["kind"] == "名作": groups["art"] += [w, f"{w}, hanging on the wall of a museum, photo", f"a parody of {w} with a {frog} as the main figure", f"a parody of {w} with a {r.choice(WHO[1:])} as the main figure, {r.choice(STYLES)}", f"{w}, {r.choice(['small detail', 'printed on a t-shirt', 'printed on a mug', 'as a poster in a bedroom', 'painted by a child'])}"]
        if i["kind"] == "品牌": groups["brands"] += [f"a {frog} wearing a {r.choice(['t-shirt', 'hoodie', 'cap', 'jacket'])} with a large {t} logo {r.choice(PLACES)}", f"{r.choice(['a shop with a big sign of', 'a paper bag with the logo of', 'a cup with the logo of', 'an advertisement of', 'a truck with the logo of', 'a neon sign of'])} {t}, photo"]
    for v in read(ROOT / "data/collection_titles.json").values():
        for t in v: groups["scenes"] += [f"{t.replace('cartoon character', who) if 'cartoon character' in t else t}, {r.choice(PLACES)}, {r.choice(STYLES)}" for who in (WHO[0], r.choice(WHO[1:]))]
    [r.shuffle(g) for g in groups.values()]; return [g[k] for k in range(max(map(len, groups.values()))) for g in groups.values() if k < len(g)]


@torch.no_grad()
def dream(count=104, size=384, steps=14, guide=6., batch=4, where="dream", wishes=wishes, seed=0):
    """dream/*.jpg: painted by Stable Diffusion 2.1 from words alone, so nothing of the test pictures is in them."""
    from transformers import CLIPTextModel, CLIPTokenizer
    from restore import to_image
    from transform_nets import load_unet, load_vae
    d = HOME / where; d.mkdir(parents=True, exist_ok=True); sd = ROOT / "runs/restore/sd21"; text = wishes(); text = [text[i % len(text)] for i in range(count)]; todo = [i for i in range(count) if not (d / f"{i:04d}.jpg").exists()]
    say(f"dream: {count - len(todo)} pictures done, {len(todo)} to paint")
    if not todo: return
    tok, enc = CLIPTokenizer.from_pretrained(str(sd / "tokenizer")), CLIPTextModel.from_pretrained(str(sd / "text_encoder"), variant="fp16", dtype=torch.float32).eval(); kind = torch.float32 if dev == "cpu" else torch.float16
    tell_ = lambda t: enc(tok(t, max_length=77, padding="max_length", truncation=True, return_tensors="pt").input_ids)[0].to(dev, kind); ctx = {i: tell_([text[i]])[0] for i in todo}; none = tell_(["blurry, deformed"])[0]; del enc
    net = load_unet(str(sd)).to(dev, kind).eval(); vae = load_vae(str(sd), dev, torch.float32 if dev == "cpu" else torch.bfloat16); abar = torch.cumprod(1 - torch.linspace(.00085 ** .5, .012 ** .5, 1000, dtype=torch.float64) ** 2, 0).tolist(); t0 = time.time()
    for k in range(0, len(todo), batch):
        ids = todo[k:k + batch]; n = len(ids); c = torch.cat([none[None].expand(n, -1, -1), torch.stack([ctx[i] for i in ids])]); z = torch.stack([torch.randn(4, size // 8, size // 8, generator=torch.Generator().manual_seed(seed + i)) for i in ids]).to(dev); at = torch.linspace(999, 0, steps + 1).round().long()[:-1].tolist(); old = None
        for j, i in enumerate(at):      # DPM-Solver++ (2M), as in transform.py
            lo, hi = net(torch.cat([z, z]).to(kind), torch.full((2 * n,), i, device=dev), c).float().chunk(2); e = lo + guide * (hi - lo); q, al = (1 - abar[i]) ** .5, abar[i] ** .5; x0 = (z - q * e) / al
            if j + 1 == len(at): z = x0; break
            i2 = at[j + 1]; q2, al2 = (1 - abar[i2]) ** .5, abar[i2] ** .5; lam, lam2 = np.log(al / q), np.log(al2 / q2); w = lam2 - lam; m = x0 if old is None else x0 + (x0 - old[0]) * w / (2 * (lam - old[1])); z = q2 / q * z - al2 * (np.exp(-w) - 1) * m; old = (x0, lam)
        im = vae.to_picture(z.to(next(vae.parameters()).dtype)).float().cpu() / 2 + .5
        if not torch.isfinite(im).all(): sys.exit("the painted picture is broken (not a number)")
        for i, x in zip(ids, im): to_image(x[None]).save(d / f"{i:04d}.new.jpg", quality=95); (d / f"{i:04d}.new.jpg").replace(d / f"{i:04d}.jpg")
        if k // batch % 10 == 0: say(f"  {k + n} of {len(todo)}, {(time.time() - t0) / (k + n):.1f} s each")
        if k + n < len(todo): pause()
    write(d / "list.json", {f"{i:04d}.jpg": text[i] for i in range(count)})


# ---------------------------------------------------------------- scores

class Known:
    """Gives the boxes the teachers' detector found, so that only the look student is compared."""
    def __init__(self): self.boxes = {n: b for n, b in read(HOME / "boxes.json").items()}
    def check(self, path): return dict(score=1., boxes=self.boxes[Path(path).name], frame=0, note="")


def score(a):
    """Teacher (made without the test pictures) and student (the finished files) on the same pictures, with the functions the teachers were scored with."""
    use, folder = a.use, TEACHERS[a.use]; some = ["train", "val"] + ["test"] * (a.split == "test" or not a.name); [pairs(p) for p in some]; d = Pairs(some); t = teach(d.parts, folder, place(a, use), a.name and HOME / use); s, c = (torch.load(folder / f"{f}.pt", map_location="cpu", weights_only=True) for f in ("tags", "collections")); L = Lessons(d, t, None, None, s, c); known = L.row >= 0; row = L.row[known]; held = L.split[known] == a.split
    from student_look import Eyes
    if a.boxes == "student": from student_detect import Checker; checker = Checker()
    else: checker = Known()
    eyes = Eyes(finished(a, use), checker, remember=0); files = [d.pics[d.pic[i]][0] for i in row]; clock = time.time(); looks = []
    for i, f in enumerate(files): looks.append(eyes.look(f, names=bool(held[i]))); (i + 1) % 200 == 0 and say(f"  {i + 1} of {len(files)} pictures, {time.time() - clock:.0f} s")
    theme, crop = (np.stack([r[k] for r in looks]) for k in ("theme", "crop")); P, R = (torch.from_numpy(np.stack([r[k] for r, h in zip(looks, held) if h])) for k in ("tags", "titles")); q = torch.from_numpy(np.stack([r["names"] for r, h in zip(looks, held) if h])); keep_ = eyes.saved
    say(f"\n{int(held.sum())} pictures of the split {a.split}, version for {use}, boxes of the {a.boxes}'s detector" + ("" if a.split == "test" and use == "test" else "   (the teacher has learned from these, the student has not)" if a.name and use == "test" else "   (teacher and student have learned from these: this only shows that everything works)"))
    T_, C_, S = t["theme"][row].numpy(), t["crop"][row].numpy(), L.score[known][:, known]; old = ts.SAME; copies = {n for v in (read(COPIES).values() if COPIES.exists() else []) for n in v}
    apart = held & np.array([n not in copies for n in np.array(L.names)[known]])      # some training pictures are nearly the same as held-back ones: also the score without those

    def part(h):
        ts.SAME = old; k, m = torch.from_numpy(known), torch.from_numpy(h[held]); h_ = torch.from_numpy(h)
        for who, e, v, same in (("teacher", T_, C_, old), ("student", theme, crop, keep_["same"])): ts.SAME = same; say("  similar      {:<9}right among the first 5: {:.2f}   all 5 right: {:.0%}".format(who, *ts.evaluate(e, v, S, h.astype(int), 1)))
        ts.SAME = old; Y, J, Q = L.Y[k][h_], L.J[k][h_], L.Q[k][h_] > 0; TP, TR = t["tags"][row][h_].sigmoid(), t["titles"][row][h_]; [tt.score(f"  tags         {w}", x, Y, L.words) for w, x in (("teacher", tt.given(TP, s["limits"])), ("student", tt.given(P[m], torch.from_numpy(keep_["limits"]))))]
        tile = d.tiles()[d.pic[row[h]]]; [say(f"  names        {w}  {given_right(x, Q)}") for w, x in (("teacher", name_scores(tile, s["text"].float()) >= s["name_limits"]), ("student", q[m] >= torch.from_numpy(keep_["name_limits"])))]; [tc.report(f"  collections  {w}", x.argmax(1), J, L.titles) for w, x in (("teacher", TR), ("student", R[m]))]
    say("SIMILAR PICTURES")
    for who, e, k, same in (("teacher", T_, C_, old), ("student", theme, crop, keep_["same"])): ts.SAME = same; say("  {:<9}right among the first 5: {:.2f}   all 5 right: {:.0%}".format(who, *ts.evaluate(e, k, S, L.split[known], a.split)))
    ts.SAME = old; near = lambda e, i: set(np.argsort(-(e @ e[i]))[1:6].tolist()); say(f"  of the teacher's 5 nearest pictures the student has {np.mean([len(near(T_, i) & near(theme, i)) for i in np.where(held)[0]]):.1f} among its own 5"); k = torch.from_numpy(known)
    Y, J, Q = L.Y[k][torch.from_numpy(held)], L.J[k][torch.from_numpy(held)], L.Q[k][torch.from_numpy(held)] > 0; TP, TR = t["tags"][row][torch.from_numpy(held)].sigmoid(), t["titles"][row][torch.from_numpy(held)]; b = len(BROAD)
    say("TAGS"); g = [tt.given(TP, s["limits"]), tt.given(P, torch.from_numpy(keep_["limits"]))]; [tt.score(w, x, Y, L.words, each=a.each) for w, x in zip(("  teacher", "  student"), g)]
    say(f"  both give the same broad tag as their likeliest: {float((P[:, :b].argmax(1) == TP[:, :b].argmax(1)).float().mean()):.0%}; given tags of teacher and student, F1: {float(2 * (g[0] & g[1]).sum() / (g[0].sum() + g[1].sum()).clamp(1)):.2f}")
    say("NAMES"); tile = d.tiles()[d.pic[row[held]]]; n = [name_scores(tile, s["text"].float()) >= s["name_limits"], q >= torch.from_numpy(keep_["name_limits"])]; [say(f"  {w}  {given_right(x, Q)}") for w, x in zip(("teacher", "student"), n)]
    for i, j in (n[0] | n[1] | Q).nonzero().tolist(): say(f"    {np.array(L.names)[known][held][i]}  {s['names'][j]}  {'right' if Q[i, j] else 'WRONG'}: teacher {'yes' if n[0][i, j] else 'no'}, student {'yes' if n[1][i, j] else 'no'}")
    say("COLLECTIONS"); [tc.report(w, x.argmax(1), J, L.titles) for w, x in (("  teacher", TR), ("  student", R))]; say(f"  the same title: {float((TR.argmax(1) == R.argmax(1)).float().mean()):.0%}"); sure = R.amax(1) >= keep_["sure"]; ok = (J.amax(1) > 0)[torch.arange(len(R)), R.argmax(1)]; say(f"  the student is sure of {float(sure.float().mean()):.0%} of its titles, {float(ok[sure].float().mean()) if sure.any() else 0:.1%} of these are right")
    if apart.sum() < held.sum(): say(f"\nWITHOUT THE {int(held.sum() - apart.sum())} PICTURES THAT A TRAINING PICTURE NEARLY EQUALS ({int(apart.sum())} left)"); part(apart)


def everything(a, use):
    """All steps in order. Finished ones are skipped."""
    boxes(); a.count and not SMALL and paint(a); test = use == "test"; parts = ["train", "val", "dream"] if test else ["train", "val", "test", "dream"]
    if any(not (HOME / f"crops/{p}_done").exists() for p in parts): [make_crops(p) for p in parts]
    answers(parts); (general_wide if a.name else general)(a, use); [pairs(p) for p in parts + ["words"]]; tasks(a, use)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("do", choices=["all", "boxes", "dream", "crops", "answers", "general", "pairs", "tasks", "score"]); p.add_argument("--for", dest="use", choices=["test", "use"], default="test")
    p.add_argument("--minutes", type=float, help="stop after about this many minutes, with code 75 if there is more to do"); p.add_argument("--rounds", type=float, help=f"how many times stage 1 sees each crop; normally {ROUNDS['test']} for test and {ROUNDS['use']} for use. With --name: how many lots of new crops, normally {LOTS['test']} and {LOTS['use']}"); p.add_argument("--batch", type=int, default=64); p.add_argument("--exact", action="store_true", help="full precision in stage 1"); p.add_argument("--fresh", action="store_true", help="start this step again"); p.add_argument("--resume", action="store_true", help="not needed: every step goes on by itself")
    p.add_argument("--steps", type=int, default=1000, help="steps of stage 2, for each fold"); p.add_argument("--goal", type=float, default=.96, help="how often a tag must be right in cross-validation"); p.add_argument("--count", type=int, help=f"pictures to paint; 0 for none. Normally 104, with --name {PAINT} more")
    p.add_argument("--name", help="another version with new crops all the time, see above"); p.add_argument("--start", choices=["dino", "first"], default="dino", help="with --name: what stage 1 begins with"); p.add_argument("--merge", type=int, choices=[3, 6, 9], default=3, help="with --name: after how many blocks 2 x 2 places are merged. Later is better, but slower to run and to train"); p.add_argument("--passes", type=int, default=2, help="with --name: how many times each lot is seen"); p.add_argument("--mix", type=float, default=.2, help="with --name: how many of the new crops are mixtures of two pictures"); p.add_argument("--also", type=Path, nargs="*", default=[], help="with --name: folders with more pictures that were painted from words alone; they are copied"); p.add_argument("--body", type=float, default=.3, help="with --name: learning rate of the blocks, as a part of --rate. A large one makes them forget what DINOv2 knew"); p.add_argument("--rate", type=float, help="with --name: learning rate for 128 crops a step, normally 4e-4, and 2e-4 when it goes on from another network")
    p.add_argument("--out", type=Path, help="with tasks and score: folder of the finished files, see above"); p.add_argument("--plan", type=Path, help="with tasks --for use: folder with the choices.json of --for test, normally that of the version")
    p.add_argument("--split", choices=["val", "test"], default="val"); p.add_argument("--boxes", choices=["teacher", "student"], default="teacher"); p.add_argument("--each", action="store_true", help="show every tag"); p.add_argument("--small", action="store_true"); a = p.parse_args(); HOME.mkdir(parents=True, exist_ok=True); clock = time.time(); END = clock + 60 * a.minutes if a.minutes else END
    if a.name and not re.fullmatch("[a-z0-9]+", a.name): sys.exit("--name: small letters and digits only")
    a.count = (PAINT if a.name else 104) if a.count is None else a.count
    if a.fresh and a.minutes: sys.exit("--fresh would start again with every piece: use it without --minutes")
    parts = ["train", "val", "dream"] + ["test"] * (a.use == "use"); steps = dict(all=lambda: everything(a, a.use), boxes=boxes, dream=lambda: paint(a), crops=lambda: next_lot(a, a.use, False) if a.name else [make_crops(p) for p in parts], answers=lambda: next_lot(a, a.use) if a.name else answers(parts), general=lambda: (general_wide if a.name else general)(a, a.use), pairs=lambda: [pairs(p) for p in parts + ["words"]], tasks=lambda: tasks(a, a.use), score=lambda: score(a))
    try: steps[a.do]()
    except More: say(f"{a.do}: {(time.time() - clock) / 60:.0f} minutes are over, everything is saved. The same command goes on"); sys.exit(75)
    say(f"{a.do} ready, {(time.time() - clock) / 60:.1f} min")
