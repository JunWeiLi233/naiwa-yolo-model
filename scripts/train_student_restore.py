"""Train the student of the restore model: a small eraser and one small enlarger that copy restore.pt and detail.pt. Everything is written below runs/student/restore.

usage: train_student_restore.py prepare                      lists of pictures (train, val, test, real), with copies of the pictures that are outside this folder
       train_student_restore.py lessons [--total 110]        let the teacher restore damaged pictures and keep its answers on disk (needs prepare)
       train_student_restore.py erase [--steps N]            train the small eraser (needs prepare)
       train_student_restore.py grow [--steps N]             train the small enlarger (needs lessons)
       train_student_restore.py grow --second GROW.pt --name second --late 2      train it further, half with fresh lessons made from sharp training pictures (with letters), no critic
       train_student_restore.py export [--install]           write the three .onnx files; --install puts them into model/student
       train_student_restore.py score val|test               teacher and student on the same pictures, and a sheet to judge by eye
       train_student_restore.py peek erase|grow              a picture of what the student makes of validation pictures at this moment

The installed files were made with these commands, one after the other:
  eraser      erase
              erase --name second --second runs/student/restore/erase.pt --batch 8 --steps 40000 --hours 3 --lr 4e-4 --every 1000
              erase --name third --second runs/student/restore/erase_blend.pt --dots --truth .75 --batch 8 --steps 20000 --hours 1.6 --lr 2.5e-4 --every 1000       erase_blend.pt: .8 of the weights of the second training and .2 of the first
              export --parts erase --name third
  enlargers   grow
              grow --name second --second runs/student/restore/grow.pt --late 2 --steps 60000 --hours 2.2 --every 1000
              student_eight_restore.py make --grow runs/student/restore/grow_second.pt       lets them calculate in 8 bits
lessons, erase, grow and score can work in pieces: with --minutes N they stop after N minutes with exit code 75 ("more to do").
The same command goes on where it stopped, also after a crash, and ends with 0 when all is done.
Only pictures of the teacher's own training list are learned from. Pictures with a real watermark are the test and never used here.
"""
import argparse, colorsys, copy, functools, hashlib, json, math, os, random, shutil, sys, time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageOps
from torch.nn.utils.parametrize import cached, is_parametrized

sys.path.insert(0, str(Path(__file__).parent))
import restore_data as D
from restore_data import FILTERS, caption, damage, jpeg, load, sample, stamp, u8
from restore_nets import Critic, Eraser, Upscaler
from student_restore_nets import Fixed, Grower, SmallEraser
from train_restore import Look, cached as opened, cut as windows_of, erase_item, erase_score, fixed, paste, psnr, tensor

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "runs" / "student" / "restore"
LISTS, LESSONS = HERE / "lists.json", HERE / "lessons"
DEV = os.environ.get("NAIWA_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
MORE, BEGAN = 75, time.time()  # the exit code for "more to do"
TWINS = {"aag_0533.jpg"}  # shows the same as the test picture aag_0206.jpg, only smaller and mirrored; dataset_v15 has them in different groups
MARKED = {"local_0033.jpg", "aag_0252.jpg", "aag_0271.jpg", "images_183.jpg", "whx_0004.jpg", "whx_0016.jpg", "animal_0117.jpg", "animal_0240.jpg"}  # have a real watermark, a rest of one or a photographer's name: overlooked in the teacher's lists, left out by grow --second
bce = F.binary_cross_entropy_with_logits


def lists(): return json.load(open(LISTS)) if LISTS.exists() else sys.exit("first run: train_student_restore.py prepare")
def auto(on=True): return torch.autocast(DEV, dtype=torch.bfloat16, enabled=on and DEV != "cpu")
def late(a): return a.minutes and time.time() - BEGAN > a.minutes * 60  # time to stop for now
def pause(what): print(f"{what}. More to do: start the same command again", flush=True); sys.exit(MORE)
def picture(x): return Image.fromarray((x.float().clamp(0, 1) * 255).round().byte().permute(1, 2, 0).cpu().numpy())


# ---------------------------------------------------------------- prepare

def prepare(a):
    """erase / sharp: the teacher's own lists. test: pictures without a watermark that the teacher never saw. real: pictures with one, only for the test."""
    if LISTS.exists() and not a.more: print(f"{LISTS} is there already"); return  # without --more the pictures with a real watermark would be lost
    big, sharp = json.load(open(ROOT / "runs/restore/lists.json")), json.load(open(ROOT / "runs/restore/lists_sharp.json")); more = json.load(open(a.more)) if a.more else {}
    out = {"erase": {**big, "test": more.get("test") or sharp["test"]}, "sharp": sharp, "real": more.get("real", []) + ([str(Path(a.more).with_name("example.png"))] if a.more and Path(a.more).with_name("example.png").exists() else [])}
    pictures = HERE / "pictures"; pictures.mkdir(parents=True, exist_ok=True); gone = 0

    def keep(f):
        nonlocal gone
        f = Path(f)
        if ROOT in f.parents: return str(f) if f.exists() else None
        to = pictures / f"{f.parent.name}_{f.name}"
        if not to.exists() and f.exists(): shutil.copy2(f, to)
        gone += not to.exists(); return str(to) if to.exists() else None
    out = {k: {q: [g for f in v if (g := keep(f))] for q, v in p.items()} if isinstance(p, dict) else [g for f in p if (g := keep(f))] for k, p in out.items()}
    # nothing the students learn from may be a test picture or nearly the same as one. In the animal pictures called _mix, 奶蛙 cut out of test and val pictures were pasted
    meta = json.load(open(ROOT / "dataset_v15/meta.json")); group = lambda f: meta.get(Path(f).name, {}).get("group") or f
    held = {v for f in out["erase"]["test"] + out["sharp"]["test"] + out["erase"]["val"] + out["sharp"]["val"] + out["real"] for v in (f, group(f))}
    for p in ("erase", "sharp"):
        for q in ("train", "extra"): before = len(out[p][q]); out[p][q] = [f for f in out[p][q] if f not in held and group(f) not in held and Path(f).name not in TWINS and not f.endswith("_mix.jpg")]; print(f"{p} {q}: {len(out[p][q])} pictures" + (f", {before - len(out[p][q])} left out because they are held back" if before > len(out[p][q]) else ""))
        for q in ("val", "test"): print(f"{p} {q}: {len(out[p][q])} pictures")
    json.dump(out, open(LISTS, "w"), ensure_ascii=False, indent=0); print(f"real watermarks, only for the test: {len(out['real'])}. {gone} pictures are missing. Saved {LISTS}")
    if a.stock and Path(a.stock).exists(): shutil.copy2(a.stock, HERE / "realesrgan.pt"); print("kept the plain Real-ESRGAN weights for the comparison")


# ---------------------------------------------------------------- lessons: the teacher's answers

class Teacher:
    """restore.py without its library, in half precision where that changes nothing visible."""

    def __init__(self, detail=True):
        from restore import Restore, resize
        self.r, self.resize = Restore(device=DEV, library=None, **({} if detail else dict(detail=None))), resize
        if DEV != "cpu": net = self.r.upscaler.half(); self.r.upscaler = lambda x: net(x.half()).float()
        if detail:  # the same result with much less memory: the pixels ask in groups, not all at once
            import restore_sd

            def ask(self, x, ctx=None):
                ctx = x if ctx is None else ctx; q, k, v = (f(z).unflatten(-1, (self.heads, -1)).transpose(1, 2).contiguous() for f, z in ((self.to_q, x), (self.to_k, ctx), (self.to_v, ctx)))
                return self.to_out[0](torch.cat([F.scaled_dot_product_attention(p, k, v) for p in q.split(2048, 2)], 2).transpose(1, 2).flatten(2))
            restore_sd.Attention.forward = ask

    @torch.no_grad()
    def half(self, low, whole, clean=True):
        """Without watermark, and after the detail step. whole: the long side of the whole picture, when low is only a part of it."""
        h, w = low.shape[2:]; x = self.r.erase(low)[0] if clean else low; amount = min(max(.75 - (whole - 500) / 1500, .4), .75)
        return x, self.r.refine(x, self.r.enlarge(x), amount, round(max(h, w) * max(800, whole) / whole))

    def __call__(self, low, times, clean=True):
        """low: 1 x 3 x h x w. The finished picture, `times` as large. clean: remove watermarks first."""
        h, w = low.shape[2:]; return self.r.grow(self.half(low, max(h, w), clean)[1], h * times, w * times)

    @torch.no_grad()
    def window(self, low, times, whole, r, most=512, edge=16):
        """The same for a random part, because the last enlargement is the slowest step. Returns (without watermark, finished, top, left); the first two are only the part, top and left where it was in low."""
        h, w = low.shape[2:]; x, y = self.half(low, whole); H, W = y.shape[2:]
        if max(H, W) <= most * 1.1 or max(h, w) * times <= 1.1 * max(H, W): return x, self.r.grow(y, h * times, w * times), 0, 0
        t, l = (r.randint(0, max(v - most, 0)) for v in (H, W)); b, e = min(t + most, H), min(l + most, W); full = torch.zeros(1, 3, 4 * H, 4 * W, device=y.device); full[..., 4 * t:4 * b, 4 * l:4 * e] = self.r.enlarge(y[..., t:b, l:e]); full = self.resize(full, h * times, w * times)
        # only what lies inside, away from the cut, and in steps of 8 small pixels
        side = lambda a, z, n, m: (0 if a == 0 else math.ceil((a + edge) * m / n / 8) * 8, m if z == n else int((z - edge) * m / n / 8) * 8); (i0, i1), (j0, j1) = side(t, b, H, h), side(l, e, W, w)
        return x[..., i0:i1, j0:j1], full[..., i0 * times:i1 * times, j0 * times:j1 * times], i0, j0


def room(whole): return int(min(512 * whole / 800, 448))  # the longest side of a lesson: with it the detail model works on at most 512 pixels, which is 4 times faster than 800 and shows as much


def plan(r, L, made=.75):
    """One damaged picture: (damaged, times, the true picture or None, how much real detail the true picture has, its long side, file)."""
    if r.random() > made:  # a small picture as people upload it, with the damage it came with
        while True:
            f = r.choice(L["small"]); im = load(f)
            if 150 <= max(im.size) <= 1000 and min(min(im.size), room(max(im.size))) >= (136 if max(im.size) > 512 else 72): break
        w, h = im.size; whole = max(w, h); times = 8 if whole <= 256 else 4 if whole <= 512 else 2; s = room(whole); x, y = r.randint(0, max(w - s, 0)), r.randint(0, max(h - s, 0)); a = np.asarray(im)[y:y + s, x:x + s]
        h, w = (v // 8 * 8 for v in a.shape[:2]); return a[:h, :w], times, None, 0., whole, f
    f = r.choice(L["extra"] if r.random() < .22 else L["train"]); im = load(f); k = r.random()
    whole = math.exp(r.uniform(*map(math.log, (150, 300) if k < .5 else (300, 560) if k < .8 else (560, 1100)))); whole = max(whole, 104 * max(im.size) / min(im.size))
    times = 8 if whole <= 256 else 4 if whole <= 560 else 2; patch = int(min(whole * min(im.size) / max(im.size), room(whole))) // 8 * 8
    low, _, big, _ = sample(r, im, patch, times, whole, p_mark=.25, p_caption=.4); return low, times, big, min(max(im.size) / (whole * times), 1.), whole, f


def lessons(a):
    """Stops for good when there are enough lessons, or when the teacher has worked for --total minutes and there are at least --least."""
    L = lists(); T = None; sharp = {k: set(v) for k, v in L["sharp"].items()}; clock = Path(a.lessons) / "minutes.json"; clock.parent.mkdir(parents=True, exist_ok=True); used = json.load(open(clock)) if clock.exists() else 0.
    for part, most in (("val", a.val), ("train", a.most)):
        to = Path(a.lessons) / part; to.mkdir(exist_ok=True); q = {"train": L["sharp"][part], "extra": L["sharp"]["extra"] if part == "train" else L["sharp"][part], "small": [f for f in L["erase"][part] if f not in sharp[part]]}; spent = []
        for n in range(most):
            if (to / f"{n:05d}.json").exists(): continue
            if part == "train" and used >= a.total and n >= a.least: break
            if late(a): pause(f"{n} lessons in {to}, {used:.0f} of {a.total:.0f} minutes used")
            T = T or Teacher(); t = time.time(); r = random.Random(f"{part} {n}"); low, times, true, real, whole, f = plan(r, q); about = {"seed": f"{part} {n}", "file": f, "times": times, "long": round(whole), "real": round(real, 3)}
            x, top, i, j = T.window(tensor(low)[None].to(DEV), times, whole, r); h, w = x.shape[2:]
            if not torch.isfinite(top).all(): print(f"{part} {n}: the teacher's answer is broken, left out"); json.dump({**about, "broken": True}, open(to / f"{n:05d}.json", "w")); continue
            np.save(to / f"{n:05d}_low.npy", low); np.save(to / f"{n:05d}_x.npy", np.array(picture(x[0]))); np.save(to / f"{n:05d}_top.npy", np.array(picture(top[0])))
            if true is not None: np.save(to / f"{n:05d}_true.npy", np.ascontiguousarray(true[i * times:(i + h) * times, j * times:(j + w) * times]))
            json.dump({**about, "at": [i, j]}, open(to / f"{n:05d}.json", "w"))  # written last: without it the lesson does not count
            del x, top; torch.mps.empty_cache() if DEV == "mps" else None; spent.append(time.time() - t); used += spent[-1] / 60; json.dump(used, open(clock, "w"))
            if len(spent) % 10 == 0 or len(spent) < 5: print(f"{part} {n + 1}: {np.mean(spent[-10:]):.1f} s each, {used:.0f} min", flush=True)
        print(f"{part}: {len(list(to.glob('[0-9]*.json')))} lessons in {to}", flush=True)


# ---------------------------------------------------------------- the parts of a lesson the enlarger learns from

class Parts(torch.utils.data.IterableDataset):
    """Each item holds four outputs of SIDE pixels: x4 of a tiny picture, x2 on top of that result, x4 of a small picture, x2 of a middle-sized one."""
    SIDE = 256

    def __init__(self, folder):
        self.all = {8: [], 4: [], 2: []}
        for f in sorted(Path(folder).glob("*.json")):
            m = json.load(open(f))
            if not m.get("broken"): self.all[m["times"]].append((str(f)[:-5], m["real"]))
        for k, v in self.all.items():
            if not v: sys.exit(f"{folder} has no lessons that enlarge {k} times: run more lessons")

    def get(self, name, kind): return np.load(f"{name}_{kind}.npy", mmap_mode="r")  # reads only what is needed. Not kept open: a Mac allows only 256 open files

    def part(self, r, times):
        """A square part: small picture, teacher's answer and truth, the last two `times` as large."""
        name, real = r.choice(self.all[times]); x, top = self.get(name, "x"), self.get(name, "top"); s = self.SIDE // 4 if times > 2 else self.SIDE // 2; best = None
        for _ in range(r.choice([1, 3, 6])):  # parts with something to see are chosen more often
            i, j = (r.randrange(0, max(v - s, 0) + 1) for v in x.shape[:2]); v = float(cv2.Laplacian(np.asarray(x[i:i + s, j:j + s]), cv2.CV_32F).std())
            if best is None or v > best[0]: best = v, i, j
        _, i, j = best; cut = lambda a, k: np.asarray(a[i * k:(i + s) * k, j * k:(j + s) * k]); x = cut(x, 1)
        if r.random() < .25: x = jpeg(r, x, 75, 95)  # a little more damage does not change the answer
        turn = r.randrange(8); fix = lambda a: np.ascontiguousarray(np.rot90(a[:, ::-1] if turn > 3 else a, turn % 4)); x, top = fix(x), fix(cut(top, times)); true = fix(cut(self.get(name, "true"), times)) if real else top
        if r.random() < .4:  # another light and other colours, the same for all three, because the same pictures come often
            order = r.sample(range(3), 3) if r.random() < .3 else [0, 1, 2]; k, b = [r.uniform(.8, 1.15) for _ in range(3)], r.uniform(-20, 20); curve = np.stack([np.clip(np.arange(256) * q + b, 0, 255).round().astype(np.uint8) for q in k])
            x, top, true = (np.stack([curve[c][v[..., o]] for c, o in enumerate(order)], -1) for v in (x, top, true))
        return (torch.from_numpy(v).permute(2, 0, 1) for v in (x, top, true)), real

    def item(self, r):
        S, H = self.SIDE, self.SIDE // 2
        (x8, t8, u8_), real8 = self.part(r, 8); half = lambda t: F.interpolate(t[None].float(), (S, S), mode="bicubic", antialias=True)[0].clamp(0, 255).round().byte()
        i, j = r.randrange(0, H + 1, 8), r.randrange(0, H + 1, 8); cut = lambda t: t[:, 2 * i:2 * i + S, 2 * j:2 * j + S]
        (x4, t4, u4), real4 = self.part(r, 4); blurry = r.random() < .3; (x2, t2, u2), real2 = self.part(r, 4 if blurry else 2)
        if blurry: x2 = F.interpolate(x2[None].float(), (H, H), mode="bicubic", align_corners=False)[0].clamp(0, 255).round().byte()  # student_restore.py also enlarges some pictures a little before it runs x2
        return torch.stack([x8, x4]), x2, torch.stack([half(t8), t4, cut(t8), t2]), torch.stack([half(u8_), u4, cut(u8_), u2]), torch.tensor([min(real8 * 2, 1), real4, real8, real2]), torch.tensor([i, j])

    def __iter__(self):
        torch.set_num_threads(1); cv2.setNumThreads(1); r = random.Random(torch.initial_seed())
        while True: yield self.item(r)


class Fresh:
    """For grow --second: new lessons without a teacher, thrown anew every time. A sharp training picture is made small and damaged; the truth is the picture itself.
    Many have letters drawn on them, because the first training had seen few: white letters on red stayed pink, thin letters pale."""

    def __init__(self, sharp, extra, letters, twice=.2): self.sharp, self.extra, self.letters, self.twice = sharp, extra, letters, twice

    def part(self, r, times, side):
        """(small damaged part of `side` pixels, the truth `times` as large, how much real detail the truth has, whether there are letters)"""
        more = 16; D.font.cache_clear() if D.font.cache_info().currsize > 60 else None; im = load(r.choice(self.extra if self.extra and r.random() < .22 else self.sharp)); long, short = max(im.size), min(im.size)  # nothing is kept in memory: four workers with it took 4 GB. A wider part is damaged and then cut, so the 8 x 8 blocks of JPEG lie anywhere
        whole = r.uniform(120, 260) if times == 8 else long / times * r.uniform(.6, 1.05); whole = max(whole, (side + more) * long / short); k = long / whole; S = min((side + more) * k, short)  # k: pixels of the picture for one small pixel
        if r.random() < .5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
        where = None; W, H = im.size
        if r.random() < self.letters:
            before = np.asarray(im, np.int16); im = letters(r, im.copy()); where = np.argwhere(np.abs(np.asarray(im, np.int16) - before).max(2)[::4, ::4] > 40) * 4
        if where is not None and len(where) and r.random() < .85: y, x = where[r.randrange(len(where))]; x, y = (min(max(v - r.uniform(.2, .8) * S, 0), n - S) for v, n in ((x, W), (y, H)))
        else:
            where, best = None, None
            for _ in range(r.choice([1, 3, 6])):  # parts with something to see are chosen more often, as in Parts
                x, y = r.uniform(0, max(W - S, 0)), r.uniform(0, max(H - S, 0)); v = float(cv2.Laplacian(np.asarray(im.resize((side, side), Image.BOX, (x, y, min(x + S, W), min(y + S, H)))), cv2.CV_32F).std())
                if best is None or v > best[0]: best = v, x, y
            _, x, y = best
        n = (side + more) * times; true = np.asarray(im.resize((n, n), Image.LANCZOS if k > times else Image.BICUBIC, (max(x, 0), max(y, 0), min(x + S, W), min(y + S, H))), np.float32)
        if r.random() < .3: true = np.clip(255 * (true / 255) ** r.uniform(.7, 1.4) * np.array([r.uniform(.9, 1.1) for _ in range(3)], np.float32), 0, 255)
        if r.random() < .1: true = true[..., r.sample(range(3), 3)]  # letters and outlines of every colour
        q = r.random(); low = (damage_light if q < .4 else damage_twice if q > 1 - self.twice else damage)(r, true, (side + more, side + more)); i, j = r.randrange(more + 1), r.randrange(more + 1); low, true = low[i:i + side, j:j + side], u8(true)[i * times:(i + side) * times, j * times:(j + side) * times]
        turn = r.randrange(8) if where is None or r.random() < .3 else 0; fix = lambda a: torch.from_numpy(np.ascontiguousarray(np.rot90(a[:, ::-1] if turn > 3 else a, turn % 4))).permute(2, 0, 1); return fix(low), fix(true), min(long / (whole * times), 1.), where is not None


def damage_twice(r, a, size):
    """Enlarged by some program before it was shared: more pixels than detail, and saved twice. Shrunk over all pixels: the other FILTERS skip most of them at this scale (5 to 11 times) and leave jagged outlines."""
    w, h = size; k = r.uniform(.35, .75); a = jpeg(r, u8(cv2.resize(a, (max(int(w * k), 8), max(int(h * k), 8)), interpolation=cv2.INTER_AREA)), 60, 95)
    return jpeg(r, cv2.resize(a, (w, h), interpolation=r.choice([cv2.INTER_LINEAR, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4])), 60, 95)


def letters(r, im):
    """A caption as in restore_data.py, or more often than there: light letters on a strong colour, and small ones."""
    if r.random() < .5: return caption(r, im)
    W, H = im.size; d = ImageDraw.Draw(im); face = r.choice(D.FACES); hue = lambda s, v: tuple(int(255 * c) for c in colorsys.hsv_to_rgb(r.choice([0, .97, .02, r.random(), r.random()]), s, v))
    strong, pale = hue(r.uniform(.7, 1), r.uniform(.35, .95)), r.choice([(255, 255, 255)] * 4 + [hue(r.uniform(0, .3), 1.), (255, 225, 77), (0, 0, 0)]); back, ink = (strong, pale) if r.random() < .8 else (pale, strong)
    y = H * r.uniform(0, .5); size = int(W * r.uniform(.035, .13))
    for _ in range(r.randint(1, 4)):
        t = "".join(r.choice(D.COMMON if r.random() < .85 else D.HAN) for _ in range(r.randint(2, 12))) if r.random() < .75 else D.name(r) + r.choice(["", " ", "!"]) + D.digits(r)[:r.randint(0, 6)]; f = D.font(face, max(size, 9)); w = d.textlength(t, font=f); p = size * r.uniform(.1, .4)
        if w + 2 * p > W: size = int(size * (W * .9) / (w + 2 * p)); f = D.font(face, max(size, 9)); w = d.textlength(t, font=f)
        x = r.uniform(p, max(W - w - p, p + 1))
        if y + size * 1.3 + p > H: break
        d.rounded_rectangle((x - p, y, x + w + p, y + size * 1.25 + p), r.choice([0, size * .3]), fill=back); d.text((x, y + p * .4), t, font=f, fill=ink, stroke_width=r.choice([0, 0, max(size // 22, 1)]), stroke_fill=ink); y += size * 1.25 + p + r.choice([0, size * r.uniform(.1, 1)])
    return im


class Mixed(Parts):
    """For grow --second: like Parts, but every part is fresh with the chance `share`. Gives one thing more: which of the four outputs are fresh (their target is the truth)."""

    def __init__(self, folder, fresh, share, out=()):
        super().__init__(folder); self.fresh, self.share = fresh, share
        self.all = {k: [v for v in w if json.load(open(v[0] + ".json"))["file"] not in out] for k, w in self.all.items()}

    def item(self, r):
        S, H = self.SIDE, self.SIDE // 2; x4, x2, top, true, real, at = super().item(r); new = torch.zeros(4, dtype=torch.bool); i, j = at.tolist()
        half = lambda t: F.interpolate(t[None].float(), (S, S), mode="bicubic", antialias=True)[0].clamp(0, 255).round().byte()
        if r.random() < self.share:  # tiny: enlarged twice. The second enlargement starts from the student's own result
            x, t, q, _ = self.fresh.part(r, 8, S // 4); x4[0], true[0], true[2] = x, half(t), t[:, 2 * i:2 * i + S, 2 * j:2 * j + S]; top[0], top[2] = true[0], true[2]; real[0], real[2] = min(2 * q, 1), q; new[0] = new[2] = True
        if r.random() < self.share: x4[1], true[1], real[1], _ = self.fresh.part(r, 4, S // 4); top[1] = true[1]; new[1] = True
        if r.random() < self.share: x2[:], true[3], real[3], _ = self.fresh.part(r, 2, H); top[3] = true[3]; new[3] = True
        return x4, x2, top, true, real, at, new


def chroma(t): r, g, b = t.unbind(1); y = .299 * r + .587 * g + .114 * b; return torch.stack([.564 * (b - y), .713 * (r - y)], 1)


def match_second(out, top, true, real, new, a, e=8):
    """Stored lessons: near the teacher, and a little near the truth. Fresh ones: near the truth. Both: outlines (steps between neighbours) and colours of small areas count extra.
    Where the truth has less detail than its size promises, it is compared at half the size."""
    cut = lambda t: t[..., e:-e, e:-e]; o, t, u = (cut(v).flatten(0, 1) for v in (out, top, true)); real, new = real.flatten(), new.flatten().float(); small = lambda v, k=2: F.avg_pool2d(v, k); mean = lambda d: d.mean((1, 2, 3))
    rise = lambda d: mean((d[..., 1:] - d[..., :-1]).abs()) + mean((d[..., 1:, :] - d[..., :-1, :]).abs()); so, su = small(o), small(u); fine, half = (real > .8).float(), ((real > .4) & (real <= .8)).float()
    d, near = o - t, lambda g: mean((o - g).abs()); truth = fine * mean((o - u).abs()) + half * mean((so - su).abs()); lines = fine * rise(o - u) + half * rise(so - su); known = new * (fine + half)
    pix = ((1 - new) * (near(t) + a.true * truth) + new * (1 + a.true) * truth).mean(); edge = ((1 - new) * rise(d) + new * lines).mean(); goal = torch.where(new[:, None, None, None] > 0, u, t); hue = ((1 - new + known) * mean(small(chroma(o) - chroma(goal), 4).abs())).mean()
    return pix, edge, hue, (new * truth).sum() / (known.sum() + 1e-3)


def grown(net, x4, x2, at):
    """All outputs of one batch: x4 (tiny), x4 (small), x2 on a part of the first, x2."""
    b = len(x4); H = Parts.SIDE // 2; one = net(x4.flatten(0, 1), 4).unflatten(0, (b, 2)); again = torch.stack([o[:, i:i + H, j:j + H] for o, (i, j) in zip(one[:, 0].detach().float().clamp(0, 1), at.tolist())])
    two = net(torch.cat([again, x2]), 2).unflatten(0, (2, b)).transpose(0, 1); return torch.cat([one, two], 1).float()  # batch x 4 x 3 x SIDE x SIDE


def match(out, top, true, real, e=8):
    """Distance to the teacher's answer, and to the true picture as far as that one has detail (a small photo that was enlarged for the lesson is compared at its own size)."""
    cut = lambda t: t[..., e:-e, e:-e]; o, t, u = (cut(v).flatten(0, 1) for v in (out, top, true)); real = real.flatten(); small = lambda v: F.avg_pool2d(v, 2)
    d1, d2 = (o - u).abs().mean((1, 2, 3)), (small(o) - small(u)).abs().mean((1, 2, 3)); fine, half = (real > .8).float(), ((real > .4) & (real <= .8)).float()
    return (o - t).abs().mean(), (d1 * fine + d2 * half).sum() / len(o)


# ---------------------------------------------------------------- training

def way(a, step, minutes):
    """How much of the training is done, 0 to 1: counted in steps or in hours, whichever is further. So it ends in time also when others use the GPU."""
    return max(step / a.steps, minutes / 60 / a.hours if a.hours else 0)


class Run:
    """The parts all trainings share: pace, average, saving, going on after a stop."""

    def __init__(self, a, name, net, critic, lr, clr, look=True):
        self.a, self.net, self.critic, self.lr, self.clr, self.i, self.spent, self.judged = a, net.to(DEV), critic.to(DEV), a.lr or lr, clr, 0, 0., 0; self.look = Look(str(ROOT / "yolo11m.pt")).to(DEV) if look else None
        self.file = HERE / f"{name}{'_' + a.name if a.name else ''}.pt"; self.ema = copy.deepcopy(self.net).requires_grad_(False)
        self.opt = torch.optim.AdamW(self.net.parameters(), self.lr, (.9, .99), weight_decay=1e-4); self.copt = torch.optim.Adam(self.critic.parameters(), clr, (.5, .99)); self.avg = {}; self.saved = self.t = time.time()
        if self.file.exists() and not a.over:
            s = torch.load(self.file, map_location="cpu", weights_only=True)
            self.net.load_state_dict(s["net"]); self.ema.load_state_dict(s["ema"]); self.critic.load_state_dict(s["critic"]); self.opt.load_state_dict(s["opt"]); self.copt.load_state_dict(s["copt"]); self.i, self.spent, self.judged = s["step"], s["minutes"], s["judged"]; print(f"going on at step {self.i}, {self.spent:.0f} minutes used", flush=True)
        print(f"{sum(p.numel() for p in self.net.parameters()) / 1e6:.2f} million weights, at most {a.steps} steps{f' or {a.hours} hours' if a.hours else ''} on {DEV}", flush=True)

    def minutes(self): return self.spent + (time.time() - self.t) / 60
    def way(self): return way(self.a, self.i, self.minutes())
    def judging(self): return self.way() > self.a.late                        # the critic starts late ...
    def feared(self): return self.judged > min(200, .05 * self.a.steps)      # ... and learns alone first

    def pace(self):
        self.i += 1; p = min(self.way(), 1)
        for o, lr in ((self.opt, self.lr), (self.copt, self.clr)):
            for g in o.param_groups: g["lr"] = lr * min(self.i / min(200, .05 * self.a.steps), 1) * (.02 + .98 * (1 + math.cos(math.pi * p)) / 2)

    def learn(self, loss, **shown):
        """One step of the student. shown: numbers for the log."""
        self.opt.zero_grad(set_to_none=True); loss.backward(); size = torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.)
        if self.i % 25 == 0 and not torch.isfinite(size): self.stop()
        self.opt.step(); self.stepped = time.time(); keep = 1 - min(.999, self.i / (self.i + 50))
        with torch.no_grad(): torch._foreach_lerp_(list(self.ema.parameters()), list(self.net.parameters()), keep)
        for k, v in shown.items(): v = v.detach().float(); self.avg[k] = self.avg[k] * .98 + v * .02 if k in self.avg else v

    def stop(self): sys.exit(f"step {self.i}: the numbers are broken (NaN). The same command goes on from the last saved state; give it a smaller --lr, now {self.lr}")

    def says(self, x):
        """The critic's answer. Its weights are worked out in full precision first: that step does not exist in half precision on a Mac."""
        with cached():
            for m in self.critic.modules():
                if is_parametrized(m): m.weight
            with auto(): return self.critic(x).float()

    def judge(self, real, fake, where=None):
        """One step of the critic."""
        self.critic.requires_grad_(True); self.judged += 1
        v, u = self.says(real), self.says(fake); c = bce(v, torch.ones_like(v), reduction="none") + bce(u, torch.zeros_like(u), reduction="none"); c = c.mean() if where is None else (c * where).sum() / (where.sum() + 1)
        self.copt.zero_grad(set_to_none=True); c.backward(); self.copt.step(); self.avg["critic"] = self.avg.get("critic", c.detach()) * .98 + c.detach() * .02

    def fooled(self, fake, where=None):
        self.critic.requires_grad_(False)
        v = self.says(fake); v = bce(v, torch.ones_like(v), reduction="none"); return v.mean() if where is None else (v * where).sum() / (where.sum() + 1)

    def report(self, score):
        """Returns True when the training is over."""
        over = self.way() >= 1
        if self.i % self.a.every == 0 or over:
            now = {k: v.item() for k, v in self.avg.items()}
            if not all(map(math.isfinite, now.values())): self.stop()
            print(f"{self.i} {self.minutes():.1f} min " + " ".join(f"{k} {v:.4f}" for k, v in now.items()) + f" | {score()}", flush=True); self.save()
        elif time.time() - self.saved > 420: self.save()
        if not over and late(self.a):
            if self.saved < self.stepped: self.save()
            pause(f"saved at step {self.i}, {self.minutes():.0f} minutes used, {self.way():.0%} done")
        return over

    def save(self):
        if not torch.isfinite(sum(p.detach().float().sum() for net in (self.net, self.critic) for p in net.parameters())): self.stop()  # never over the last good state
        self.saved = time.time(); part = self.file.with_suffix(".part"); torch.save({"net": self.net.state_dict(), "ema": self.ema.state_dict(), "critic": self.critic.state_dict(), "opt": self.opt.state_dict(), "copt": self.copt.state_dict(), "step": self.i, "minutes": self.minutes(), "judged": self.judged}, part); part.replace(self.file)


class Stream(torch.utils.data.IterableDataset):
    def __init__(self, item, *args): self.item, self.args = item, args

    def __iter__(self):
        torch.set_num_threads(1); cv2.setNumThreads(1); r = random.Random(torch.initial_seed())
        while True: yield self.item(r, *self.args)


def loader(data, batch, workers, start=0):
    torch.manual_seed(1000 + start)  # after a stop the pictures must not be the same ones again
    return iter(torch.utils.data.DataLoader(data, batch, num_workers=workers, prefetch_factor=4 if workers else None, persistent_workers=workers > 0))


WINDOW = 144  # Look and the critic cost more than the student itself, so they see a part of this size


def on_mark(m):
    """The left upper corner of a window on the watermark of each picture."""
    out = []
    for q in m[:, 0]:
        at = torch.nonzero(q > .03); y, x = at[random.randrange(len(at))].tolist() if len(at) else (random.randrange(len(q)), random.randrange(len(q)))
        out.append([min(max(v - random.randrange(WINDOW), 0), len(q) - WINDOW) for v in (x, y)])
    return torch.tensor(out)


class Repeats(random.Random):
    """Dice that always choose the watermark which is repeated all over the picture."""
    def choices(self, these, *args, **more): return ["tile"] if "tile" in these else super().choices(these, *args, **more)


def second_item(r, files, extra, wrong, side):
    """For --second: larger parts, more repeated and more dark watermarks, and places without one where the student saw one."""
    if wrong and r.random() < .14:
        f, k, x, y = r.choice(wrong); im = opened(f); k *= r.uniform(.8, 1.25); k = max(k, side / min(im.size)); im = im.resize((max(round(im.width * k), side), max(round(im.height * k), side)), Image.BICUBIC if k > 1 else Image.LANCZOS)
        x, y = (int(min(max(v * n - r.uniform(.15, .85) * side, 0), n - side)) for v, n in ((x, im.width), (y, im.height))); a = np.asarray(im)[y:y + side, x:x + side]
        if r.random() < .5: a = a[:, ::-1]
        if r.random() < .3: a = u8(np.clip(255 * (a / 255.) ** r.uniform(.75, 1.35), 0, 255))
        a = np.ascontiguousarray(a); return tensor(jpeg(r, a, 70, 95) if r.random() < .5 else a), tensor(a), torch.zeros(1, side, side)
    im = opened(r.choice(extra if extra and r.random() < .15 else files)); dark = r.random() < .06; im = ImageOps.invert(im) if dark else im  # a white watermark on a negative is a dark one on the picture
    low, clean, _, m = sample(Repeats(r.getrandbits(64)) if r.random() < .12 else r, im, side, 1, math.exp(r.uniform(math.log(max(230, side)), math.log(1000))), p_mark=.8, p_caption=.5)
    low, clean = (255 - v if dark else v for v in (low, clean)); return tensor(np.ascontiguousarray(low)), tensor(np.ascontiguousarray(clean)), torch.from_numpy(m.copy())[None]


def as_gif(r, a, b):
    """Few colours and a pattern of dots that hides the steps, as many programs save a GIF. Both pictures get the same colours and the same pattern."""
    n = np.array([[0]])
    for _ in range(3): n = np.block([[4 * n, 4 * n + 2], [4 * n + 3, 4 * n + 1]])
    h, w = a.shape[:2]; t = ((np.tile(n, (h // 8 + 1, w // 8 + 1))[:h, :w, None] + .5) / 64 - .5) * r.uniform(8, 48); no = Image.Dither.NONE; colours = Image.fromarray(u8(a)).quantize(r.choice([32, 64, 128, 256]), method=Image.Quantize.MEDIANCUT, dither=no)
    return tuple(np.asarray(Image.fromarray(u8(v + t)).quantize(palette=colours, dither=no).convert("RGB"), np.float32) for v in (a, b))


def third_item(r, files, extra, wrong, side, dotted):
    """For --dots: half of the lessons are made as student_restore.py sees a picture (whole, small ones 1.33 times as large), many of them GIF pictures with a pattern of dots. The first two trainings hardly had them, and the watermark was overlooked there."""
    if r.random() < .5: return second_item(r, files, extra, wrong, side)
    real = dotted and r.random() < .4; im = opened(r.choice(dotted if real else files)); k = min(1, 900 / max(im.size))
    if not real and r.random() < .6: k = min(k, math.exp(r.uniform(math.log(200), math.log(500))) / max(im.size))
    im = im.resize((max(round(im.width * k), 64), max(round(im.height * k), 64)), Image.LANCZOS) if k < 1 else im
    if r.random() < .5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if r.random() < .35: im = caption(r, im)
    clean = np.asarray(im, np.float32); k = r.random(); before, after = not real and k < .35, not real and .35 <= k < .65 or real and k < .2  # the pattern can be older than the watermark, or both were saved together
    if r.random() < .3: clean = np.clip(255 * (clean / 255) ** r.uniform(.75, 1.35), 0, 255)
    if before: clean, _ = as_gif(r, clean, clean)
    low, m = stamp(r, clean) if r.random() < .8 else (clean, np.zeros(clean.shape[:2], np.float32))
    if after: low, clean = as_gif(r, low, clean)
    if r.random() < .8: low = jpeg(r, u8(low), 70, 95)
    h, w = clean.shape[:2]; k = 1.33 if max(h, w) <= 500 else 1.; k = max(k, side / min(h, w)); H, W = max(round(h * k), side), max(round(w * k), side)  # the same resizing as in student_restore.py
    from student_restore import resize
    low, clean = (u8(255 * np.clip(resize(np.float32(v) / 255, H, W), 0, 1)) if (H, W) != (h, w) else u8(v) for v in (low, clean)); m = cv2.resize(m, (W, H), interpolation=cv2.INTER_LINEAR) if (H, W) != (h, w) else m
    ys, xs = np.nonzero(m > .1); x, y = r.randint(0, W - side), r.randint(0, H - side)
    if len(xs) and r.random() < .85: i = r.randrange(len(xs)); x, y = (int(min(max(v - r.uniform(.1, .9) * side, 0), n - side)) for v, n in ((xs[i], W), (ys[i], H)))
    return (*(tensor(np.ascontiguousarray(v[y:y + side, x:x + side])) for v in (low, clean)), torch.from_numpy(np.ascontiguousarray(m[y:y + side, x:x + side], np.float32))[None])


def with_dots(files):
    """The pictures that have a pattern of dots."""
    k = np.float32([[1, -1], [-1, 1]]) / 4; return [f for f in files if max((im := load(f)).size) <= 900 and np.median(np.abs(cv2.filter2D(np.asarray(im, np.float32).mean(2), -1, k))) > 2]


@torch.no_grad()
def seen_wrongly(net, teacher, files, longest=1024):
    """Where the student sees a watermark on pictures without one, and the teacher does not: (file, scale, x, y), x and y from 0 to 1. The pictures are looked at as student_restore.py does it."""
    out, n = [], 0
    for f in files:
        im = load(f); k = 1.33 if max(im.size) <= 500 else min(1, longest / max(im.size)); w, h = (max(round(v * k) // 16 * 16, 16) for v in im.size); x = tensor(np.asarray(im.resize((w, h), Image.BICUBIC)))[None].to(DEV)
        with auto(): z = net(x)[1].float()[0, 0] > 0
        if z.float().mean() < .0002: continue
        with auto(): t = F.max_pool2d((teacher(x)[1].float() > -1).float(), 31, 1, 15)[0, 0] > 0  # what the teacher finds may be a real one that nobody saw
        at = torch.nonzero(z & ~t).cpu().numpy(); n += len(at) > 0
        if len(at): out += [(f, k, (j + .5) / w, (i + .5) / h) for i, j in at[np.random.default_rng(0).choice(len(at), min(6, len(at)), replace=False)].tolist()]
    print(f"{n} of {len(files)} training pictures without a watermark where only the student sees one", flush=True); return out


def finished(a):
    """The training was started again although it is done."""
    f = HERE / f"{a.do}{'_' + a.name if a.name else ''}.pt"
    if a.over and a.minutes: sys.exit("--over would start again with every piece: use it without --minutes, or delete " + str(f))
    if a.over or not f.exists(): return False
    s = torch.load(f, map_location="cpu", weights_only=True, mmap=True); over = way(a, s["step"], s["minutes"]) >= 1; print(f"{f} is ready: {s['step']} steps in {s['minutes']:.0f} minutes. For more give it more --steps or --hours") if over else None; return over


def train_erase(a):
    """Learns the mask from the truth and the teacher's soft answer, and the picture from both the clean picture and the teacher's."""
    if finished(a): return
    L = lists()["erase"]; R = Run(a, "erase", SmallEraser(), Critic(32), 1e-3, 2e-4); teacher = Eraser().to(DEV).eval().requires_grad_(False)
    teacher.load_state_dict({k: v.float() for k, v in torch.load(ROOT / "model/restore.pt", map_location="cpu", weights_only=True)["erase"].items()})
    val = fixed(erase_item, a.val_items, L["val"], None); print("teacher    | " + erase_score(teacher, val, DEV), flush=True); over = False
    if a.second:  # a second training, from the weights of the first one
        if not R.i: R.net.load_state_dict(torch.load(a.second, map_location="cpu", weights_only=True)["ema"]); R.ema.load_state_dict(R.net.state_dict()); print("start      | " + erase_score(R.ema.eval(), val, DEV), flush=True)
        wrong = seen_wrongly(R.ema.eval(), teacher, L["train"] + L["extra"]); dots = with_dots(L["train"]) if a.dots else []; print(f"{len(dots)} pictures with a pattern of dots", flush=True) if a.dots else None
        data = loader(Stream(third_item, L["train"], L["extra"], wrong, a.side, dots) if a.dots else Stream(second_item, L["train"], L["extra"], wrong, a.side), a.batch, a.workers, R.i)
    else: data = loader(Stream(erase_item, L["train"], L["extra"]), a.batch, a.workers, R.i)
    while not over:
        R.pace(); b = next(data); at = on_mark(b[2]); x, clean, m = (t.to(DEV) for t in b); part = lambda t: windows_of(t, at, WINDOW)
        with torch.no_grad(), auto(): ty, tz = teacher(x)
        with auto(): y, z = R.net(x)
        y, z, ty, tp = y.float(), z.float(), ty.float().clamp(0, 1), tz.float().sigmoid(); t = F.max_pool2d((m > .03).float(), 3, 1, 1); p = z.sigmoid(); w = 1 + 30 * t
        goal = (a.truth + .1) * clean + (.9 - a.truth) * ty; away = lambda g: ((y - g).abs() * w).mean(); d = y - goal
        edge = ((d[..., 1:] - d[..., :-1]).abs() * w[..., 1:]).mean() + ((d[..., 1:, :] - d[..., :-1, :]).abs() * w[..., 1:, :]).mean()
        where = bce(z, a.truth * t + (1 - a.truth) * tp, pos_weight=torch.tensor(3., device=DEV)) + 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
        near = F.max_pool2d((m > .03).float(), 5, 1, 2); out, whole, near = part(paste(clean, y, near)), part(clean), part(near); pix = (a.truth + .1) * away(clean) + (.9 - a.truth) * away(ty)  # judged only where the watermark was
        seen = R.look(out, whole); loss = pix + .5 * edge + .3 * where + .2 * seen; more = {}
        if R.feared(): more["real"] = R.fooled(out, near); loss = loss + .01 * more["real"]
        R.learn(loss, pixel=pix, mask=where, look=seen, **more)
        if R.judging(): R.judge(whole, out.detach(), near)
        over = R.report(lambda: erase_score(R.ema.eval(), val, DEV))


def held(folder, n, seed=5):
    """The same validation parts every time."""
    P, r = Parts(Path(folder) / "val"), random.Random(seed); return [torch.stack(t) for t in zip(*[P.item(r) for _ in range(n)])]


def real_size(batch): return [t.to(DEV) if t.dtype != torch.uint8 else t.to(DEV).float() / 255 for t in batch]


@torch.no_grad()
def grow_score(net, look, val):
    """dB to the teacher's answer for each of the four kinds, dB to the true picture where it has all its detail, and the Look distance to the teacher."""
    e = [[] for _ in range(4)]; t, s = [], []
    for k in range(len(val[0])):
        x4, x2, top, true, real, at = real_size([v[k:k + 1] for v in val]); o = grown(net, x4, x2, at).clamp(0, 1)
        for i in range(4):
            e[i].append(psnr(o[0, i], top[0, i])); s.append(look(o[:, i], top[:, i]).item())
            if real[0, i] > .8: t.append(psnr(o[0, i], true[0, i]))
    return "to teacher " + " ".join(f"{n} {np.mean(v):.2f}" for n, v in zip(("x4", "x4b", "x2 again", "x2"), (e[0], e[1], e[2], e[3]))) + f" dB, to truth {np.mean(t):.2f} dB, look {np.mean(s):.4f}"


@torch.no_grad()
def grow_plain(val, look):
    class Plain(torch.nn.Module):
        def forward(self, x, times): return F.interpolate(x, scale_factor=float(times), mode="bicubic")
    return grow_score(Plain(), look, val)


def clean_lists(L):
    """The sharp training pictures and the other clean ones, without those that are nearly the same as a held-back picture, have a real watermark, or are held back in dataset_animals (val, test)."""
    near = json.load(open(ROOT / "runs/student/detect/near_copies.json")); near = set(near) | {v for w in near.values() for v in w}; bad = {f for p in ("erase", "sharp") for q in ("train", "extra") for f in L[p][q] if Path(f).name in near | MARKED or Path(f).parent.name in ("val", "test")}
    return [f for f in L["sharp"]["train"] if f not in bad], [f for f in L["sharp"]["extra"] if f not in bad], bad


def fresh_held(L, n=48):
    """Fresh parts of the val pictures for x4, the same every time: n without letters and n with them."""
    r = random.Random(9); out = [[], []]
    plain, lettered = Fresh(L["sharp"]["val"], None, 0, 0), Fresh(L["sharp"]["val"], None, 1, 0)
    while min(map(len, out)) < n:
        for k, p in enumerate((plain, lettered)):
            x, t, real, there = p.part(r, 4, Parts.SIDE // 4)
            if len(out[k]) < n and real > .95 and there == bool(k): out[k].append((x, t))
    return [[torch.stack(v) for v in zip(*q)] for q in out]


@torch.no_grad()
def fresh_score(run, val):
    """dB to the truth without letters and with them, and the dB of the colours alone. run: a function that enlarges 4 times."""
    out = []
    for x, t in val:
        o = torch.cat([run(v.to(DEV).float() / 255).float().clamp(0, 1) for v in x.split(8)]); t = t.to(DEV).float() / 255; o, t = (v[..., 8:-8, 8:-8] for v in (o, t))
        out += [np.mean([psnr(p, q) for p, q in zip(o, t)]), np.mean([psnr(p, q) for p, q in zip(chroma(o), chroma(t))])]
    return "fresh {:.2f} dB (colour {:.2f}), letters {:.2f} (colour {:.2f})".format(*out)


def train_grow_second(a):
    """Goes on from the finished enlarger: stored lessons of the teacher and as many fresh ones with the truth. With --late 2 there is no critic: it doubles the time, and in the first training the picture came no nearer to teacher or truth with it."""
    L = lists(); sharp, extra, bad = clean_lists(L); print(f"{len(sharp)} sharp pictures and {len(extra)} others for fresh lessons; {len(bad)} left out (held back or nearly the same as such a picture, or with a real watermark)", flush=True)
    R = Run(a, "grow", Grower(), Critic(32), 4e-4, 1e-4); val, newer = held(a.lessons, a.val_items), fresh_held(L); up = Upscaler().to(DEV).eval(); up.load_state_dict({k: v.float() for k, v in torch.load(ROOT / "model/restore.pt", map_location="cpu", weights_only=True)["upscale"].items()})
    says = lambda net: grow_score(net, R.look, val) + " | " + fresh_score(lambda x: net(x, 4), newer)
    if not R.i:
        R.net.load_state_dict(torch.load(a.second, map_location="cpu", weights_only=True)["ema"]); R.ema.load_state_dict(R.net.state_dict())
        with auto(): print("restore.pt alone | " + fresh_score(up, newer), flush=True)
        print("start | " + says(R.ema.eval()), flush=True)
    del up; data = loader(Mixed(Path(a.lessons) / "train", Fresh(sharp, extra, a.letters), a.fresh, bad), a.batch, a.workers, R.i); over = False
    while not over:
        R.pace(); batch = next(data); x4, x2, top, true, real, at = real_size(batch[:6]); new = batch[6].to(DEV)
        with auto(): out = grown(R.net, x4, x2, at)
        pix, edge, hue, truth = match_second(out, top, true, real, new, a); i, j = (random.randint(8, Parts.SIDE - WINDOW - 8) for _ in range(2)); o, t = (v.flatten(0, 1)[..., i:i + WINDOW, j:j + WINDOW] for v in (out, top)); more = {}
        soft = (new & (real <= .8)).flatten()[:, None, None, None]; seen = R.look(torch.where(soft, t, o), t)  # a truth without fine detail must not teach that blurry is right
        loss = pix + a.edge * edge + a.hue * hue + a.look * seen
        if R.feared(): more["real"] = R.fooled(o); loss = loss + a.critic * more["real"]
        R.learn(loss, pixel=pix, edge=edge, hue=hue, truth=truth, look=seen, **more)
        if R.judging(): R.judge(t, o.detach())
        over = R.report(lambda: says(R.ema.eval()))


def train_grow(a):
    if a.second and (HERE / f"grow{'_' + a.name if a.name else ''}.pt").resolve() == Path(a.second).resolve(): sys.exit("--second needs another --name, or it would write over the weights it starts from")
    if finished(a): return
    if a.second: return train_grow_second(a)
    R = Run(a, "grow", Grower(), Critic(32), 5e-4, 1e-4); val = held(a.lessons, a.val_items); print("plain enlarging | " + grow_plain(val, R.look), flush=True); data = loader(Parts(Path(a.lessons) / "train"), a.batch, a.workers, R.i); over = False
    while not over:
        R.pace(); x4, x2, top, true, real, at = real_size(next(data))
        with auto(): out = grown(R.net, x4, x2, at)
        pix, sure = match(out, top, true, real); i, j = (random.randint(8, Parts.SIDE - WINDOW - 8) for _ in range(2)); o, t = (v.flatten(0, 1)[..., i:i + WINDOW, j:j + WINDOW] for v in (out, top)); more = {}
        seen = R.look(o, t); loss = pix + a.true * sure + a.look * seen
        if R.feared(): more["real"] = R.fooled(o); loss = loss + a.critic * more["real"]
        R.learn(loss, pixel=pix, truth=sure, look=seen, **more)
        if R.judging(): R.judge(t, o.detach())
        over = R.report(lambda: grow_score(R.ema.eval(), R.look, val))


# ---------------------------------------------------------------- export

def newest(name, tag=""):
    f = HERE / f"{name}{'_' + tag if tag else ''}.pt"
    if not f.exists(): sys.exit(f"{f} is missing: train it first")
    s = torch.load(f, map_location="cpu", weights_only=True); net = {"erase": SmallEraser, "grow": Grower}[name](); net.load_state_dict(s["ema"]); return net.eval(), s["step"]


def export_all(a):
    from student_export import export
    to = Path(a.to); free = {"x": {2: "h", 3: "w"}, "y": {2: "H", 3: "W"}}
    for name in a.parts:
        net, step = newest(name, a.name); print(f"{name}: step {step}")
        if name == "erase": export(net, (torch.rand(1, 3, 256, 320),), to / "restore_erase.onnx", outputs=("y", "z"), free={**free, "z": {2: "H", 3: "W"}}, bits=a.bits)
        else:
            for times in (4, 2): export(Fixed(net, times), (torch.rand(1, 3, 128, 160),), to / f"restore_grow{times}.onnx", free=free, bits=a.bits)
    if a.install:
        from student_core import MODELS
        MODELS.mkdir(parents=True, exist_ok=True)
        for f in to.glob("restore_*.onnx"): shutil.copy2(f, MODELS / f.name); print(f"installed {MODELS / f.name}")


# ---------------------------------------------------------------- scores, the same tests as in docs/restore.md

WORDS = r"小红|红书|抖音|音号|AI|生成|bili|@|\d{6}|知乎|rednote"  # what a readable watermark contains


def damage_light(r, a, size):
    """The first of the three tests in docs/restore.md: the damage of the first version of restore_data.py."""
    w, h = size; W = a.shape[1]
    if r.random() < .5: a = cv2.GaussianBlur(a, (0, 0), r.uniform(.2, .55) * max(W / w, 1))
    if r.random() < .35: a = jpeg(r, u8(a), 45, 95)
    if r.random() < .3: k = r.uniform(.6, .95); a = cv2.resize(a, (max(int(w * k), 8), max(int(h * k), 8)), interpolation=r.choice(FILTERS))
    a = cv2.resize(a, (w, h), interpolation=r.choice(FILTERS)).astype(np.float32)
    if r.random() < .3: a = a + np.random.default_rng(r.getrandbits(32)).normal(0, r.uniform(.5, 7), a.shape[:2] + (r.choice([1, 3]),)).astype(np.float32)
    a = u8(a); k = r.random()
    if k < .16:
        im = Image.fromarray(a); im = im.convert("P", palette=Image.WEB, dither=Image.FLOYDSTEINBERG) if r.random() < .12 else im.quantize(r.choice([64, 128, 256, 256]), Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG if r.random() < .8 else Image.NONE)
        a = np.asarray(im.convert("RGB"))
        if r.random() < .6: a = jpeg(r, a, 60, 95)
    elif k < .94: a = jpeg(r, a, 28, 95)
    return a


def damage_again(r, a, size):
    """The third test: enlarged once before, so it has half the detail its size promises, and saved twice."""
    w, h = size; a = cv2.resize(a, (int(w * .5), int(h * .5)), interpolation=cv2.INTER_AREA); a = jpeg(r, u8(a), 75, 90); return jpeg(r, cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR), 75, 90)


def db(a, b): return float(-10 * np.log10(((a - b) ** 2).mean() + 1e-9))
def as_input(a): return torch.from_numpy(np.array(a, np.float32)).permute(2, 0, 1)[None].to(DEV)
def as_array(x): return x[0].permute(1, 2, 0).float().cpu().numpy()


class Rows:
    """The numbers of every picture, kept in score/PART_rows.jsonl, so that scoring can stop and go on. They belong to the three .onnx files they were made with."""

    def __init__(self, a):
        self.a, self.file, self.key = a, Path(a.folder) / f"{a.part}_rows.jsonl", hashlib.sha256(b"".join((Path(a.models) / f"restore_{n}.onnx").read_bytes() for n in ("erase", "grow4", "grow2"))).hexdigest()[:12]
        self.file.parent.mkdir(parents=True, exist_ok=True); self.old = {(m["key"], m["what"], m["n"]): m["row"] for m in map(json.loads, open(self.file))} if self.file.exists() else {}

    def __call__(self, what, n, make):
        k = self.key, what, n
        if k not in self.old:
            if late(self.a): pause(f"scoring {what}, picture {n}")
            self.old[k] = make()
            with open(self.file, "a") as f: f.write(json.dumps({"key": k[0], "what": what, "n": n, "row": self.old[k]}, ensure_ascii=False, default=float) + "\n")
        return self.old[k]


def score_erase(a, L, T, S):
    r = random.Random(11); rows = []; near = np.ones((3, 3)); both = lambda p, q: (p & q).sum() / max((p | q).sum(), 1)
    for n, f in enumerate(L["erase"][a.part][:a.most]):
        im = load(f); k = min(1, 900 / max(im.size)); im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
        if r.random() < .35: im = caption(r, im)
        c = np.asarray(im, np.float32); m, s = stamp(r, c)
        if (s > .05).sum() < 30: continue
        x = np.float32(jpeg(r, u8(m), 70, 95)) / 255  # the dice are thrown for every picture, also for those that are ready

        def one():
            y = c / 255; t = s > .05; far = cv2.dilate(np.uint8(t), np.ones((15, 15))) == 0; truth = cv2.dilate(np.uint8(s > .03), near) > 0
            ty, tp = T().r.erase(as_input(x)); ty, tp = as_array(ty), tp[0, 0].cpu().numpy() > .5; sy, sp = S.erase(x); sp = sp > .5
            return [float(v) for v in (db(x[t], y[t]), db(ty[t], y[t]), db(sy[t], y[t]), tp[far].mean() * 100, sp[far].mean() * 100, both(tp, truth), both(sp, truth), both(sp, tp))]
        rows.append(a.rows("drawn mark", n, one))
    q = np.array(rows); m = np.median(q, 0); a.out["drawn marks"] = dict(n=len(q), before=m[0], teacher=m[1], student=m[2], better_teacher=float((q[:, 1] > q[:, 0]).mean()), better_student=float((q[:, 2] > q[:, 0]).mean()), outside_teacher=q[:, 3].mean(), outside_student=q[:, 4].mean(), mask_teacher=q[:, 5].mean(), mask_student=q[:, 6].mean(), mask_agree=q[:, 7].mean())
    print(f"{len(q)} pictures with a drawn watermark, the marked part (median): before {m[0]:.1f} dB, teacher {m[1]:.1f}, student {m[2]:.1f}. Better in {(q[:, 1] > q[:, 0]).mean():.0%} / {(q[:, 2] > q[:, 0]).mean():.0%}. Replaced elsewhere {q[:, 3].mean():.3f}% / {q[:, 4].mean():.3f}%\n  overlap of the mask with the truth: teacher {q[:, 5].mean():.3f}, student {q[:, 6].mean():.3f}; student with teacher {q[:, 7].mean():.3f}", flush=True)
    rows = []
    for n, f in enumerate(L["erase"][a.part][:a.most]):
        def one(): x = np.asarray(load(f), np.float32) / 255; return [(T().r.erase(as_input(x))[1] > .5).float().mean().item() * 100, float((S.erase(x)[1] > .5).mean() * 100)]
        rows.append(a.rows("no mark", n, one))
    q = np.array(rows); a.out["unmarked"] = dict(n=len(q), touched_teacher=int((q[:, 0] > .05).sum()), touched_student=int((q[:, 1] > .05).sum()), worst_teacher=q[:, 0].max(), worst_student=q[:, 1].max(), mean_teacher=q[:, 0].mean(), mean_student=q[:, 1].mean())
    print(f"{len(q)} pictures without a watermark: more than 0.05% changed in {(q[:, 0] > .05).sum()} (teacher) / {(q[:, 1] > .05).sum()} (student), worst {q[:, 0].max():.1f}% / {q[:, 1].max():.1f}%, on average {q[:, 0].mean():.3f}% / {q[:, 1].mean():.3f}%", flush=True)
    if a.part == "test":
        import re
        from restore_text import read
        has = lambda v: any(re.search(WORDS, t[0], re.I) for t in read(np.asarray(v.resize((v.width * 2, v.height * 2), Image.BICUBIC) if max(v.size) < 700 else v))); rows = []; fs = L["real"][:a.most]
        for n, f in enumerate(fs):
            def one(): im = load(f); x = np.asarray(im, np.float32) / 255; return [has(im), has(picture(T().r.erase(as_input(x))[0][0])), has(Image.fromarray(u8(S.erase(x)[0] * 255)))]
            rows.append(a.rows("real mark", n, one))
        v = np.array(rows).sum(0); left = [Path(f).name for f, q in zip(fs, rows) if q[2]]
        a.out["real marks"] = dict(n=len(fs), before=int(v[0]), teacher=int(v[1]), student=int(v[2]), left=left); print(f"{len(fs)} pictures with a real watermark, readable in {v[0]} before, {v[1]} after the teacher, {v[2]} after the student {left}", flush=True)


class Alike:
    """How much DINOv2 finds the content of two pictures alike, part by part (1 is the same)."""

    def __init__(self):
        from transformers import AutoModel
        self.net = AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).to(DEV).eval(); self.mean, self.std = (torch.tensor(v, device=DEV)[None, :, None, None] for v in ([.485, .456, .406], [.229, .224, .225]))

    @torch.no_grad()
    def see(self, x): return F.normalize(self.net((F.interpolate(x, (518, 518), mode="bicubic", antialias=True).clamp(0, 1) - self.mean) / self.std).last_hidden_state[:, 1:], dim=-1)


def score_enlarge(a, L, T, S):
    """Sharp pictures made four times smaller and damaged, enlarged again and compared with the original."""
    to = Path(a.folder) / a.part; to.mkdir(parents=True, exist_ok=True); tools = {}

    def ready():
        """The networks that measure, and the plain Real-ESRGAN. Loaded when the first picture needs them."""
        if not tools:
            tools.update(alike=Alike(), look=Look(str(ROOT / "yolo11m.pt")).to(DEV), stock=None)
            if (HERE / "realesrgan.pt").exists(): u = Upscaler().to(DEV).eval(); w = torch.load(HERE / "realesrgan.pt", map_location=DEV, weights_only=True); u.load_state_dict(w.get("params_ema", w)); tools["stock"] = u
        return tools["alike"], tools["look"], tools["stock"]
    for title, spoil in (("shrunk and saved", damage_light), ("the same, stronger", damage), ("enlarged and saved twice before", damage_again)):
        r = random.Random(3); rows = {}
        for i, f in enumerate(L["sharp"][a.part][:a.most]):
            im = load(f); k = min(1, 960 / max(im.size)); w, h = (int(v * k) // 4 * 4 for v in im.size); im = im.resize((w, h), Image.LANCZOS); low = np.float32(spoil(r, np.asarray(im, np.float32), (w // 4, h // 4))) / 255

            @torch.no_grad()
            def one():
                alike, look, stock = ready(); t = T(); x, true = as_input(low), as_input(np.asarray(im, np.float32) / 255); saw = alike.see(true); o = {"plain enlarging": t.resize(x, h, w)}
                if stock: mine, t.r.upscaler = t.r.upscaler, stock; o["Real-ESRGAN"] = t.r.enlarge(x); t.r.upscaler = mine
                o["restore.pt"], o["student"] = t.r.enlarge(x), as_input(S.grow(low, h, w)); full = to / f"{title.replace(' ', '_').replace(',', '')}_{i:03d}.png"
                if i < a.detail:  # the whole teacher is very slow, so its pictures are kept
                    if not full.exists(): Image.fromarray(u8(as_array(t(x, 4, clean=False)) * 255)).save(full)
                    o["with detail.pt"] = as_input(np.float32(Image.open(full)) / 255)
                goal = o.get("with detail.pt"); return {n: [psnr(y, true), look(y, true).item(), (alike.see(y) * saw).sum(-1).mean().item(), *([psnr(y, goal), look(y, goal).item()] if goal is not None else [])] for n, y in o.items()}
            for n, v in a.rows(title, i, one).items(): rows.setdefault(n, []).append(v)
        some = {n: [q for q in v if len(q) > 3] for n, v in rows.items()}
        for name, part, n in ((title, {n: v for n, v in rows.items() if n != "with detail.pt"}, 3), (f"{title}, the first {len(some['student'])}", some, 5)):
            if not part["student"]: continue
            print(f"{name} ({len(part['student'])} pictures)", flush=True); a.out[name] = {}
            for who, v in part.items(): v = [float(q) for q in np.mean([q[:n] for q in v], 0)]; a.out[name][who] = dict(zip(("dB", "look", "alike", "to_teacher", "look_to_teacher"), v)); print(f"  {who:16s} {v[0]:.2f} dB, Look distance {v[1]:.4f}, DINOv2 {v[2]:.4f}" + (f" | to the whole teacher {v[3]:.2f} dB, Look distance {v[4]:.4f}" if n > 3 and who != "with detail.pt" else ""), flush=True)


def windows(im, size):
    """Where the eyes and the hands are: the greenest place in the upper half of the 奶蛙, and the busiest one in its lower half."""
    from gallery_check import Checker
    if not hasattr(windows, "model"): windows.model = Checker().model
    b = windows.model.predict(im, conf=.1, verbose=False)[0].boxes.xyxy.cpu().numpy(); W, H = im.size; x0, y0, x1, y1 = b[((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax()] if len(b) else (0, 0, W, H); a = np.asarray(im, np.float32) / 255; k = min(size, W, H)
    green = np.clip(a[..., 1] - np.maximum(a[..., 0], a[..., 2]), 0, 1); busy = np.abs(cv2.Laplacian(cv2.GaussianBlur(a.mean(2), (0, 0), 2), cv2.CV_32F))

    def best(v, top, low):
        s = cv2.boxFilter(v, -1, (k, k), normalize=True, borderType=cv2.BORDER_CONSTANT); part = np.full_like(s, -1); i0, i1, j0, j1 = (int(q) for q in (y0 + top * (y1 - y0), y0 + low * (y1 - y0), x0 + .15 * (x1 - x0), x1 - .15 * (x1 - x0))); part[i0:i1 + 1, j0:j1 + 1] = s[i0:i1 + 1, j0:j1 + 1]
        i, j = np.unravel_index(part.argmax(), part.shape); return int(min(max(j - k // 2, 0), W - k)), int(min(max(i - k // 2, 0), H - k))
    return best(green if green.max() > .15 else busy, .1, .55), best(busy, .55, .9), k


def sheet(a, L, T, S):
    """Small pictures as people have them, restored to 2048 pixels: input, teacher, student. Full-size parts with the eyes and the hands, and the whole pictures."""
    from PIL import ImageDraw, ImageFont
    from restore_data import FACES
    to = Path(a.folder) / a.part / "sheet"; to.mkdir(parents=True, exist_ok=True); sharp = set(L["sharp"][a.part]); r = random.Random(4); small = [f for f in L["erase"][a.part] if f not in sharp and 150 <= max(Image.open(f).size) <= 700]; r.shuffle(small)
    fs = ([L["real"][-1]] if a.part == "test" and L["real"] else []) + small[:min(a.sheet, a.most)]; P = 460; rows, wholes, spent = [], [], []; font = ImageFont.truetype(FACES[0][0], 22, index=FACES[0][1]) if FACES else None
    for f in fs:
        out = {}
        for who, run in (("teacher", lambda f: T().r(f)), ("student", S)):
            p = to / f"{Path(f).stem}_{who}{'_' + a.rows.key if who == 'student' else ''}.png"
            if not p.exists():
                if late(a): pause(f"the sheet, {Path(f).name}")
                if who == "teacher": T()
                t = time.time(); run(f).convert("RGB").save(p); spent.append((who, time.time() - t))
            out[who] = Image.open(p).convert("RGB")
        w, h = out["teacher"].size; im = load(f); shown = [im.resize((w, h), Image.BICUBIC), out["teacher"], out["student"].resize((w, h), Image.BICUBIC)]; eyes, hands, k = windows(out["teacher"], P); row = Image.new("RGB", (6 * P + 25, P + 28), "white"); d = ImageDraw.Draw(row)
        for i, (x, y) in enumerate((eyes, hands)):
            for j, v in enumerate(shown): row.paste(v.crop((x, y, x + k, y + k)), ((3 * i + j) * (P + 5), 28)); d.text(((3 * i + j) * (P + 5) + 4, 1), f"{('input', 'teacher', 'student')[j]}, {('eyes', 'hands')[i]}" + (f"  {Path(f).name} {im.width} x {im.height}" if i + j == 0 else ""), fill="black", font=font)
        rows.append(row); whole = Image.new("RGB", (3 * 700, 700), "white"); [whole.paste(v.resize((round(w * 690 / max(w, h)), round(h * 690 / max(w, h))), Image.LANCZOS), (j * 700, 5)) for j, v in enumerate(shown)]; wholes.append(whole); print(f"  {Path(f).name}: {im.width} x {im.height} -> {w} x {h}", flush=True)
    for name, v in (("parts", rows), ("whole", wholes)):
        for n in range(0, len(v), 4): q = v[n:n + 4]; s = Image.new("RGB", (q[0].width, sum(i.height for i in q)), "white"); [s.paste(i, (0, j * i.height)) for j, i in enumerate(q)]; f = Path(a.folder) / f"{a.part}_{name}_{n // 4 + 1}.jpg"; s.save(f, quality=93); print(f"  saved {f}")
    if spent: a.out["seconds here"] = {w: float(np.mean([t for v, t in spent if v == w])) for w in {v for v, _ in spent}}; print("  seconds per picture on this computer (teacher: GPU, student: processor): " + ", ".join(f"{k} {v:.1f}" for k, v in a.out["seconds here"].items()))


def score(a):
    from student_restore import Restore
    folder = Path(a.models); S = Restore(*(str(folder / f"restore_{n}.onnx") for n in ("erase", "grow4", "grow2")), library=None); L = lists(); a.rows, a.out, T = Rows(a), {}, functools.lru_cache(None)(lambda: Teacher(detail=a.parts != ["erase"])); file = Path(a.folder) / f"{a.part}.json"
    for name, f in (("erase", score_erase), ("enlarge", score_enlarge), ("sheet", sheet)):
        if name in a.parts: f(a, L, T, S); old = json.load(open(file)) if file.exists() else {}; json.dump({**old, **a.out}, open(file, "w"), indent=1, default=float)


@torch.no_grad()
def peek(a):
    """erase: input, teacher, student, mask of the student. grow: input, teacher, student."""
    net, step = newest(a.what, a.name); net = net.to(DEV); rows = []
    if a.what == "erase":
        teacher = Eraser().to(DEV).eval(); teacher.load_state_dict({k: v.float() for k, v in torch.load(ROOT / "model/restore.pt", map_location="cpu", weights_only=True)["erase"].items()}); x, _, _ = fixed(erase_item, 24, lists()["erase"]["val"], None)
        for v in x: v = v[None].to(DEV); o = [paste(v, y.float(), F.max_pool2d((z > 0).float(), 3, 1, 1)) for y, z in (teacher(v), net(v))]; rows.append(torch.cat([v, *o, (net(v)[1] > 0).float().expand_as(v)], 3))
        columns = 3
    else:
        for v in zip(*held(a.lessons, 8)): x4, x2, top, _, _, at = real_size([t[None] for t in v]); o = grown(net, x4, x2, at); plain = lambda t: F.interpolate(t, (256, 256), mode="bicubic"); i, j = at[0].tolist(); again = o[:, 0, :, i:i + 128, j:j + 128]; rows += [torch.cat([plain(q), top[:, n], o[:, n]], 3) for n, q in enumerate((x4[:, 0], x4[:, 1], again, x2))]
        columns = 4
    rows += [torch.ones_like(rows[0])] * (-len(rows) % columns); f = HERE / f"peek_{a.what}.png"; picture(torch.cat([torch.cat([F.pad(q, (0, 8, 0, 4), value=1) for q in rows[i:i + columns]], 3) for i in range(0, len(rows), columns)], 2)[0]).save(f); print(f"step {step}: {f}")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); do = a.add_subparsers(dest="do", required=True)
    p = do.add_parser("prepare"); p.add_argument("--more", help="lists.json with 'test' and 'real', from the session that made the teacher"); p.add_argument("--stock", help="RealESRGAN_x4plus.pth, for the comparison")
    p = do.add_parser("lessons"); p.add_argument("--minutes", type=float, help="stop after so many minutes and go on next time"); p.add_argument("--total", type=float, default=110, help="minutes of the teacher's work in all"); p.add_argument("--val", type=int, default=24); p.add_argument("--least", type=int, default=250, help="at least so many lessons, whatever the time"); p.add_argument("--most", type=int, default=1200); p.add_argument("--lessons", default=str(LESSONS))
    for name, steps, hours, batch, every in (("erase", 20000, 1.6, 12, 500), ("grow", 14000, 2.2, 4, 500)):
        p = do.add_parser(name); p.add_argument("--steps", type=int, default=steps, help="at most so many steps"); p.add_argument("--hours", type=float, default=hours, help="and at most so many hours in all pieces together; 0: no limit"); p.add_argument("--batch", type=int, default=batch); p.add_argument("--every", type=int, default=every, help="steps between two scores"); p.add_argument("--lr", type=float)
        p.add_argument("--late", type=float, default=.6, help="when the critic starts, as part of the whole training"); p.add_argument("--minutes", type=float, help="stop after so many minutes and go on next time"); p.add_argument("--resume", action="store_true", help="not needed: it always goes on where it stopped"); p.add_argument("--over", action="store_true", help="forget what is there and start again"); p.add_argument("--name", default="", help="another name for the file, for trials"); p.add_argument("--workers", type=int, default=4); p.add_argument("--val-items", type=int, default=96 if name == "erase" else 24)
        if name == "erase": p.add_argument("--second", help="erase.pt of the first training: learn on from it, with more of what went wrong. Give it another --name"); p.add_argument("--side", type=int, default=320, help="size of the parts, for --second"); p.add_argument("--dots", action="store_true", help="with --second: more GIF pictures with a pattern of dots"); p.add_argument("--truth", type=float, default=.5, help="how much the true answer counts, next to the teacher's")
        if name == "grow": p.add_argument("--lessons", default=str(LESSONS)); p.add_argument("--true", type=float, default=.3); p.add_argument("--look", type=float, default=.1); p.add_argument("--critic", type=float, default=.01); p.add_argument("--second", help="grow.pt of the first training: learn on from it, half with the stored lessons and half with fresh ones. Give it another --name, and --late 2 for a training without critic"); p.add_argument("--fresh", type=float, default=.5, help="with --second: the share of fresh parts"); p.add_argument("--letters", type=float, default=.4, help="with --second: how many of the fresh parts get letters"); p.add_argument("--edge", type=float, default=.3, help="with --second: how much outlines count"); p.add_argument("--hue", type=float, default=3., help="with --second: how much the colours of small areas count")
    p = do.add_parser("export"); p.add_argument("--to", default=str(HERE / "onnx")); p.add_argument("--install", action="store_true"); p.add_argument("--bits", type=int, default=8); p.add_argument("--name", default=""); p.add_argument("--parts", nargs="+", default=["erase", "grow"])
    p = do.add_parser("score"); p.add_argument("part", choices=["val", "test"]); p.add_argument("--minutes", type=float, help="stop after so many minutes and go on next time"); p.add_argument("--models", default=str(HERE / "onnx")); p.add_argument("--parts", nargs="+", default=["erase", "enlarge", "sheet"]); p.add_argument("--most", type=int, default=9999, help="only the first pictures of each test, to try it out"); p.add_argument("--detail", type=int, default=10, help="pictures of each of the three enlarging tests that the whole teacher, with its slow detail step, restores too"); p.add_argument("--sheet", type=int, default=11, help="pictures on the sheet"); p.add_argument("--folder", default=str(HERE / "score"), help="where the numbers and pictures go. A copy of score/val in it saves the slow work of the whole teacher")
    p = do.add_parser("peek"); p.add_argument("what", choices=["erase", "grow"]); p.add_argument("--name", default=""); p.add_argument("--lessons", default=str(LESSONS))
    a = a.parse_args(); {"score": score, "peek": peek, "prepare": prepare, "lessons": lessons, "erase": train_erase, "grow": train_grow, "export": export_all}[a.do](a)
