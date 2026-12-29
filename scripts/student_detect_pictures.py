"""Makes more training pictures for the light detector (train_student_detect.py), of the kinds it gets wrong: bad quality, bad light, screenshots, crops, collages, and above all 奶龙 in them.

usage: student_detect_pictures.py copies                                             first of all: which training pictures show the same as a val or test picture? They are left out (near_copies.json; processor only, about 6 minutes)
       student_detect_pictures.py make [--count 12000] [--seed 28] [--minutes N]      goes on where it stopped; exit code 75 = more to do
       student_detect_pictures.py check                                              does every picture, and everything in the lists of `weigh`, come from training pictures only? how many of each kind?
       student_detect_pictures.py sheet OUT.jpg [--look STYLE] [--what naiwa|dragon|other] [--names FILE.txt] [--seed 0]     some of them with their boxes, for the eye
Everything is made from pictures whose split in dataset_v15 is train, whose whole group is train, and which are not on the list of `copies`. Written to runs/student/detect/pictures.
45 of 100 show 奶蛙, 30 show 奶龙 and no 奶蛙, 25 animals and other things. All three go through the same styles, so a style says nothing about the answer.
A photo of a screen (stripes, glare) and round stickers are left out on purpose: gallery_set.py keeps them for the exam, for the teacher too.
"""
import argparse, json, math, random, sys, time
from collections import Counter, defaultdict
from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from cutouts import cutout, head_on_canvas, head_warp, visible_box, warp_full

ROOT = Path(__file__).resolve().parent.parent; DATA = ROOT / "dataset_v15"; OUT = ROOT / "runs" / "student" / "detect" / "pictures"; DRAGONS = ROOT / "dataset_cutouts" / "train" / "nailong"
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
WORDS = "哈哈哈哈 笑死 今天也要加油 在吗在吗 收到收到 好的 不想起床 救救我 可爱捏 晚安啦 吃饭了没 真的吗 我不懂 打工人 这是啥 周五快乐 别催了 摸鱼中 早上好 你说得对 谢谢老板 开会中 我先睡了 OK LOL".split()
COPIES = OUT.parent / "near_copies.json"
MORE = 75
at = {}      # what every worker needs, filled by wake()


def left_out():
    """Training pictures that show the same as a val or test picture (the same drawing, or another moment of the same animation), although dataset_v15 has them in different groups."""
    if not COPIES.exists(): sys.exit(f"{COPIES} is missing: start `student_detect_pictures.py copies` first")
    return set(json.load(open(COPIES)))


def sources():
    """The training pictures by what they show. A picture counts only if no other one of its group is in val or test, and nothing nearly the same."""
    meta = json.load(open(DATA / "meta.json")); held = {m["group"] for m in meta.values() if m["split"] != "train"}; no = left_out(); out = defaultdict(list)
    for n, m in sorted(meta.items()):
        if m["split"] == "train" and m["group"] not in held and n not in no and m["kind"] != "synth": out["naiwa" if m["kind"].startswith("naiwa") else "dragon" if m["kind"] == "nailong" else "animal" if "animal" in m or m["src"] == "aag" else "other"].append(n)
    return out


def load(name, side=900):
    """A training picture, and the boxes of its 奶蛙 in pixels."""
    im = cv2.imread(str(DATA / "images" / "train" / name)); s = side / max(im.shape[:2])
    if s < 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]; rows = [list(map(float, r.split()))[1:] for r in (DATA / "labels" / "train" / name).with_suffix(".txt").read_text().splitlines()]
    return im, np.array([[(x - a / 2) * w, (y - b / 2) * h, (x + a / 2) * w, (y + b / 2) * h] for x, y, a, b in rows]).reshape(-1, 4)


def figure(name, kind):
    """The figure cut out of a picture: (picture, mask), or None if the background is not plain."""
    if kind == "dragon": d = np.load(DRAGONS / (Path(name).stem + ".npz")); return d["img"], d["mask"]
    im, b = load(name, 600); return cutout(im, b[0] if kind == "naiwa" else None) if kind != "naiwa" or len(b) == 1 else None


def survey(seed):
    """What there is to take from: pictures, which of them can be cut out, and backgrounds."""
    cv2.setNumThreads(1); p = sources(); ok = set(p["dragon"]); cuts = dict(naiwa=[n for n in p["naiwa"] if figure(n, "naiwa")], dragon=[f.stem + ".jpg" for f in sorted(DRAGONS.glob("*.npz")) if f.stem + ".jpg" in ok], animal=[n for n in p["animal"] + p["other"] if figure(n, "animal")]); no = set(cuts["animal"])
    scenes = [n for n in p["animal"] + p["other"] if n not in no and min(Image.open(DATA / "images" / "train" / n).size) >= 200]; print("to take from:", {k: len(v) for k, v in p.items()}, "cut out:", {k: len(v) for k, v in cuts.items()}, "backgrounds:", len(scenes), flush=True)
    return dict(p=p, seed=seed, order={k: random.Random(f"{seed}{k}").sample(v, len(v)) for k, v in p.items()}, cuts=cuts, scenes=scenes)


def wake(found): cv2.setNumThreads(1); at.update(found)


# ---------------------------------------------------------------- styles. Each takes rng, picture, boxes, list of the used sources and gives picture and boxes

def text(im, s, xy, size, fill, box=None):
    p = Image.fromarray(im); d = ImageDraw.Draw(p); f = ImageFont.truetype(FONT, int(size))
    if box: d.rounded_rectangle([xy[0] - size * .5, xy[1] - size * .4, xy[0] + f.getlength(s) + size * .5, xy[1] + size * 1.4], size * .4, fill=box)
    d.text(xy, s, font=f, fill=fill, stroke_width=0 if box else max(1, int(size / 12)), stroke_fill=(0, 0, 0) if sum(fill) > 380 else (255, 255, 255)); return np.array(p)


def paste(c, im, b, x, y, w, h):
    c[y:y + h, x:x + w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA); return b * np.tile([w / im.shape[1], h / im.shape[0]], 2) + [x, y, x, y]


def scene(rng, W, H, used):
    n = rng.choice(at["scenes"]); used.append(n); im, _ = load(n); h, w = im.shape[:2]; s = max(W / w, H / h) * rng.uniform(1, 1.3); im = cv2.resize(im, (max(W, round(w * s)), max(H, round(h * s)))); x, y = rng.randint(0, im.shape[1] - W), rng.randint(0, im.shape[0] - H); return im[y:y + H, x:x + W].copy()


def plain(rng, im, b, used): return im, b


def crop(rng, im, b, used):
    """The head and little else, or a piece of the picture."""
    h, w = im.shape[:2]
    if len(b): t = b[rng.randrange(len(b)) if rng.random() < .3 else np.argmax((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]))]
    else: t = [w * rng.uniform(0, .25), h * rng.uniform(0, .15), w * rng.uniform(.75, 1), h * rng.uniform(.8, 1)]      # where 奶龙 or an animal usually stands
    bw, bh = t[2] - t[0], t[3] - t[1]; cw, ch = bw * rng.uniform(.75, 1.15), bh * rng.uniform(.5, .85); x, y = t[0] + rng.uniform(min(0, bw - cw), max(0, bw - cw)), t[1] + rng.uniform(-.1, .05) * bh
    x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(w, int(x + cw)), min(h, int(y + ch))
    return (im[y0:y1, x0:x1].copy(), b - [x0, y0, x0, y0]) if min(x1 - x0, y1 - y0) >= 40 else (im, b)


def phone(rng, im, b, used):
    """A screenshot of a chat, an album or a post."""
    W = rng.choice([640, 720]); H = int(W * rng.uniform(1.6, 2.2)); dark = rng.random() < .4; bg, fg = ((24, 24, 26), (225, 225, 225)) if dark else ((rng.randint(232, 255),) * 3, (35, 35, 35)); c = np.full((H, W, 3), bg, np.uint8)
    c = text(c, f"{rng.randint(0, 23):02}:{rng.randint(0, 59):02}", (30, 14), 24, fg, bg); c = text(c, rng.choice(["图片", "群聊(56)", "相亲相爱一家人", "帖子详情", "收藏", "最近项目"]), (W * rng.uniform(.3, .42), 62), 30, fg, bg)
    s = min(rng.uniform(.45, 1) * W / im.shape[1], .6 * H / im.shape[0]); w, h = max(8, int(im.shape[1] * s)), max(8, int(im.shape[0] * s)); x = max(0, min(rng.choice([90, W - w - 90, (W - w) // 2, 0]), W - w)); y = rng.randint(120, max(121, H - h - 180))
    for yy in range(y + h + 40, H - 150, 90):
        if rng.random() < .6: c = text(c, rng.choice(WORDS), (rng.choice([100, W // 2]), yy), 28, (20, 20, 20), rng.choice([(255, 255, 255), (150, 236, 105), (200, 220, 255)]))
    b = paste(c, im, b, x, y, w, h); cv2.rectangle(c, (0, H - 90), (W, H), tuple(int(v * .92) for v in bg), -1)
    for k in range(4): cv2.circle(c, (W * (2 * k + 1) // 8, H - 45), 16, (140, 140, 140), 3, cv2.LINE_AA)
    if rng.random() < .4: k = int(rng.uniform(0, .5) * y); c = c[k:H - rng.randint(0, 60)].copy(); b = b - [0, k, 0, k]        # cut by hand
    return c, b


def collage(rng, im, b, used):
    n, m = rng.choice([(2, 2), (3, 2), (2, 3), (3, 3), (2, 1), (1, 2), (3, 1), (4, 3)]); z = min(320, 960 // max(n, m)); gap = rng.choice([0, 4, 10]); c = np.full((m * z, n * z, 3), rng.choice([0, 255, 200]), np.uint8); keep = []; spot = rng.randrange(n * m)
    for k in range(n * m):
        if k == spot: i, q = im, b
        else: name = rng.choice(at["p"][rng.choices(["dragon", "animal", "other"], [4, 3, 3])[0]]); used.append(name); i, q = load(name, 400)
        if rng.random() < .4: a, e = i.shape[:2]; s = min(a, e); o = (a - s) // 2, (e - s) // 2; i, q = i[o[0]:o[0] + s, o[1]:o[1] + s], q - [o[1], o[0], o[1], o[0]]     # cut to a square, as albums do
        s = (z - gap) / max(i.shape[:2]); w, h = max(1, int(i.shape[1] * s)), max(1, int(i.shape[0] * s)); x, y = k % n * z + (z - w) // 2, k // n * z + (z - h) // 2; q = paste(c, i, q, x, y, w, h); keep.append(inside(q, (x, y, x + w, y + h)))
    return c, np.concatenate(keep)


def small(rng, im, b, used):
    """A small picture somewhere in a large one."""
    W, H = rng.choice([(960, 640), (900, 900), (640, 900)]); c = scene(rng, W, H, used); k = rng.uniform(.2, .45) * min(W, H) / max(im.shape[:2]); w, h = max(8, int(im.shape[1] * k)), max(8, int(im.shape[0] * k)); return c, paste(c, im, b, rng.randint(0, W - w), rng.randint(0, H - h), w, h)


def poster(rng, im, b, used):
    """A meme with bands for the words, or a video with black bars, subtitles and a play button."""
    h, w = im.shape[:2]; film = rng.random() < .5; up, down = (int(h * rng.uniform(.06, .25)) for _ in range(2)); up *= rng.random() < .7; c = cv2.copyMakeBorder(im, up, down, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0) if film else (255, 255, 255)); z = max(12, min(w * .09, down * .6)); ink = (255, 255, 255) if film else (0, 0, 0)
    c = text(c, rng.choice(WORDS), (w * rng.uniform(.05, .4), up + h + (down - z) * .4 - (z * 1.6 if film and rng.random() < .5 else 0)), z, ink)
    if up > 20 and rng.random() < .7: c = text(c, rng.choice(WORDS), (w * rng.uniform(.05, .4), (up - min(z, up * .6)) * .4), min(z, up * .6), ink)
    if film and rng.random() < .4: r = max(8, min(w, h) // 12); q = (w // 2, up + h // 2); cv2.circle(c, q, r, (255, 255, 255), max(2, r // 8), cv2.LINE_AA); cv2.fillPoly(c, [np.array([[q[0] - r // 3, q[1] - r // 2], [q[0] - r // 3, q[1] + r // 2], [q[0] + r // 2, q[1]]])], (255, 255, 255), cv2.LINE_AA)
    return c, b + [0, up, 0, up]


def tilt(rng, im, b, used):
    """A photo of a printed picture that lies on something, with a shadow over it."""
    h, w = im.shape[:2]; p = int(max(h, w) * rng.uniform(.05, .2)); W, H = w + 2 * p, h + 2 * p; j = lambda: rng.uniform(-.5, 1) * p * .8; q = np.float32([[p + j(), p + j()], [p + w - j(), p + j()], [p + w - j(), p + h - j()], [p + j(), p + h - j()]]); M = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), q)
    under = scene(rng, W, H, used) if rng.random() < .5 else np.full((H, W, 3), [rng.randint(60, 230) for _ in range(3)], np.uint8); m = cv2.warpPerspective(np.full((h, w), 255, np.uint8), M, (W, H))[..., None] / 255.; c = under * (1 - m) + cv2.warpPerspective(im, M, (W, H)) * m
    y, x = np.mgrid[:H, :W]; a = rng.uniform(0, 6.3); c = c * (1 - rng.uniform(.1, .6) / (1 + np.exp(-((x / W - .5) * math.cos(a) + (y / H - .5) * math.sin(a)) * rng.uniform(4, 25))))[..., None]
    if len(b): b = np.array([(lambda t: [*t.min(0), *t.max(0)])(cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), M)[0]) for x0, y0, x1, y1 in b])
    return cv2.GaussianBlur(c.clip(0, 255).astype(np.uint8), (0, 0), rng.uniform(.3, 1.4)), b


def board(rng, im, b, used):
    """奶蛙, 奶龙 and animals cut out and put next to each other. With no 奶蛙 in `im` there is none here either."""
    W, H = rng.choice([(640, 640), (800, 600), (600, 800)]); del used[:]; N = min(W, H); c = scene(rng, W, H, used) if rng.random() < .8 else np.full((H, W, 3), [rng.randint(90, 255) for _ in range(3)], np.uint8); a = [rng.choices(["dragon", "animal"], [3, 1])[0] for _ in range(rng.choice([1, 1, 2, 3]))]
    if len(b): a = a[:rng.choice([0, 1, 1, 2])] + ["naiwa"] * rng.choice([1, 1, 1, 2, 3])
    elif "dragon" not in a: a[0] = "dragon"
    rng.shuffle(a); size = N * rng.choice([.9, .7, .5, .35, .18]) / max(1, len(a)) ** .5; turn = rng.random() < .25; owner = np.zeros((H, W), int); full = {}; n = rng.choice(at["cuts"]["naiwa"]); tone = figure(n, "naiwa")
    for j, k in enumerate(a, 1):
        n = rng.choice(at["cuts"][k]); f = figure(n, k); used.append(n)
        if k != "naiwa" and rng.random() < .3: x, y = (cv2.cvtColor(i[0], cv2.COLOR_BGR2LAB).astype(float) for i in (f, tone)); x += y[tone[1] > 0].mean(0) - x[f[1] > 0].mean(0); f = cv2.cvtColor(x.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR), f[1]        # in the colour of a 奶蛙
        w = warp_full(f, size * rng.uniform(.8, 1.2), rng, rng.uniform(-180, 180) if turn else rng.uniform(-12, 12)); i, m = w[:2]; x, y = int(W * (j - .5) / len(a) + rng.uniform(-.08, .08) * W - m.shape[1] / 2), int(H * rng.uniform(.38, .62) - m.shape[0] / 2)
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + m.shape[1], W), min(y + m.shape[0], H)
        if min(x1 - x0, y1 - y0) < 16: continue
        i, mm = i[y0 - y:y1 - y, x0 - x:x1 - x], m[y0 - y:y1 - y, x0 - x:x1 - x]; al = (cv2.GaussianBlur(mm, (3, 3), 0) / 255.)[..., None]; c[y0:y1, x0:x1] = c[y0:y1, x0:x1] * (1 - al) + i * al; owner[y0:y1, x0:x1][mm > 127] = j; full[j] = k, (m > 127).sum(), head_on_canvas(head_warp(f, Path(n).stem, w), (H, W), x, y)
    out = [visible_box(owner, j, area, head) for j, (k, area, head) in full.items() if k == "naiwa"]; return c, np.array([q for q in out if q is not None], float).reshape(-1, 4)


def worn(rng, im, b, used):
    """Sent on too often: small, compressed, few colours."""
    h, w = im.shape[:2]; s = min(1, rng.uniform(90, 260) / max(h, w)); t = cv2.resize(im, (max(8, int(w * s)), max(8, int(h * s))), interpolation=rng.choice([cv2.INTER_AREA, cv2.INTER_NEAREST, cv2.INTER_LINEAR]))
    if rng.random() < .15: k = rng.choice([32, 48, 64]); t = (t.astype(int) // k * k + k // 2).clip(0, 255).astype(np.uint8)
    for _ in range(rng.randint(1, 3)): t = cv2.imdecode(cv2.imencode(".jpg", t, [1, rng.randint(10, 45)])[1], 1)
    return cv2.resize(t, (w, h), interpolation=rng.choice([cv2.INTER_NEAREST, cv2.INTER_LINEAR, cv2.INTER_CUBIC])), b


def light(rng, im, b, used):
    f = im.astype(np.float32); k = rng.choice(["dark", "bright", "grey", "cast", "flat", "side"]); noise = lambda s: np.random.default_rng(rng.randint(0, 9 ** 9)).normal(0, s, f.shape)
    if k == "dark": f = f * rng.uniform(.15, .5) + noise(rng.uniform(2, 11))
    elif k == "bright": f = 255 - (255 - f) * rng.uniform(.2, .6)
    elif k == "grey": f = np.repeat(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[..., None], 3, 2) * rng.uniform(.6, 1.15)
    elif k == "cast": f = f * [rng.uniform(.35, 1.25) for _ in range(3)]
    elif k == "flat": f = (f - 128) * rng.uniform(.25, .6) + rng.uniform(80, 170)
    else: f = f * np.linspace(rng.uniform(.15, .5), rng.uniform(.9, 1.4), im.shape[1])[None, ::rng.choice([1, -1]), None] + noise(4)
    if rng.random() < .3: f = cv2.GaussianBlur(f, (0, 0), rng.uniform(.8, 3))
    return f.clip(0, 255).astype(np.uint8), b


def words(rng, im, b, used):
    h, w = im.shape[:2]
    for _ in range(rng.randint(1, 3)): z = max(12, w * rng.uniform(.06, .15)); im = text(im, rng.choice(WORDS), (rng.uniform(0, w * .5), rng.uniform(0, max(1, h - z * 1.5))), z, rng.choice([(255, 255, 255), (0, 0, 0), (60, 60, 240), (0, 230, 255), (240, 120, 40)]))
    return im, b


def bars(rng, im, b, used):
    """Something lies over a part of the figure: strips or a blurred patch."""
    im = im.copy(); h, w = im.shape[:2]; t = b[rng.randrange(len(b))] if len(b) else [w * .2, h * .15, w * .8, h * .9]; bw, bh = t[2] - t[0], t[3] - t[1]
    for _ in range(rng.randint(1, 3)):
        a, e = bw * rng.uniform(.15, .5), bh * rng.uniform(.08, .2); x, y = rng.uniform(t[0], t[2] - a), rng.uniform(t[1] + .1 * bh, t[3] - e); x0, y0, x1, y1 = (int(max(0, v)) for v in (x, y, x + a, y + e))
        if x1 - x0 < 3 or y1 - y0 < 3 or not im[y0:y1, x0:x1].size: continue
        im[y0:y1, x0:x1] = cv2.blur(im[y0:y1, x0:x1], (31, 31)) if rng.random() < .35 else [rng.randint(0, 255) for _ in range(3)]
    return im, b


LAYOUT = dict(plain=(plain, 16), crop=(crop, 14), phone=(phone, 11), collage=(collage, 11), small=(small, 9), poster=(poster, 9), tilt=(tilt, 8), board=(board, 22)); SURFACE = dict(plain=(plain, 26), worn=(worn, 28), light=(light, 22), words=(words, 13), bars=(bars, 11))


def inside(b, r, least=.3):
    """What is left of the boxes inside of r. A 奶蛙 of which less than 30% is left does not count."""
    if not len(b): return b
    c = np.concatenate([np.maximum(b[:, :2], r[:2]), np.minimum(b[:, 2:], r[2:])], 1); s = (c[:, 2:] - c[:, :2]).clip(0); return c[(s.prod(1) / np.maximum((b[:, 2:] - b[:, :2]).prod(1), 1) > least) & (s.min(1) > 4)]


def one(i):
    """Picture number i. Depends only on the seed and i. None = the 奶蛙 got lost, there is no such picture."""
    name = f"more{at['seed']}_{i:05d}.jpg"; f = OUT / "images" / "train" / name; rng = random.Random(f"{at['seed']}-{i}"); what = "naiwa" if i % 20 < 9 else "dragon" if i % 20 < 15 else "animal" if i % 20 < 18 else "other"; own = at["order"][what]; pick = lambda s: rng.choices(list(s), [v[1] for v in s.values()])[0]
    src = own[(i // 20 * 9 + i % 20) % len(own)] if what == "naiwa" else own[(i // 20 * 6 + i % 20 - 9) % len(own)] if what == "dragon" else rng.choice(own); used = [src]; im, b = load(src); looks = [pick(LAYOUT)]; im, b = LAYOUT[looks[0]][0](rng, im, b, used); im, b = np.ascontiguousarray(im), inside(b, (0, 0, im.shape[1], im.shape[0]))
    for _ in range(1 + (rng.random() < .2)):
        s = pick(SURFACE)
        if s != "plain" and s not in looks: looks.append(s); im, b = SURFACE[s][0](rng, im, b, used)
    if (what == "naiwa") != bool(len(b)): return None
    if looks[0] == "board" and what != "naiwa": what = "dragon"
    h, w = im.shape[:2]; (OUT / "labels" / "train" / name).with_suffix(".txt").write_text("".join(f"0 {(p + r) / 2 / w:.6f} {(q + s) / 2 / h:.6f} {(r - p) / w:.6f} {(s - q) / h:.6f}\n" for p, q, r, s in b)); cv2.imwrite(str(f), im, [1, rng.randint(55, 95)])
    return name, dict(what=what if what in ("naiwa", "dragon") else "other", look="+".join(looks), src=sorted(set(used)), split="train")


def make(a):
    for k in ("images", "labels"): (OUT / k / "train").mkdir(parents=True, exist_ok=True)
    book = OUT / "made.jsonl"; made = [json.loads(x) for x in book.read_text().splitlines()] if book.exists() else []; first = 1 + max((x["i"] for x in made if x["seed"] == a.seed), default=-1); t0 = time.time()      # the book is written in order
    if first < a.count:
        with get_context("spawn").Pool(a.workers, wake, (survey(a.seed),)) as pool, open(book, "a") as f:
            for i, r in zip(range(first, a.count), pool.imap(one, range(first, a.count), 8)):
                f.write(json.dumps(dict(seed=a.seed, i=i, name=r and r[0], **(r[1] if r else {})), ensure_ascii=False) + "\n")
                if (i + 1) % 500 == 0: f.flush(); print(f"{i + 1}/{a.count} pictures, {time.time() - t0:.0f} s", flush=True)
                if a.minutes and time.time() - t0 > 60 * a.minutes and i + 1 < a.count: f.flush(); print("time is over; the same command goes on"); pool.terminate(); sys.exit(MORE)
    check(a)


def book(): return {x["name"]: x for x in map(json.loads, (OUT / "made.jsonl").read_text().splitlines()) if x["name"]}


def clean(r, no): return no.isdisjoint(r["src"])


def check(a):
    """Stops with an error if a picture has a source outside of train, or if a list of `weigh` shows a picture that has to be left out."""
    meta = json.load(open(DATA / "meta.json")); held = {m["group"] for m in meta.values() if m["split"] != "train"}; every = book(); no = left_out(); rows = {k: r for k, r in every.items() if clean(r, no)}; n = Counter(); per = defaultdict(Counter)
    for name, r in rows.items():
        for s in r["src"]: assert meta[s]["split"] == "train" and meta[s]["group"] not in held and meta[s]["kind"] != "synth", (name, s)
        yes = bool((OUT / "labels" / "train" / name).with_suffix(".txt").read_text().strip()); assert yes == (r["what"] == "naiwa") and (OUT / "images" / "train" / name).exists(), name; n[r["what"]] += 1
        for k in r["look"].split("+"): per[k][r["what"]] += 1
    for f in sorted((OUT.parent / "lists").glob("*.json")) if a.do == "check" else []:
        shown = [Path(x) for x in json.load(open(f))]
        for x in shown: assert (x.name in rows if x.parents[2] == OUT else meta[x.name]["split"] == "train" and meta[x.name]["group"] not in held and x.name not in no), f"{f.name} shows {x.name}, which has to be left out: start `train_student_detect.py weigh {f.stem}` again"
        print(f"{f.name}: {len(shown)} pictures, all of them clean")
    print(f"{len(rows)} pictures, all from training pictures only: {dict(n)}; {len(every) - len(rows)} others are not used, because something in them is nearly the same as a val or test picture"); [print(f"  {k:<8}", dict(sorted(v.items()))) for k, v in sorted(per.items())]


def laid_over(a, b):
    """Finds the movement that lays picture a over picture b (also mirrored). How alike are they then (1 = the same), and how many corners fit? a, b: grey pictures with their corners."""
    best = 0., 0
    for (p, e, x), (q, g, y) in ((a[0], b[0]), (a[0], b[1])):
        if e is None or g is None or min(len(e), len(g)) < 8: continue
        m = [r for r, z in (z for z in cv2.BFMatcher().knnMatch(e, g, 2) if len(z) == 2) if r.distance < .8 * z.distance]
        if len(m) < 6: continue
        M, ok = cv2.estimateAffinePartial2D(p[[r.queryIdx for r in m]], q[[r.trainIdx for r in m]], ransacReprojThreshold=5)
        if M is None: continue
        k = math.hypot(M[0, 0], M[1, 0]); n = len({tuple(q[r.trainIdx].round()) for r, o in zip(m, ok.ravel()) if o}); W = y.shape[::-1]; c = cv2.warpAffine(np.ones_like(x), M, W) > 0
        if n < 6 or not .2 < k < 5 or c.sum() < max(2500, .25 * min(y.size, x.size * k * k)): continue
        u, v = (cv2.GaussianBlur(t.astype(float), (0, 0), 2)[c] for t in (cv2.warpAffine(x, M, W), y)); best = max(best, (float(np.corrcoef(u, v)[0, 1]) if min(u.std(), v.std()) > 5 else 0., n))
    return best


def copies(a):
    """Compares what the pictures show, not their names: for each val and test picture (and each 奶蛙 in it) the most similar training pictures by DINOv2 and by a rough fingerprint, then corner by corner. Only names are written; nothing of val or test is shown, scored or used."""
    import os; os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoModel
    torch.set_num_threads(4); cv2.setNumThreads(4); net = AutoModel.from_pretrained("facebook/dinov2-small").eval(); sift = cv2.SIFT_create(600); meta = json.load(open(DATA / "meta.json")); photos = json.load(open(ROOT / "dataset_animals" / "meta.json")); views = []
    for root, rows in ((DATA, {n: m for n, m in meta.items() if m["kind"] != "synth"}), (DATA.with_name("dataset_animals"), {n: m for n, m in photos.items() if m["split"] != "train" and m["kind"] == "animal_only"})):
        for n, m in sorted(rows.items()):
            im = cv2.imread(str(root / "images" / m["split"] / n)); h, w = im.shape[:2]; views.append((m["split"], n, im)); f = (root / "labels" / m["split"] / n).with_suffix(".txt")
            for r in f.read_text().splitlines()[:4] if f.exists() else []:
                _, x, y, p, q = map(float, r.split()); c = im[max(0, int((y - q / 2) * h)):int((y + q / 2) * h) + 1, max(0, int((x - p / 2) * w)):int((x + p / 2) * w) + 1]
                if min(c.shape[:2]) > 20: views.append((m["split"], n, c))
    def rough(im): d = cv2.dct(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel(); return np.where(d > np.median(d), 1., -1.)
    def corners(im): g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); s = 400 / max(g.shape); g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC); return [(np.float32([p.pt for p in k]).reshape(-1, 2), e, x) for x in (g, g[:, ::-1].copy()) for k, e in [sift.detectAndCompute(x, None)]]
    look = []; ims = [v[2] for v in views]
    for k in range(0, len(ims), 32):
        x = np.stack([(cv2.resize(i, (224, 224), interpolation=cv2.INTER_AREA)[..., ::-1] / 255. - [.485, .456, .406]) / [.229, .224, .225] for i in ims[k:k + 32]])
        with torch.no_grad(): look.append(torch.nn.functional.normalize(net(torch.from_numpy(x.transpose(0, 3, 1, 2)).float()).last_hidden_state[:, 0], dim=1).numpy())
        if k % 640 == 0: print(f"{k}/{len(ims)} looked at", flush=True)
    look = np.concatenate(look); ours, held = ([i for i, v in enumerate(views) if (v[0] == "train") == t] for t in (True, False)); same = look[ours] @ look[held].T; one, two = (np.stack([rough(ims[i][:, ::t]) for i in held]) for t in (1, -1)); mine = np.stack([rough(ims[i]) for i in ours]); marks = np.maximum(mine @ one.T, mine @ two.T); detail = {}; out = defaultdict(set)
    for b, j in enumerate(held):
        for c in {*np.argsort(-same[:, b])[:24], *np.argsort(-marks[:, b])[:8]}:
            i = ours[c]
            for t in (i, j):
                if t not in detail: detail[t] = corners(ims[t])
            r, n = laid_over(detail[i], detail[j]); name = views[i][1]
            if r > .55 and (r >= .92 or n >= 25 or n >= 8 and same[c, b] >= .8 or n >= 11 and not meta[name]["kind"].startswith("naiwa")): out[name].add(views[j][1])       # limits chosen by eye on pairs with val: two different pictures of 奶蛙 itself reach .89 and 23 corners, moments of one 奶龙 animation have 11 and more
        if b % 200 == 0: print(f"{b}/{len(held)} compared", flush=True)
    for n, m in json.load(open(ROOT / "dataset_gallery_train11" / "meta.json")).items():        # older made-up pictures that were made from them
        if m["src"] in out: out[n] = out[m["src"]]
    COPIES.write_text(json.dumps({k: sorted(v) for k, v in sorted(out.items())}, indent=0)); print(f"wrote {COPIES}: {len(out)} training pictures are left out ({sum(meta[k]['kind'] == 'synth' for k in out)} of them made-up ones), because they are nearly the same as {len(set().union(*out.values()))} val and test pictures")


def sheet(a):
    """40 pictures with their boxes. --names: a file with one name in each line, of these pictures or of dataset_v15 (train only)."""
    rows = book(); names = a.names.read_text().split() if a.names else [n for n, r in rows.items() if (not a.look or a.look in r["look"].split("+")) and (not a.what or r["what"] == a.what)]; names = random.Random(a.seed).sample(names, min(40, len(names))); z = 250; c = np.full((5 * z, 8 * z, 3), 40, np.uint8)
    for k, n in enumerate(names):
        root = OUT if n in rows else DATA; im = cv2.imread(str(root / "images" / "train" / n)); s = (z - 6) / max(im.shape[:2]); im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); h, w = im.shape[:2]
        for r in (root / "labels" / "train" / n).with_suffix(".txt").read_text().splitlines(): _, x, y, p, q = map(float, r.split()); cv2.rectangle(im, (int((x - p / 2) * w), int((y - q / 2) * h)), (int((x + p / 2) * w), int((y + q / 2) * h)), (0, 0, 255), 2)
        cv2.putText(im, n[-9:-4], (3, 14), 0, .45, (255, 0, 255), 1, cv2.LINE_AA); y, x = k // 8 * z, k % 8 * z; c[y:y + h, x:x + w] = im
    cv2.imwrite(str(a.out), c, [1, 85]); print(a.out, len(names), "pictures")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); q = p.add_subparsers(dest="do", required=True); m = q.add_parser("make"); q.add_parser("check"); q.add_parser("copies"); s = q.add_parser("sheet")
    m.add_argument("--count", type=int, default=12000); m.add_argument("--seed", type=int, default=28); m.add_argument("--minutes", type=float, default=0); m.add_argument("--workers", type=int, default=3)
    s.add_argument("out", type=Path); s.add_argument("--look"); s.add_argument("--what"); s.add_argument("--names", type=Path); s.add_argument("--seed", type=int, default=0)
    a = p.parse_args(); dict(copies=copies, make=make, check=check, sheet=sheet)[a.do](a)
