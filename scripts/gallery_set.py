"""Make upload-like pictures (screenshots, crops, compression, collages...) from real pictures of ONE split.

usage: gallery_set.py DATASET ANIMALS OUTDIR eval PER_CASE        writes OUTDIR/{images,labels}/{val,test}
       gallery_set.py DATASET ANIMALS OUTDIR train COUNT SEED     writes OUTDIR/{images,labels}/train
Half the pictures contain 奶蛙. Half of the others show 奶龙, the rest animals, cows, memes and lookalikes.
Training never uses the cases in HELD_OUT, so evaluation also measures distortions the model has not practised.
"""
import json, random, sys
from pathlib import Path
import cv2, numpy as np
from PIL import Image, ImageDraw, ImageFont

CASES = ["screenshot", "tight_crop", "low_quality", "bad_light", "caption_cover", "collage", "small_in_scene", "screen_photo", "sticker_cover"]
HELD_OUT = {"screen_photo", "sticker_cover"}
FONT = "/System/Library/Fonts/STHeiti Medium.ttc"
WORDS = "哈哈哈 笑死我了 今天也要开心 在吗 收到 好的好的 不想上班 救命 太可爱了 晚安 吃了吗 真的假的 我不理解 加油打工人 这是什么 周末快乐".split()
D, A, out, mode, count = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5])
if out.exists(): sys.exit(f"{out} already exists")
rng = random.Random(sys.argv[6] if len(sys.argv) > 6 else "gallery")


def load(f):
    im = cv2.imread(str(f)); h, w = im.shape[:2]; s = 900 / max(h, w)
    if s < 1: im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    h, w = im.shape[:2]; l = f.parents[2] / "labels" / f.parent.name / (f.stem + ".txt")
    rows = [list(map(float, r.split()))[1:] for r in l.read_text().splitlines()] if l.exists() else []
    return im, np.array([[(x-a/2)*w, (y-b/2)*h, (x+a/2)*w, (y+b/2)*h] for x, y, a, b in rows]).reshape(-1, 4)


def text(im, s, xy, size, fill, box=None):
    p = Image.fromarray(im); d = ImageDraw.Draw(p); f = ImageFont.truetype(FONT, int(size))
    if box: d.rounded_rectangle([xy[0]-size*.5, xy[1]-size*.4, xy[0]+f.getlength(s)+size*.5, xy[1]+size*1.4], size*.4, fill=box)
    d.text(xy, s, font=f, fill=fill, stroke_width=0 if box else max(1, int(size/12)), stroke_fill=(0, 0, 0) if sum(fill) > 380 else (255, 255, 255))
    return np.array(p)


def paste(canvas, im, b, x, y, w, h):
    canvas[y:y+h, x:x+w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
    return b * np.array([w/im.shape[1], h/im.shape[0]] * 2) + [x, y, x, y]


def screenshot(im, b, pool):
    W, H = 720, rng.choice([1280, 1440, 1560]); dark = rng.random() < .4
    bg, fg = ((25, 25, 28), (230, 230, 230)) if dark else ((240, 240, 243), (30, 30, 30))
    c = np.full((H, W, 3), bg, np.uint8)
    c = text(c, f"{rng.randint(0, 23)}:{rng.randint(10, 59)}", (36, 18), 28, fg, bg); c = text(c, rng.choice(["相册", "群聊(128)", "奶茶小分队", "详情", "朋友圈"]), (290, 70), 34, fg, bg)
    s = min(rng.uniform(.5, .95) * W / im.shape[1], .55 * H / im.shape[0]); w, h = int(im.shape[1]*s), int(im.shape[0]*s)
    x, y = rng.choice([110, W-w-20, (W-w)//2]), rng.randint(150, max(151, H-h-260)); x = max(0, min(x, W-w))
    for k in range(3):
        yy = rng.choice([y-90, y+h+40+80*k])
        if 130 < yy < H-140 and not (y-70 < yy < y+h): c = text(c, rng.choice(WORDS), (rng.choice([110, 300]), yy), 30, (20, 20, 20), rng.choice([(255, 255, 255), (150, 236, 105)]))
    b = paste(c, im, b, x, y, w, h); cv2.rectangle(c, (0, H-110), (W, H), tuple(int(v*.93) for v in bg), -1)
    return c, b


def tight_crop(im, b, pool):
    h, w = im.shape[:2]
    if len(b):
        t = b[np.argmax((b[:, 2]-b[:, 0]) * (b[:, 3]-b[:, 1]))]; bw, bh = t[2]-t[0], t[3]-t[1]
        cw, ch = bw * rng.uniform(.65 if mode == "eval" else .85, 1), bh * rng.uniform(.5, .75)   # keeps the head, cuts the body; the box may be wider than what is left
        x, y = t[0] + rng.uniform(0, bw-cw), t[1] + rng.uniform(-.04, .06) * bh
    else:
        cw, ch = w * rng.uniform(.5, .8), h * rng.uniform(.5, .8); x, y = rng.uniform(0, w-cw), rng.uniform(0, (h-ch) * .5)
    x0, y0, x1, y1 = max(0, int(x)), max(0, int(y)), min(w, int(x+cw)), min(h, int(y+ch))
    return im[y0:y1, x0:x1].copy(), b - [x0, y0, x0, y0]


def low_quality(im, b, pool):
    h, w = im.shape[:2]; s = rng.uniform(90, 170) / max(h, w)
    t = cv2.resize(im, (max(8, int(w*s)), max(8, int(h*s))), interpolation=cv2.INTER_AREA)
    for _ in range(rng.randint(1, 3)): t = cv2.imdecode(cv2.imencode(".jpg", t, [1, rng.randint(12, 35)])[1], 1)
    return cv2.resize(t, (w, h), interpolation=rng.choice([cv2.INTER_NEAREST, cv2.INTER_LINEAR])), b


def bad_light(im, b, pool):
    f = im.astype(np.float32); k = rng.choice(["dark", "bright", "grey", "cast", "invert_warm"])
    if k == "dark": f = f * rng.uniform(.18, .4) + np.random.default_rng(rng.randint(0, 9**9)).normal(0, 9, f.shape)
    elif k == "bright": f = 255 - (255-f) * rng.uniform(.25, .5)
    elif k == "grey": f = np.repeat(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)[..., None], 3, 2) * rng.uniform(.7, 1.1)
    elif k == "cast": f = f * [rng.uniform(.35, 1.2) for _ in range(3)]
    else: f = f * [.55, .8, 1.15] * rng.uniform(.6, 1)
    return f.clip(0, 255).astype(np.uint8), b


def caption_cover(im, b, pool):
    h, w = im.shape[:2]; im = im.copy()
    for _ in range(rng.randint(1, 3)):
        z = w * rng.uniform(.07, .14); im = text(im, rng.choice(WORDS), (rng.uniform(0, w*.4), rng.uniform(0, max(1, h-z*1.5))), max(12, z), rng.choice([(255, 255, 255), (0, 0, 0), (60, 60, 240), (0, 230, 255)]))
    return im, b


def collage(im, b, pool):
    n, m = rng.choice([(2, 2), (3, 2), (3, 3), (2, 1)]); z = 300; c = np.full((m*z, n*z, 3), rng.choice([0, 255]), np.uint8); keep = []
    spot = rng.randrange(n*m)
    for k in range(n*m):
        i, q = (im, b) if k == spot else load(rng.choice(pool)); s = (z-8) / max(i.shape[:2]); w, h = max(1, int(i.shape[1]*s)), max(1, int(i.shape[0]*s))
        keep.append(paste(c, i, q, k % n*z + (z-w)//2, k//n*z + (z-h)//2, w, h))
    return c, np.concatenate(keep)


def small_in_scene(im, b, pool):
    s, _ = load(rng.choice(pool)); s = cv2.resize(s, (960, max(500, int(960*s.shape[0]/s.shape[1])))); H, W = s.shape[:2]
    k = rng.uniform(.2, .34) * min(H, W) / max(im.shape[:2]); w, h = int(im.shape[1]*k), int(im.shape[0]*k)
    return s, paste(s, im, b, rng.randint(0, W-w), rng.randint(0, H-h), w, h)


def screen_photo(im, b, pool):
    h, w = im.shape[:2]; p = int(max(h, w) * .15); c = cv2.copyMakeBorder(im, p, p, p, p, cv2.BORDER_CONSTANT, value=(18, 16, 15)); H, W = c.shape[:2]
    j = lambda: rng.uniform(0, .1); a = np.float32([[0, 0], [W, 0], [W, H], [0, H]]); q = np.float32([[W*j(), H*j()], [W*(1-j()), H*j()], [W*(1-j()), H*(1-j())], [W*j(), H*(1-j())]])
    M = cv2.getPerspectiveTransform(a, q); c = cv2.warpPerspective(c, M, (W, H), borderValue=(70, 90, 110)).astype(np.float32)
    y, x = np.mgrid[:H, :W]; c *= (1 + .13*np.sin((x + y*rng.uniform(-.4, .4)) * rng.uniform(1.5, 2.6)))[..., None]
    c += 90 * np.exp(-(((x-W*rng.random())/(W*.18))**2 + ((y-H*rng.random())/(H*.18))**2))[..., None]
    b = np.array([(lambda t: [*t.min(0), *t.max(0)])(cv2.perspectiveTransform(np.float32([[[x0+p, y0+p], [x1+p, y0+p], [x1+p, y1+p], [x0+p, y1+p]]]), M)[0]) for x0, y0, x1, y1 in b]).reshape(-1, 4)
    return cv2.GaussianBlur(c.clip(0, 255).astype(np.uint8), (3, 3), 0), b


def sticker_cover(im, b, pool):
    im = im.copy(); h, w = im.shape[:2]; t = b[0] if len(b) else [w*.2, h*.15, w*.8, h*.9]; bw, bh = t[2]-t[0], t[3]-t[1]
    for _ in range(rng.randint(2, 4)):
        r = max(4, int(min(bw, bh) * rng.uniform(.09, .15))); q = (int(rng.uniform(t[0], t[2])), int(rng.uniform(t[1]+bh*.1, t[3]))); col = [rng.randint(40, 255) for _ in range(3)]
        cv2.circle(im, q, r, col, -1, cv2.LINE_AA); cv2.circle(im, q, r, (255, 255, 255), max(1, r//8), cv2.LINE_AA)
    return im, b


def pools(split):
    meta = json.load(open(D / "meta.json")); p = dict(naiwa=[], nailong=[], other=[])
    for n, m in meta.items():
        if m["split"] == split and m["kind"] != "synth": p["naiwa" if m["kind"].startswith("naiwa") else "nailong" if m["kind"] == "nailong" else "other"].append(D / "images" / split / n)
    if split != "train":     # animal training photos are already part of DATASET
        am = json.load(open(A / "meta.json")); p["other"] += [f for f in sorted((A / "images" / split).glob("*.jpg")) if am[f.name]["kind"] == "animal_only"]
    return p


meta = {}
for split in (["train"] if mode == "train" else ["val", "test"]):
    for k in ("images", "labels"): (out / k / split).mkdir(parents=True)
    p = pools(split); print(split, {k: len(v) for k, v in p.items()}); assert all(p.values())
    cases = [c for c in CASES if mode == "eval" or c not in HELD_OUT]
    jobs = [(c, i) for c in cases for i in range(count if mode == "eval" else count // len(cases))]; bag = {}
    for case, i in jobs:
        kind = "naiwa" if i % 2 == 0 else "nailong" if i % 4 == 1 else "other"
        if not bag.get((case, kind)): bag[case, kind] = rng.sample(p[kind], len(p[kind]))
        f = bag[case, kind].pop(); im, b0 = load(f); im, b = globals()[case](im, b0, p["nailong"] + p["other"] * 1)
        h, w = im.shape[:2]; c = np.clip(b, 0, [w, h, w, h]); full = np.maximum((b[:, 2]-b[:, 0]) * (b[:, 3]-b[:, 1]), 1)
        keep = ((c[:, 2]-c[:, 0]) * (c[:, 3]-c[:, 1]) / full > .2) & (c[:, 2]-c[:, 0] > 4) & (c[:, 3]-c[:, 1] > 4); c = c[keep]
        assert (len(c) > 0) == (kind == "naiwa"), (case, f)
        name = f"up{split}_{case}_{i:04d}.jpg"; cv2.imwrite(str(out / "images" / split / name), im, [1, 92])
        (out / "labels" / split / name).with_suffix(".txt").write_text("".join(f"0 {(a+e)/2/w:.6f} {(q+g)/2/h:.6f} {(e-a)/w:.6f} {(g-q)/h:.6f}\n" for a, q, e, g in c))
        meta[name] = dict(kind=case, has=kind, group=f.stem, src=f.name, split=split)
json.dump(meta, open(out / "meta.json", "w"))
(out / "data.yaml").write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: naiwa\n")
print(len(meta), "pictures")
