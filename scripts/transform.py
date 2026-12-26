"""Turn whatever is in a picture into 奶蛙: a pig, a dog, a cup, a person. It keeps its own form, and the rest of the picture stays.

usage: transform.py PICTURE_OR_FOLDER OUT [--what pig] [--face laugh] [--keep 0.8] [--free 0.75] [--tries 3] [--seed 0]

--what   what the picture shows, in English ("pig"). Without it, SigLIP 2 picks a word from THINGS
--face   smile, laugh, cry, angry or surprised
--keep   0 to 1: how much the words speak of that thing. Low = plain 奶蛙 skin
--free   0 to 1: how freely to draw. Low = nearly the original painted yellow, high = more 奶蛙, but the form can change
--tries  draw this many and keep the best: still that kind of thing, one face, most like 奶蛙
"""
import argparse, sys, tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps

sys.path.insert(0, str(Path(__file__).parent))
from restore import to_image, to_tensor
from transform_data import ROOT, WORDS, Finder, find_masks, forms, paint_eyes
from transform_nets import add_parts, load_unet, load_vae, merge_parts

MODEL, SD = ROOT / "model" / "transform.pt", ROOT / "runs" / "restore" / "sd21"
FACES = dict(zip(["smile", "laugh", "cry", "angry", "surprised"], WORDS["face"]))
KINDS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
THINGS = """pig, dog, cat, cow, horse, sheep, goat, rabbit, mouse, hamster, squirrel, fox, wolf, lion, tiger, leopard, bear, panda, koala, monkey, gorilla, elephant, giraffe, hippopotamus, rhinoceros, zebra, camel, deer, kangaroo,
hedgehog, capybara, sloth, raccoon, llama, manatee, salamander, otter, seal, walrus, whale, dolphin, shark, fish, octopus, crab, turtle, frog, toad, lizard, snake, crocodile, dinosaur, dragon, chicken, chick, duck, goose, swan, bird, parrot, owl, eagle, penguin, bee, butterfly, snail,
man, woman, child, baby, astronaut, teddy bear, doll, toy robot, statue, snowman, apple, banana, pear, orange, lemon, strawberry, watermelon, pineapple, pumpkin, tomato, carrot, corn, potato, egg, mushroom, bread, hamburger, pizza,
cake, ice cream, donut, sushi, dumpling, mug, teapot, kettle, bottle, glass, bowl, vase, lamp, clock, chair, sofa, bed, table, book, phone, laptop, camera, television, guitar, piano, backpack, handbag, shoe, boot, hat, umbrella,
ball, balloon, cactus, flower, tree, cloud, rock, house, tower, car, bus, truck, train, airplane, boat, bicycle, motorcycle, rocket, fire hydrant, letter, number""".replace("\n", " ").split(", ")
ALIVE = set(THINGS[:THINGS.index("apple")])  # these have eyes of their own
CARS = {"car", "bus", "truck", "train"}
PLAIN = {"man", "woman", "child", "baby", "statue"}  # words that would bring back a human face
AVOID = "blurry picture, holding something, food, wearing clothes, wearing glasses, extra hands, two faces"
YELLOW = np.array([243, 200, 84], np.float32)


class Transform:
    def __init__(self, model=MODEL, sd=SD, device=None, rank=32):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"); self.kind = torch.float32 if self.dev == "cpu" else torch.float16
        self.net = add_parts(load_unet(sd), rank, rank // 2); bad = self.net.load_state_dict(torch.load(model, map_location="cpu", weights_only=True), strict=False).unexpected_keys; assert not bad, bad[:3]
        merge_parts(self.net.to(self.dev, self.kind).eval())
        self.vae = load_vae(sd, self.dev, torch.float32 if self.dev == "cpu" else torch.bfloat16); self.sd = str(sd); self.said = {}
        self.abar = torch.cumprod(1 - torch.linspace(0.00085 ** .5, 0.012 ** .5, 1000, dtype=torch.float64) ** 2, 0)

    def latent(self, x): return self.vae.to_latent(x.to(next(self.vae.parameters()).dtype)).float()
    def picture(self, z): return self.vae.to_picture(z.to(next(self.vae.parameters()).dtype)).float()

    def words(self, text):
        if text not in self.said:
            from transformers import CLIPTextModel, CLIPTokenizer
            if not hasattr(self, "text"): self.tok, self.text = CLIPTokenizer.from_pretrained(f"{self.sd}/tokenizer"), CLIPTextModel.from_pretrained(f"{self.sd}/text_encoder", variant="fp16", torch_dtype=torch.float32).eval()
            with torch.no_grad(): self.said[text] = self.text(self.tok(text, max_length=77, padding="max_length", truncation=True, return_tensors="pt").input_ids)[0].to(self.dev, self.kind)
        return self.said[text]

    @torch.no_grad()
    def looks(self, im, mask, extra=()):
        """How sure SigLIP 2 is of each of THINGS (and extra) for the subject. Adds up to 1."""
        if not hasattr(self, "seer"):
            from transformers import AutoModel, AutoProcessor
            name = "google/siglip2-base-patch16-224"; self.seer, self.pro = AutoModel.from_pretrained(name).to(self.dev).eval(), AutoProcessor.from_pretrained(name); self.names = self.read(THINGS)
        b = mask.point(lambda v: 255 * (v > 127)).getbbox() or (0, 0, *im.size); p = max(b[2] - b[0], b[3] - b[1]) // 10
        cut = im.crop((max(0, b[0] - p), max(0, b[1] - p), min(im.width, b[2] + p), min(im.height, b[3] + p))); names = torch.cat([self.names, self.read(extra)]) if extra else self.names
        return (100 * names @ self.unit(self.seer.get_image_features(**self.pro(images=[cut], return_tensors="pt").to(self.dev)))[0]).softmax(-1).tolist()

    def read(self, words): return self.unit(self.seer.get_text_features(**self.pro(text=[f"a photo of a {w}" for w in words], padding="max_length", max_length=64, return_tensors="pt").to(self.dev)))

    def guess(self, im, mask):
        """What is the subject? One of THINGS."""
        return THINGS[int(np.argmax(self.looks(im, mask)))]

    def still(self, result):
        """0 to 1: is the result still that kind of thing (a pig with a snout), and are its forms still there? People are left out of the first part: their head is new."""
        same = same_forms(self.small, result, self.mask, self.at[0])
        if self.kind_of in PLAIN: return same
        own = () if self.kind_of in THINGS else (self.kind_of,); return .5 * same + .5 * self.looks(result, self.mask, own)[-1 if own else THINGS.index(self.kind_of)]

    @staticmethod
    def unit(o): return torch.nn.functional.normalize(o if torch.is_tensor(o) else o.pooler_output, dim=-1)

    @torch.no_grad()
    def draw(self, im, mask, at, what="", face="smile", marks="bright yellow skin, cream belly", keep=None, free=.75, seed=0, steps=24, guide=3.5, calm=.8, hold=None, grow=2, start=None, nose=None):
        """im: RGB and mask: L, same size, sides that divide by 64. at: from face(). calm: how much to undo the colour shift of guide. hold: for which share of the steps the eyes are kept in place. start: a picture to begin with, in place of im painted yellow, except for nose, a box that keeps its nostrils."""
        eyes, smile = at; h, m = forms(im, mask, (), grow, nose=nose); light = np.asarray(h.convert("L"), np.float32)[..., None] / 255; h = paint_eyes(h, eyes, smile=smile); w, t = im.size; to = lambda p: self.latent(to_tensor(p).to(self.dev) * 2 - 1); small = lambda p: torch.from_numpy(np.asarray(p.resize((w // 8, t // 8), Image.BOX), np.float32) / 255)[None, None].to(self.dev)
        c, real, k = to(h), to(im), small(m); a = np.asarray(m, np.float32)[..., None] / 255
        tone = .62 + .52 * light
        if nose: spot = Image.new("L", im.size); ImageDraw.Draw(spot).ellipse(nose, fill=255); b = np.asarray(spot.filter(ImageFilter.GaussianBlur(max(1, .06 * (nose[2] - nose[0])))), np.float32)[..., None] / 255; tone = tone * (1 - b) + (.3 + 1.03 * light) * b  # dark nostrils
        self.painted = paint_eyes(Image.fromarray((np.asarray(im, np.float32) * (1 - a) + a * np.clip(YELLOW * tone, 0, 255)).astype(np.uint8)), eyes, smile=smile, shine=True); self.painted = self.painted if start is None else self.put_nose(start, self.painted, nose); face0 = to(self.painted)
        spots = Image.new("L", im.size); pen = ImageDraw.Draw(spots); [pen.ellipse([x - .6 * d, y - .6 * d, x + .6 * d, y + .6 * d], fill=255) for x, y, d in eyes]; spots = self.near(spots, smile); nose and pen.ellipse(nose, fill=255); spots = small(spots)
        keep = (.8 if smile is None else .5) if keep is None else keep; hold = (.3 if smile is None else .65) if hold is None else hold; say = lambda what: self.words(", ".join(s for s in [f"naiwa {what}".strip(), marks, FACES.get(face, face), "sharp 3D render"] if s)); ctx = torch.cat([self.words(AVOID), torch.lerp(say(""), say(what), keep)])
        ts = torch.linspace(free * 999, 0, round(steps * free) + 1).round().long()[:-1]; A = lambda i: float(self.abar[i]); g = torch.Generator().manual_seed(seed)
        z = A(ts[0]) ** .5 * face0 + (1 - A(ts[0])) ** .5 * torch.randn(1, 4, t // 8, w // 8, generator=g).to(self.dev); old = None; soft = torch.nn.functional.max_pool2d(k, 3, 1, 1)
        for n, i in enumerate(ts):  # DPM-Solver++ (2M)
            x = torch.cat([z, c, k * 2 - 1], 1).to(self.kind); lo, hi = self.net(torch.cat([x, x]), torch.full((2,), int(i), device=self.dev), ctx).float().chunk(2); e = lo + guide * (hi - lo)
            s, al = (1 - A(i)) ** .5, A(i) ** .5; x0 = (z - s * e) / al; x0 = torch.lerp(x0, self.match(x0, (z - s * hi) / al, k), calm); x0 = x0 * soft + real * (1 - soft)
            if n < hold * len(ts): x0 = x0 * (1 - spots) + face0 * spots
            if n + 1 == len(ts): z = x0; break
            j = ts[n + 1]; s2, al2 = (1 - A(j)) ** .5, A(j) ** .5; lam, lam2 = np.log(al / s), np.log(al2 / s2); hh = lam2 - lam
            d = x0 if old is None else x0 + (x0 - old[0]) * hh / (2 * (lam - old[1])); z = s2 / s * z - al2 * (np.exp(-hh) - 1) * d; old = (x0, lam)
        return to_image(self.picture(z).cpu() / 2 + .5)

    def find(self):
        if not hasattr(self, "finder"): self.finder = Finder(self.dev)
        return self.finder

    @staticmethod
    def near(spots, smile):
        if smile: x, y, w = smile; ImageDraw.Draw(spots).ellipse([x - .6 * w, y - .3 * w, x + .6 * w, y + .15 * w], fill=255)
        return spots

    def face(self, im, mask, what):
        """Where 奶蛙's face goes, in pixels: eyes [(x, y, width)] and smile (x, y, width) or None. An animal gets eyes over its own eyes, a thing gets a face on its largest smooth surface: on a car's door, not on its windows."""
        if what in ALIVE or not what:
            return self.find().eyes(im, mask), None
        m = (np.asarray(mask) > 127).astype(np.uint8); got = self.flat(im, mask, m)
        if what in CARS:  # no eyes on glass or wheels
            free = m.copy()
            for _, sure, b in self.find()(im, "a car window. a windshield. a wheel. a headlight."):
                w, t = b[2] - b[0], b[3] - b[1]; x0, y0, x1, y1 = (int(max(0, v)) for v in (b[0] + .08 * w, b[1] + .08 * t, b[2] - .08 * w, b[3] - .08 * t))
                if sure > .25 and w * t < .4 * m.sum(): free[y0:y1, x0:x1] = 0
            lost = lambda x, y, w: 1 - free[int(max(0, y - w / 2)):int(y + w / 2) + 1, int(max(0, x - w / 2)):int(x + w / 2) + 1].mean()
            if any(lost(*e) > .3 for e in got[0]) and free.sum() > .15 * m.sum(): return self.flat(im, mask, free)
        return got

    @staticmethod
    def flat(im, mask, m):
        """A face on the largest surface of m with few lines on it."""
        d = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]; ys, _ = np.where(m); up = 1.25 - .5 * (np.arange(m.shape[0]) - ys.min()) / max(1, np.ptp(ys))
        g = np.asarray(forms(im, mask)[0].convert("L")); lines = (cv2.Canny(g, 40, 110) > 0) & (d > .15 * d.max()); lines = cv2.GaussianBlur(lines.astype(np.float32), (0, 0), .4 * float(d.max())); lines /= max(float(lines.max()), 1e-6)
        y, x = np.unravel_index((d * up[:, None] * (1 - .6 * lines)).argmax(), d.shape); r = float(d[y, x]); return [(x - .42 * r, y - .15 * r, .42 * r), (x + .42 * r, y - .15 * r, .42 * r)], (x, y + .38 * r, .6 * r)

    def person(self, im, mask):
        """A person becomes 奶蛙 in their own clothes: returns the picture with a big smooth head, the mask of head and bare skin only, and the face. A human face in yellow looks creepy. None if there is no head."""
        eyes = self.find().eyes(im, mask); head = self.finder.head
        if head is None or not eyes: return None
        x0, y0, x1, y1 = head; w, t = x1 - x0, y1 - y0; m = np.asarray(mask) > 127; lab = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2LAB).astype(np.float32); X, Y = np.meshgrid(np.arange(im.width), np.arange(im.height)); ex, ey = np.mean([e[0] for e in eyes]), np.mean([e[1] for e in eyes])
        cheek = m & (np.abs(X - ex) < .25 * w) & (Y > ey) & (Y < ey + .3 * t); tone = np.median(lab[cheek], 0) if cheek.sum() > 20 else np.median(lab[m], 0)
        skin = (m & (np.hypot(lab[..., 1] - tone[1], lab[..., 2] - tone[2]) < 14) & (np.abs(lab[..., 0] - tone[0]) < 75)).astype(np.uint8); r = max(1, round(.04 * w)); disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)); skin = cv2.morphologyEx(cv2.morphologyEx(skin, cv2.MORPH_OPEN, disk), cv2.MORPH_CLOSE, disk)
        n, spots, info, _ = cv2.connectedComponentsWithStats(skin); skin = np.isin(spots, [i for i in range(1, n) if info[i][4] > .04 * w * t])
        cx, cy, a, b = (x0 + x1) / 2, (y0 + y1) / 2 - .02 * t, .74 * w, .62 * t; u, v = (X - cx) / a, (Y - cy) / b; far = u ** 2 + np.where(v < 0, np.abs(v) ** 2, np.abs(v) ** 2.6); dome = far < 1
        old = m & (np.abs(X - cx) < 1.1 * w) & (Y < y1) & (Y > y0 - .3 * t) & ~dome & (Y < cy); skin = (skin | dome | old).astype(np.float32); new = Image.fromarray((255 * cv2.GaussianBlur(skin, (0, 0), 1.2)).astype(np.uint8))
        light = 150 + 70 * np.sqrt(np.clip(1 - far, 0, 1)) - 35 * v - 12 * u; k = cv2.GaussianBlur(dome.astype(np.float32), (0, 0), 1.2)[..., None]; im = Image.fromarray(np.clip(np.asarray(im, np.float32) * (1 - k) + light[..., None] * k, 0, 255).astype(np.uint8))
        fx = cx + np.clip(ex - cx, -.12 * w, .12 * w); return im, new, ([(fx - .3 * w, ey, .3 * w), (fx + .3 * w, ey, .3 * w)], (fx, ey + .34 * t, .36 * w))

    @staticmethod
    def match(a, b, k):
        """a with the average and spread of b inside the mask: strong guidance alone makes the yellow too bright and too green."""
        n = k.sum().clamp(min=1); at = lambda x: (x * k).sum((2, 3), keepdim=True) / n; wide = lambda x: (((x - at(x)) ** 2 * k).sum((2, 3), keepdim=True) / n) ** .5
        return (a - at(a)) * wide(b) / wide(a).clamp(min=1e-4) + at(b)

    def fit(self, im, area=512 * 512):
        k = (area / (im.width * im.height)) ** .5; return im.resize([max(256, round(v * k / 64) * 64) for v in im.size], Image.LANCZOS)

    def __call__(self, path, tries=1, seed=0, **how): return [self.whole(self.closer(g)) for g in self.draws(path, tries, seed, **how)]

    def draws(self, path, tries=1, seed=0, **how):
        """Results for the part of the picture with the subject, one after the other. whole() puts one back into the picture."""
        self.im = im = ImageOps.exif_transpose(Image.open(path)).convert("RGB"); im.thumbnail((2048, 2048))
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "in.png"; im.save(f); m = find_masks([f], Path(d) / "m")[0]
            mask = Image.open(m).convert("L").resize(im.size, Image.BICUBIC) if m.exists() else Image.new("L", im.size, 255)
        b = mask.point(lambda v: 255 * (v > 127)).getbbox() or (0, 0, *im.size); p = int(.12 * max(b[2] - b[0], b[3] - b[1])); self.box = box = (max(0, b[0] - p), max(0, b[1] - p), min(im.width, b[2] + p), min(im.height, b[3] + p)); self.full = mask
        small = self.fit(im.crop(box)); self.mask = mask.crop(box).resize(small.size, Image.LANCZOS)
        if how.get("what") is None: how["what"] = self.guess(im, mask); print("looks like:", how["what"])
        got = self.person(small, self.mask) if how["what"] in PLAIN else None
        self.head = self.nose = None
        if got: small, self.mask, self.at = got; self.head = self.finder.head; self.full = Image.new("L", im.size); self.full.paste(self.mask.resize((box[2] - box[0], box[3] - box[1]), Image.LANCZOS), box[:2])
        else:
            self.at = self.face(small, self.mask, how["what"])
            if how["what"] in ALIVE: self.head, self.nose = self.finder.head, self.finder.nose
        self.small, self.kind_of = small, how["what"]
        if how["what"] in PLAIN: how["what"] = ""
        for i in range(tries): yield self.draw(small, self.mask, self.at, seed=seed + i, nose=self.nose, **how)

    @staticmethod
    def put_nose(start, painted, nose):
        """start with the nose of painted, in the colour that start has there."""
        if nose is None: return start
        x0, y0, x1, y1 = nose; p = .12 * (x1 - x0); spot = Image.new("L", start.size); ImageDraw.Draw(spot).ellipse([x0 - p, y0 - p, x1 + p, y1 + p], fill=255); k = np.asarray(spot, np.float32)[..., None] / 255; s, q = np.asarray(start, np.float32), np.asarray(painted, np.float32)
        q = q + np.median(s[k[..., 0] > .5], 0) - np.median(q[k[..., 0] > .5], 0) if k.any() else q; k = np.asarray(spot.filter(ImageFilter.GaussianBlur(max(1, p / 2))), np.float32)[..., None] / 255
        return Image.fromarray(np.clip(s * (1 - k) + q * k, 0, 255).astype(np.uint8))

    def closer(self, g, seed=0, free=.55, **how):
        """g with its head drawn once more, close up: a small snout or mouth gets lost at the size of the whole subject. Gives g back if there is no head, or if the head already fills the picture."""
        if not self.head: return g
        x0, y0, x1, y1 = self.head; w = 1.25 * max(x1 - x0, y1 - y0); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; b = [round(v) for v in (max(0, cx - w / 2), max(0, cy - w / 2), min(g.width, cx + w / 2), min(g.height, cy + w / 2))]
        if (b[2] - b[0]) * (b[3] - b[1]) > .6 * g.width * g.height or min(b[2] - b[0], b[3] - b[1]) < 24: return g
        near = self.fit(self.small.crop(b)); kx, ky = near.width / (b[2] - b[0]), near.height / (b[3] - b[1]); move = lambda e: (kx * (e[0] - b[0]), ky * (e[1] - b[1]), *(kx * v for v in e[2:3])); eyes, smile = self.at
        new = self.draw(near, self.mask.crop(b).resize(near.size, Image.LANCZOS), ([move(e) for e in eyes], smile and move(smile)), "" if self.kind_of in PLAIN else self.kind_of, free=free, seed=seed, start=g.crop(b).resize(near.size, Image.LANCZOS), nose=self.nose and (*move(self.nose)[:2], *move(self.nose[2:])[:2]), **how)
        size = b[2] - b[0], b[3] - b[1]; r = max(2, round(.06 * min(size))); edge = Image.new("L", size); ImageDraw.Draw(edge).rectangle([2 * r * (b[0] > 0), 2 * r * (b[1] > 0), size[0] - 2 * r * (b[2] < g.width), size[1] - 2 * r * (b[3] < g.height)], fill=255)
        out = g.copy(); out.paste(new.resize(size, Image.LANCZOS), b[:2], edge.filter(ImageFilter.GaussianBlur(r))); return out

    def whole(self, g):
        size = self.box[2] - self.box[0], self.box[3] - self.box[1]; r = max(1, round(max(size) / 512)); out = self.im.copy(); edge = self.full.crop(self.box).filter(ImageFilter.MaxFilter(4 * r + 1)).filter(ImageFilter.GaussianBlur(1.5 * r))
        out.paste(g.resize(size, Image.LANCZOS), self.box[:2], edge); return out


def stray_green(im, mask, eyes):
    """0 to .5: how much of 奶蛙's eye green is far from the eyes, like a ring around a nostril."""
    if not eyes: return 0.
    h = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2HSV); m = cv2.erode((np.asarray(mask.resize(im.size)) > 127).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; X, Y = np.meshgrid(np.arange(im.width), np.arange(im.height)); far = np.min([np.hypot(X - x, Y - y) / d for x, y, d in eyes], 0) > 2.3
    return float(min(.5, ((h[..., 0] > 31) & (h[..., 0] < 95) & (h[..., 1] > 70) & (h[..., 2] > 50) & m & far).sum() / sum(d * d for _, _, d in eyes)))


def same_forms(im, result, mask, eyes=()):
    """0 to 1: are the snout, ears, legs and folds of im still there in the result? Compares where the lines are, without the eyes."""
    m = np.asarray(mask.resize(im.size)) > 127; spots = Image.new("L", im.size, 255); pen = ImageDraw.Draw(spots); [pen.ellipse([x - .7 * d, y - .7 * d, x + .7 * d, y + .7 * d], fill=0) for x, y, d in eyes]
    m = cv2.erode(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool) & (np.asarray(spots) > 0); got = []
    if m.sum() < 500: return 1.
    for p in (im, result):
        g = np.asarray(forms(p, mask)[0].convert("L"), np.float32) / 255; g = cv2.GaussianBlur(g, (0, 0), 1.5); x, y = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1); a = np.arctan2(y, x) * 2; n = np.minimum(np.hypot(x, y), .4)
        got.append(np.concatenate([cv2.GaussianBlur(v, (0, 0), 4)[m] for v in (n * np.cos(a), n * np.sin(a), n)]))  # doubled angle: a line stays the same line when light and dark change places
    a, b = got; return float(max(0, (a * b).sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-6)))


def face_fault(im, mask):
    """0 = one face, .4 = no eyes, .6 = more than two eyes, or two too far apart for one face (a second head). An eye is black, with a green ring and yellow skin around it."""
    m = np.asarray(mask.resize(im.size).filter(ImageFilter.MaxFilter(9))) > 127; h = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2HSV); H, S, V = h[..., 0], h[..., 1], h[..., 2]; ys, xs = np.where(m)
    if not len(ys): return .4
    big = float(np.ptp(xs) * np.ptp(ys)) ** .5; dark, green, skin = (V < 75) & m, (H > 34) & (H < 95) & (S > 60) & (V > 60), (H > 12) & (H < 36) & (S > 75) & (V > 90); found, plain = [], 0
    n, spots, info, at = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8); grow = lambda b, r: cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    for i in range(1, n):
        _, _, w, t, area = info[i]; d = max(w, t)
        if area < max(12, (big * .012) ** 2) or d > big * .3 or d > 3 * min(w, t) or area < .4 * w * t: continue
        b = (spots == i).astype(np.uint8); near, far = grow(b, max(2, int(d * .35))), grow(b, max(3, int(d * .9))); ring, around = green[near & (b == 0)].mean(), skin[far & ~near].mean()
        if ring > .3 and around > .5: found.append((*at[i], d))
        plain += d > .06 * big and around > .9  # big eyes can have hardly any green
    found = [e for e in found if e[2] >= .25 * max(e[2] for e in found)]
    if not found: return 0. if 1 <= plain <= 2 else .4
    return 0. if len(found) == 1 or len(found) == 2 and np.hypot(found[0][0] - found[1][0], found[0][1] - found[1][1]) < 6.5 * (found[0][2] + found[1][2]) / 2 else .6


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("input", type=Path); p.add_argument("out", type=Path); p.add_argument("--what"); p.add_argument("--keep", type=float); p.add_argument("--face", choices=list(FACES))
    p.add_argument("--free", type=float); p.add_argument("--tries", type=int, default=3); p.add_argument("--seed", type=int, default=0); p.add_argument("--model", default=MODEL); p.add_argument("--sd", default=SD, help="folder with Stable Diffusion 2.1 base"); a = p.parse_args()
    files = sorted(f for f in a.input.iterdir() if f.suffix.lower() in KINDS) if a.input.is_dir() else [a.input]; a.out.mkdir(parents=True, exist_ok=True); t = Transform(a.model, a.sd)
    from ultralytics import YOLO
    look = YOLO(ROOT / "model" / "naiwa.pt")
    for f in files:
        best, top, sure = None, -9., 0.
        for g in t.draws(f, a.tries, a.seed, **{k: v for k in ("what", "face", "keep", "free") if (v := getattr(a, k)) is not None}):
            seen = look(g, verbose=False, conf=.01)[0].boxes; now = float(seen.conf[0]) if len(seen) else 0.
            points = t.still(g) + .4 * now - face_fault(g, t.mask) - stray_green(g, t.mask, t.at[0])  # a lost snout, a second head or no eyes: rather another draw
            if points > top: best, top, sure = g, points, now
        best = t.closer(best, **{k: v for k in ("face", "keep") if (v := getattr(a, k)) is not None}); t.whole(best).save(a.out / (f.stem + ".png")); print(f"{f.name}: 奶蛙 {sure:.0%}", flush=True)


if __name__ == "__main__": main()
