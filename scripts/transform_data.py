"""Prepare 奶蛙 pictures for train_transform.py: square crops, the hint the model sees at the subject's place, and a caption.

usage: transform_data.py LISTS.json SD_FOLDER OUT.pt [--crops 6] [--preview sheet.jpg]
LISTS.json: {"train": [pictures without watermark], "sharp": [the sharp ones among them]}
SD_FOLDER:  stable-diffusion-2-1-base (unet, vae, text_encoder, tokenizer)
"""
import argparse, json, random, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter, ImageOps

ROOT = Path(__file__).parent.parent
TOOL = ROOT / "runs" / "transform" / "subject_mask"
SIZE = 512
WORDS = {  # what a caption can say; SigLIP 2 picks one of each group
    "face": ["calm little smile, big round open eyes", "laughing with mouth wide open, eyes closed", "crying, sad face", "angry frown", "surprised, mouth open, big round open eyes"],
    "pose": ["standing", "sitting", "lying down", "running", "arms crossed", "hands on belly", "on four legs", "close-up portrait", "seen from the side"],
    "wear": ["", "wearing clothes", "wearing glasses", "wearing a hat", "wearing a costume", "holding something"],
    "place": ["plain white background", "plain grey background", "outdoors in nature", "in a room", "in a city at night", "in a street", "underwater", "in the sky"],
}


def find_masks(files, folder, boxes=None):
    """The subject of every picture, as a grey picture of the same size. Needs macOS 14 or newer. boxes: for each picture None or (x0, y0, x1, y1) in parts of the picture, to keep only what is in there."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    if sys.platform != "darwin": raise SystemExit("Finding the subject needs a Mac with macOS 14 or newer.")
    source = ROOT / "scripts" / "subject_mask.swift"
    if not TOOL.exists() or TOOL.stat().st_mtime < source.stat().st_mtime: TOOL.parent.mkdir(parents=True, exist_ok=True); subprocess.run(["swiftc", "-O", str(source), "-o", str(TOOL)], check=True)
    out = [folder / (Path(f).stem + ".png") for f in files]; todo = [(f, m, b) for f, m, b in zip(files, out, boxes or [None] * len(out)) if not m.exists()]
    if todo: subprocess.run([str(TOOL)], input="".join(f"{Path(f).resolve()}\t{m.resolve()}" + ("\t" + ",".join(f"{v:.4f}" for v in b) if b else "") + "\n" for f, m, b in todo), text=True, capture_output=True, check=True)
    return out


def forms(im, mask, eyes=(), grow=0, r=None, smooth=.45, nose=None):
    """What the model sees: the subject in grey with its true forms (legs, ears, snout, folds), but without colour, fur and spots. Eyes to draw are marked in green.

    eyes: [(x, y, width)]. r: a random.Random adds made-up fur and spots first, so that the model learns to ignore them. nose: a box that keeps its small dark parts, the nostrils.
    """
    if grow: mask = mask.filter(ImageFilter.MaxFilter(2 * (grow // 2) + 1))
    x = np.asarray(im.convert("RGB")); m = np.asarray(mask, np.float32) / 255; inside = m > .5
    if inside.sum() < 50: return im, mask
    if r is not None and r.random() < .75:
        n = np.random.default_rng(r.randrange(1 << 30)); h, w = inside.shape; fur = n.standard_normal((h, w)).astype(np.float32); k = np.zeros((25, 25), np.float32); a = r.uniform(0, 3.14); d = np.array([np.cos(a), np.sin(a)]) * r.uniform(2, 11)
        cv2.line(k, tuple(int(v) for v in 12 - d), tuple(int(v) for v in 12 + d), 1.); fur = cv2.filter2D(fur, -1, k / k.sum()); fur *= r.uniform(0, .3) / max(fur.std(), 1e-6)
        if r.random() < .5: q = cv2.GaussianBlur(n.standard_normal((h, w)).astype(np.float32), (0, 0), r.uniform(6, 40)); fur += r.choice([-1, 1]) * r.uniform(.2, .7) * (q > np.quantile(q, r.uniform(.6, .9)))
        x = np.where(inside[..., None], np.clip(x * np.exp(fur)[..., None], 0, 255), x).astype(np.uint8)
    g = cv2.cvtColor(cv2.edgePreservingFilter(x, flags=1, sigma_s=30, sigma_r=smooth), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255; wide = float(inside.sum() ** .5) * .12; soft = lambda a: cv2.GaussianBlur(a, (0, 0), wide)
    g = np.log(g + .08) - .6 * np.log(soft(g * m) / np.maximum(soft(m), 1e-3) + .08); lo, hi = np.percentile(g[inside], [2, 98]); g = .25 + .6 * np.clip((g - lo) / max(hi - lo, .3), 0, 1)
    if nose is not None:
        x0, y0, x1, y1 = nose; d = x1 - x0; spot = np.zeros(g.shape, np.float32); cv2.ellipse(spot, (round((x0 + x1) / 2), round((y0 + y1) / 2)), (max(1, round(.5 * d)), max(1, round(.5 * (y1 - y0)))), 0, 0, 360, 1., -1); at = (spot > 0) & inside
        if at.sum() > 30: q = cv2.GaussianBlur(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32), (0, 0), max(.5, .02 * d)); lo, mid, hi = np.percentile(q[at], [2, 50, 98]); q = np.where(q < mid, .62 - .5 * (mid - q) / max(mid - lo, 45), .62 + .2 * (q - mid) / max(hi - mid, 45)); k = cv2.GaussianBlur(spot, (0, 0), max(1, .06 * d)); g = g * (1 - k) + np.clip(q, .1, .85) * k
    out = Image.fromarray((np.asarray(im, np.float32) * (1 - m[..., None]) + 255 * g[..., None] * m[..., None]).round().astype(np.uint8)); return paint_eyes(out, eyes), mask


def paint_eyes(im, eyes, k=4, smile=None, shine=False):
    """奶蛙's eyes: black, with a green ring. Drawn large and made smaller, for smooth edges. smile: (x, y, width). shine: round them with a dark rim and a small light."""
    if not len(eyes): return im
    big = im.resize((im.width * k, im.height * k), Image.BICUBIC); d = ImageDraw.Draw(big); dot = lambda x, y, q, c: d.ellipse([k * (x - q), k * (y - q), k * (x + q), k * (y + q)], fill=c)
    for x, y, w in eyes:
        if shine: dot(x, y, .5 * w, (96, 122, 62)); dot(x, y + .02 * w, .46 * w, (150, 192, 104)); dot(x, y, .34 * w, (70, 96, 48)); dot(x, y, .31 * w, (18, 20, 16)); dot(x - .11 * w, y - .13 * w, .065 * w, (235, 238, 230))
        else: dot(x, y, .5 * w, (142, 190, 98)); dot(x, y, .31 * w, (18, 20, 16))
    if smile: x, y, w = smile; d.arc([k * (x - w / 2), k * (y - .45 * w), k * (x + w / 2), k * y], 35, 145, fill=(60, 46, 26), width=max(k, round(k * .07 * w)))
    return big.resize(im.size, Image.LANCZOS)


def is_eye(im, x, y, w):
    """In a 奶蛙 picture: is this mark really on an open eye (a black pupil), and not on a closed eye, a mouth or a navel?"""
    q = max(2, w * .5); c = np.asarray(im.crop([int(x - q), int(y - q), int(x + q) + 1, int(y + q) + 1]).resize((48, 48)).convert("RGB")).astype(np.float32); top, low = c.max(2), c.min(2); black = (top < 95) & (top - low < 38)
    spot = cv2.connectedComponentsWithStats(black.astype(np.uint8))[2][1:]; return any(a > 110 and max(t, b) < 2.2 * min(t, b) and a > .5 * t * b and l > 0 and u > 0 and l + t < 48 and u + b < 48 for l, u, t, b, a in spot)


class Finder:
    """Finds eyes, heads and noses with Grounding DINO (700 MB, downloaded the first time)."""
    def __init__(self, dev="cpu"):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        name = "IDEA-Research/grounding-dino-tiny"; self.net, self.pro, self.dev = AutoModelForZeroShotObjectDetection.from_pretrained(name).to(dev).eval(), AutoProcessor.from_pretrained(name), dev

    @torch.no_grad()
    def __call__(self, im, text="an eye. a head. a nose."):
        q = self.pro(images=im, text=text, return_tensors="pt").to(self.dev); r = self.pro.post_process_grounded_object_detection(self.net(**q), q.input_ids, threshold=.2, text_threshold=.2, target_sizes=[im.size[::-1]])[0]
        return sorted(zip(r["text_labels"], r["scores"].tolist(), r["boxes"].tolist()), key=lambda e: -e[1])

    def eyes(self, im, mask, small=.19, large=.27, most=2):
        """[(x, y, width)], best first. small and large: the size of 奶蛙's eyes as a share of the head. The boxes of head and nose are kept in self.head and self.nose."""
        m = np.asarray(mask) > 127; got = self(im); heads = [b for w, _, b in got if w == "a head"]; out = []; noses = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for w, _, b in got if w == "a nose"]; full = float(m.sum()) ** .5
        if noses: got = sorted(((w, sc * (1 if min(np.hypot((b[0] + b[2]) / 2 - x, (b[1] + b[3]) / 2 - y) for x, y in noses) < .6 * full else .5), b) for w, sc, b in got), key=lambda e: -e[1])  # real eyes are near a nose
        self.head = heads[0] if heads else None
        self.nose = next((b for w, sc, b in sorted(got, key=lambda e: -e[1]) if w == "a nose" and sc > .35), None)
        best = lambda k: max((sc for w, sc, _ in got if w == k), default=0)
        if best("an eye") < .35 and best("a nose") < .3 and best("a head") < .45: self.head = None; return []  # nothing sure: the face is turned away or hidden
        side = min(heads[0][2] - heads[0][0], heads[0][3] - heads[0][1]) if heads else .4 * float(m.sum()) ** .5
        for w, sc, b in got:
            x, y, d = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2, max(b[2] - b[0], b[3] - b[1])
            if w != "an eye" or d > .5 * side or not m[min(int(y), m.shape[0] - 1), min(int(x), m.shape[1] - 1)]: continue
            size = float(np.clip(d, small * side, large * side))
            if out and (len(out) >= most or sc < .45 * out[0][3] or sc < .22 or any(not 1.1 * min(size, e[2]) < np.hypot(x - e[0], y - e[1]) < (5 if most == 2 else 99) * max(size, e[2]) for e in out)): continue
            out.append((x, y, size, sc))
        return [e[:3] for e in out]


def crop(r, im, mask, zoom=(1.05, 1.7), eyes=()):
    """A square around the subject. Goes beyond the picture only where the background is plain."""
    m = np.asarray(mask) > 127; ys, xs = np.where(m); box = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    s = int(max(box[2] - box[0], box[3] - box[1]) * r.uniform(*zoom)); w, h = im.size; e = np.asarray(im, np.float32); s = max(64, s)
    rim = np.concatenate([e[:4].reshape(-1, 3), e[:, :4].reshape(-1, 3), e[:, -4:].reshape(-1, 3)])
    if rim.std(0).max() > 9 or m[:, :3].any() or m[:, -3:].any() or m[:3].any() or m[-3:].any(): s = min(s, w, h)  # only plain backgrounds may be continued
    pos = lambda a, b, n: (n - s) // 2 if s >= n else min(max(int((a + b) / 2 - s / 2 + r.uniform(-.12, .12) * s), 0), n - s)
    x, y = pos(box[0], box[2], w), pos(box[1], box[3], h); p = max(0, -x, -y, x + s - w, y + s - h)
    if p:
        im = Image.fromarray(np.pad(np.asarray(im), ((p, p), (p, p), (0, 0)), mode="edge")); mask = Image.fromarray(np.pad(np.asarray(mask), p)); x += p; y += p
    return [k.crop((x, y, x + s, y + s)).resize((SIZE, SIZE), Image.LANCZOS) for k in (im, mask)] + [[((a + p - x) * SIZE / s, (b + p - y) * SIZE / s, w * SIZE / s) for a, b, w in eyes]]


def yellow(im, mask):
    a = np.asarray(im.convert("HSV").resize((128, 128))); m = np.asarray(mask.resize((128, 128))) > 127
    return float(((a[..., 0] > 18) & (a[..., 0] < 50) & (a[..., 1] > 50))[m].mean()) if m.any() else 0.


@torch.no_grad()
def captions(pictures, named, sharp, dev):
    from transformers import AutoModel, AutoProcessor
    name = "google/siglip2-base-patch16-224"; net, pro = AutoModel.from_pretrained(name, local_files_only=True).to(dev).eval(), AutoProcessor.from_pretrained(name, local_files_only=True)
    feats = lambda o: torch.nn.functional.normalize(o if torch.is_tensor(o) else o.pooler_output, dim=-1).cpu()
    text = {k: feats(net.get_text_features(**pro(text=[f"a yellow cartoon character{', ' + w}".rstrip(", ") if w else "a yellow cartoon character" for w in v], padding="max_length", max_length=64, return_tensors="pt").to(dev))) for k, v in WORDS.items()}
    out = []
    for i in range(0, len(pictures), 16):
        x = feats(net.get_image_features(**pro(images=[Image.open(f) for f in pictures[i:i + 16]], return_tensors="pt").to(dev)))
        for j, f in enumerate(x):
            pick = {k: WORDS[k][int((t @ f + torch.tensor([.02 if not w and k == "wear" else 0. for w in WORDS[k]])).argmax())] for k, t in text.items()}
            if named[i + j]: pick["kind"], pick["face"], pick["pose"] = named[i + j]
            out.append(", ".join(p for p in [f"naiwa {pick.get('kind', '')}".strip(), pick["face"], pick["pose"], pick["wear"], pick["place"], "sharp 3D render" if sharp[i + j] else "blurry picture"] if p))
    return out


def encode_words(sd, says):
    from transformers import CLIPTextModel, CLIPTokenizer
    tok, text = CLIPTokenizer.from_pretrained(f"{sd}/tokenizer"), CLIPTextModel.from_pretrained(f"{sd}/text_encoder", variant="fp16", torch_dtype=torch.float32)
    with torch.no_grad(): return torch.stack([text(tok(s, max_length=77, padding="max_length", truncation=True, return_tensors="pt").input_ids)[0][0].half() for s in says])


def small_mask(m): return torch.from_numpy(np.array(m.resize((SIZE // 8, SIZE // 8), Image.BOX))).float()[None].half() / 255


def main():
    p = argparse.ArgumentParser(); p.add_argument("lists"); p.add_argument("sd"); p.add_argument("out"); p.add_argument("--crops", type=int, default=6); p.add_argument("--preview"); a = p.parse_args()
    from restore import Restore, to_image, to_tensor
    from transform_nets import load_vae
    dev = "mps" if torch.backends.mps.is_available() else "cuda"; L = json.load(open(a.lists)); files = L["train"]; r = random.Random(0); masks = find_masks(files, ROOT / "runs/transform/masks"); keep = []
    titles = json.load(open(ROOT / "data/site_collections.json")); kinds = json.load(open(ROOT / "data/transform_kinds.json")); marks = json.load(open(ROOT / "data/transform_marks.json")); seen = {Path(f).name for f in files}; new = {n for n in kinds if n not in seen}
    files = files + [str(ROOT / "review/naiwa_pictures" / n) for n in kinds if n in new]; masks = find_masks(files, ROOT / "runs/transform/masks")
    from ultralytics import YOLO
    look = YOLO(ROOT / "model/naiwa.pt")
    skip = {k for k, v in titles.items() if {"像素手绘", "短发女孩", "百变皮肤"} & set(v[0])}; rest = Restore(detail=None)
    store = ROOT / "runs/transform/big"; store.mkdir(exist_ok=True)  # the pictures wait on disk, not in memory
    for f, m in zip(files, masks):
        if not m.exists() or Path(f).name in skip: continue
        if marks.get(Path(f).name, []) is None: continue  # looked at, and not a good example
        big = store / (Path(f).stem + ".jpg"); im, mask = ImageOps.exif_transpose(Image.open(f)).convert("RGB"), Image.open(m).convert("L")
        im.thumbnail((1100, 1100), Image.LANCZOS); mask = mask.resize(im.size); share = (np.asarray(mask) > 127).mean()
        named = Path(f).name in kinds
        if not named and (share < .06 or share > .93 or yellow(im, mask) < .45): continue
        if not big.exists():
            if Path(f).name in new: im = to_image(rest.erase(to_tensor(im).to(dev))[0].cpu().float())
            if min(im.size) < 420:  # enlarge small pictures with the restore model
                im.thumbnail((420, 420), Image.LANCZOS)
                with torch.no_grad(): im = to_image(rest.upscaler(to_tensor(im).to(dev)).cpu().float())
                im.thumbnail((1100, 1100), Image.LANCZOS); torch.mps.empty_cache()
            im.save(big, quality=96)
        if not named and max(look(str(big), verbose=False, conf=.05)[0].boxes.conf.tolist(), default=0) < .6: continue
        keep.append((f, big, m))
        if len(keep) % 100 == 0: print(len(keep), flush=True)
    del rest; torch.mps.empty_cache(); print(len(keep), "of", len(files), "pictures kept", flush=True); sharp = set(L.get("sharp", []))
    says = captions([k[1] for k in keep], [kinds.get(Path(k[0]).name) for k in keep], [k[0] in sharp for k in keep], dev)
    seen = [marks.get(Path(k[0]).name) or [] for k in keep]; says = [", ".join([t.split(", ")[0], *k, *t.split(", ")[1:]]) for t, k in zip(says, seen)]; torch.mps.empty_cache()
    find, eyes = Finder(dev), []
    for _, big, m in keep:
        im = Image.open(big).convert("RGB"); w = im.width; im.thumbnail((640, 640)); eyes.append([[v * w / im.width for v in e] for e in find.eyes(im, Image.open(m).convert("L").resize(im.size), .06, .4, 8) if is_eye(im, *e)])
    del find; torch.mps.empty_cache(); print(sum(map(len, eyes)), "eyes", flush=True)
    words = encode_words(a.sd, ["", *says]); vae = load_vae(a.sd, dev); z, c, ms, which, sheet = [], [], [], [], []; to = lambda im: to_tensor(im).to(dev) * 2 - 1
    for i, (f, big, m) in enumerate(keep):
        im = Image.open(big).convert("RGB"); mask = Image.open(m).convert("L").resize(im.size, Image.BICUBIC)
        named = Path(f).name in kinds
        for j in range(a.crops * (3 if named else 1)):
            x, m, e = crop(r, im, mask, (1.02, 1.25) if named and Path(f).name.startswith("local_00") else (1.05, 1.7), eyes[i])
            if r.random() < .5 and "letter" not in says[i] and "number" not in says[i]: x, m, e = ImageOps.mirror(x), ImageOps.mirror(m), [(SIZE - a, *q) for a, *q in e]
            h, m = forms(x, m, [(a, b, w * r.uniform(.9, 1.15)) for a, b, w in e], r.choice([4, 6, 8, 12]), r)
            with torch.no_grad(), torch.autocast(dev, dtype=torch.bfloat16): both = vae.to_latent(torch.cat([to(x), to(h)])).cpu().half()
            z.append(both[0]); c.append(both[1]); ms.append(small_mask(m)); which.append(i + 1)
            if j == 0 and (named or i % 25 == 0) and len(sheet) < 60: sheet.append((x, h, says[i]))
        if i % 100 == 0: print(i, says[i], flush=True)
    torch.save({"z": torch.stack(z), "c": torch.stack(c), "m": torch.stack(ms), "which": torch.tensor(which), "words": words, "says": says, "files": [k[0] for k in keep]}, a.out)
    if a.preview:
        W = Image.new("RGB", (12 * 130, 10 * 130))
        for i, (x, h, _) in enumerate(sheet): W.paste(x.resize((130, 130)), (i % 12 * 130, i // 12 * 260)); W.paste(h.resize((130, 130)), (i % 12 * 130, i // 12 * 260 + 130))
        W.save(a.preview)


if __name__ == "__main__": main()
