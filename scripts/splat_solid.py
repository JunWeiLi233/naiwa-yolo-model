"""For splat.py: turns a drawing into a photo of a solid figure and completes a figure that the picture cuts off.

A drawing would become a flat card in 3D, and a cut figure would stay cut. FLUX.2 klein 4B, an open network that changes pictures, repairs both.
It needs other Python packages than the rest, so it has its own folder of them and runs as its own program.
"""
import hashlib, json, shutil, subprocess, sys, tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

HOME = Path(__file__).resolve().parent.parent / "model" / "splat" / "edit"; PACKAGE = "mflux==0.25.0"
PLACE = ("mflux-community/flux2-klein-4b-mflux-q4", "794cd159538149ad9830848508c31f0ea7088e58")  # on huggingface.co, and its fixed version
FILES = {  # name: sha256 of the large ones
    "README.md": None, "tokenizer/tokenizer_config.json": None, "tokenizer/chat_template.jinja": None, "transformer/model.safetensors.index.json": None, "text_encoder/model.safetensors.index.json": None, "vae/model.safetensors.index.json": None,
    "tokenizer/tokenizer.json": "be75606093db2094d7cd20f3c2f385c212750648bd6ea4fb2bf507a6a4c55506",
    "transformer/0.safetensors": "36796395e3946496f3e118f26fe22594b1d7d871342a59dd7824349d91c08266", "transformer/1.safetensors": "9730ae148ca4f5ffc62860748b849a70987f0b7301588248bd98a2af9bc15070",
    "text_encoder/0.safetensors": "e59ed2b6825cb8ae3d0ba1e8a43575a565d465ce4518b7d79d28020b19b639cd", "text_encoder/1.safetensors": "edbdea3187bc4a0ad0e1ecb7152da8e6b344669413d9e45be5e7a2244f398ee3",
    "vae/0.safetensors": "688ae0c3d2e93573ce8a6d3561d793cf6de5a4207b2e128cad6cd0d71e43b10f"}
GREY = (128, 130, 133)  # behind the figure. A coloured background throws its colour on it, and light grey looks like a pale belly or teeth
BODY = Path(__file__).resolve().parent.parent / "model" / "splat_body.png"  # a whole 奶蛙. The network does not know him: without this example, it adds the legs, arms and feet of any toy. The arms are left out, or it would copy them next to those of the picture
END = "Smooth matte surfaces, soft even studio light, plain medium grey background."
CLEAN = "Turn the character in image 1 into a solid 3D vinyl toy that is an exact copy of it. Both arms, both hands and every finger stay exactly where they are in image 1, with the same gesture, in front of the body. The face, the hair, the clothes and all the colors stay exactly the same. The furniture, the other characters and the things around it are removed. {}" + END  # it names only what every figure has: a word such as "eyes" puts an eye even into an open mouth
LEGS = {True: "The picture cuts the body off: add the rest of the belly, two short legs and two feet below. ", False: "The whole body is visible, with two legs and two feet. "}
BLURRY = "Image 1 is blurry, the toy shows the same face and the same hands in sharp detail. "
NAIWA = "Image 1 shows a part of a solid 3D vinyl toy, the character of image 2. Complete it: the parts that are missing in image 1 are built like the body in image 2, with the same wide pear shape without shoulders, the same big soft cream-colored belly, the same short thick legs with thin ankles and the same flat feet with toes. The whole toy has two arms and two legs. The part that image 1 shows stays exactly as it is, with its face, its arms, its hands and its colors. " + END
STAND = NAIWA.replace("The whole toy has two arms and two legs.", "It stands on two legs.").replace(", with its face, its arms, its hands and its colors", ", with its face and its colors")  # both arms are there already
JOIN = "Image 1 shows a solid 3D vinyl toy. The same toy again in a clean studio photo: its surface is smooth and even, with one continuous skin color from the chest over the round belly down to the legs. The pose, the outline, the face and every part of the toy are exactly the same as in image 1. " + END  # without the word "arms": it would add some
SMALL, CUT, LOW, SAME, LIKE, POSE = 256, .3, .21, .7, .7, .045  # a subject with fewer pixels than this is blurry; from how much of its width on the edge of the picture a subject counts as cut off, and at the bottom, where legs are narrow; how well the outline and what is inside of it must stay the same, and how much of the outline may go


def packages(): return (HOME / "env" / "ready").exists() and (HOME / "env" / "bin" / "python").exists()  # the mark is made last, so a half-finished folder does not count


def ready(): return packages() and all((HOME / f).exists() for f in FILES)


def get():
    """Downloads the network (4.6 GB) and puts its Python packages (1.4 GB) into their own folder."""
    from huggingface_hub import hf_hub_download
    for f, sha in FILES.items():
        if (HOME / f).exists(): print(f"{f} is already there"); continue
        print(f"{f}, from huggingface.co/{PLACE[0]}", flush=True); part = Path(hf_hub_download(PLACE[0], f, revision=PLACE[1], local_dir=HOME / ".part"))
        if sha:
            seen = hashlib.sha256()
            with open(part, "rb") as b:
                while block := b.read(1 << 22): seen.update(block)
            if seen.hexdigest() != sha: part.unlink(); raise SystemExit(f"{f} came out wrong. Please try again.")
        (HOME / f).parent.mkdir(parents=True, exist_ok=True); shutil.move(part, HOME / f)
    shutil.rmtree(HOME / ".part", ignore_errors=True); env = HOME / "env"
    if not packages():
        print(f"{PACKAGE}, from pypi.org", flush=True)
        try: subprocess.run([sys.executable, "-m", "venv", "--clear", str(env)], check=True); subprocess.run([str(env / "bin" / "python"), "-m", "pip", "install", "--disable-pip-version-check", PACKAGE], check=True)
        except subprocess.CalledProcessError: raise SystemExit("The packages could not be installed. Please run the same command again.")
        (env / "ready").touch()
    print(f"Everything is in {HOME}")


def box(a): y, x = np.where(a); return x.min(), y.min(), x.max() + 1, y.max() + 1


def cut(rgba):
    """At which sides the picture cuts the subject off, and how wide the cut is there: where much of its width lies on the edge. Feet that just reach the edge cover less. Legs are narrow, but where they are cut, they are as wide on the edge as a little above it."""
    a = np.asarray(rgba)[..., 3] > 127; k = max(2, round(.006 * max(a.shape))); x0, y0, x1, y1 = box(a); wide, high = x1 - x0, y1 - y0; low = a[-k:].any(0).sum(); legs = low > .12 * wide and low > .9 * a[max(0, len(a) - k - round(.05 * high))].sum()
    return {s: float(v) for s, v, least in (("bottom", max(low / wide, straight(a)), .12 if legs else LOW), ("top", a[:k].any(0).sum() / wide, CUT), ("left", a[:, :k].any(1).sum() / high, CUT), ("right", a[:, -k:].any(1).sum() / high, CUT)) if v > least}


def straight(a):
    """How wide the subject ends in a straight line at the bottom, or 0. Such a line is a cut too, when the photo stands in a frame or somebody stands behind a table: there it is as wide as a little above it. Something that stands or sits on the ground gets narrower at the bottom, or has a gap."""
    x0, y0, x1, y1 = box(a); a = a[y0:y1, x0:x1]; h, w = a.shape; longest = lambda v: max((len(k) for k in "".join("x" if q else " " for q in v).split()), default=0); line = longest(h - 1 - np.argmax(a[::-1], 0) >= h - 1 - max(2, .018 * h)); return line / w if line > .6 * w and line > .9 * longest(a[round(.94 * h)]) else 0


def headless(rgba, sides, size=400):
    """Is the head outside the picture? Then the top is cut off, and in the upper part of the figure nothing is dark: neither eyes nor a mouth. The editor would invent a head that is not a 奶蛙."""
    if "top" not in sides: return False
    from scipy.ndimage import binary_erosion, label, uniform_filter
    from splat_fit import lab
    im = rgba.crop(box(np.asarray(rgba)[..., 3] > 127)); k = size / max(im.size); a = np.asarray(im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)) / 255; m = binary_erosion(np.pad(a[..., 3] > .9, ((20, 0), (0, 0)), mode="edge"), iterations=6)[20:]; m[int(.6 * len(m)):] = False
    light = lab(a[..., :3].reshape(-1, 3))[:, 0].reshape(m.shape); around = uniform_filter(light * m, 41) / (uniform_filter(m * 1., 41) + 1e-6); parts, _ = label((light < .62 * around) & m); return bool(np.bincount(parts.ravel())[1:].max(initial=0) < 150)


def canvas(rgba, sides, area=.65e6):
    """The subject on grey, with room where it is cut off and for legs that something hides. Returns the picture and where the subject is, see-through around it."""
    im = rgba.crop(box(np.asarray(rgba)[..., 3] > 127)); w, h = im.size; edge = .09 * max(w, h); more = lambda s, size, much: max(edge, much * size) if s in sides else edge; part = lambda s: min(1, sides.get(s, 0) / .8) ** 2  # a round side that is nearly complete needs little room: in more of it, the network invents other things
    l, r, t, b = more("left", w, .4 * part("left")), more("right", w, .4 * part("right")), more("top", h, .35 * part("top")), h * (.75 if sides.get("bottom", 0) > CUT else .4 if "bottom" in sides else .3)  # below there is mostly half of a body missing, or only the feet
    W, H = w + l + r, h + t + b
    if W < .7 * H: l += (.7 * H - W) / 2; W = .7 * H
    if H < .7 * W: t += (.7 * W - H) / 2; H = .7 * W
    k = (area / W / H) ** .5; size = tuple(max(256, round(v * k / 32) * 32) for v in (W, H)); at = Image.new("RGBA", size); at.paste(im.resize((round(w * k), round(h * k)), Image.LANCZOS), (round(l * k), round(t * k))); return Image.alpha_composite(Image.new("RGBA", size, GREY), at).convert("RGB"), at


def small(rgba):
    """Is the subject so small that its details cannot be seen?"""
    x0, y0, x1, y1 = box(np.asarray(rgba)[..., 3] > 127); return bool(max(x1 - x0, y1 - y0) < SMALL)


def paint(jobs):
    """Runs the network once for all jobs: [dict(images, words, seed, out, size, and hold: a picture whose visible part stays as it is in the first image)]."""
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
        json.dump(jobs, f); f.flush(); r = subprocess.run([str(HOME / "env" / "bin" / "python"), __file__, f.name], capture_output=True, text=True)
        if r.returncode < 0: raise RuntimeError("the system stopped the editor, probably because the memory was full. Close other programs and try again")
        if r.returncode: raise RuntimeError("the editor stopped: " + ([v for v in r.stderr.strip().splitlines() if "Error" in v] or r.stderr.strip().splitlines() or ["?"])[-1])


def from_lab(c):
    """Back from splat_fit.lab to colours from 0 to 1."""
    y = (c[..., 0] + 16) / 116; f = np.stack([y + c[..., 1] / 500, y, y - c[..., 2] / 200], -1); x = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * [.9505, 1, 1.089]
    r = (x @ np.array([[3.2406, -.9689, .0557], [-1.5372, 1.8758, -.2040], [-.4986, .0415, 1.0570]])).clip(0, 1); return np.where(r > .0031308, 1.055 * r ** (1 / 2.4) - .055, 12.92 * r)


def lay(first, made, sides, less=4):
    """The first subject moved so that it lies on the made one, because the network makes it a little smaller or moves it. Returns it and how well the outlines agree: how much of the smaller one lies in the other. A chair that is gone or a leg that is new does not count against it."""
    w, h = first.size; x0, y0, x1, y1 = box(np.asarray(first)[..., 3] > 127); mid = ((x0 + x1) / 2, (y0 + y1) / 2); known = np.full((h, w), 255, "uint8")  # nothing is known beyond the sides that are cut off
    if "bottom" in sides: known[y1 - 2:] = 0
    if "top" in sides: known[:y0 + 2] = 0
    if "right" in sides: known[:, x1 - 2:] = 0
    if "left" in sides: known[:, :x0 + 2] = 0
    tiny = lambda i: i.resize((w // less, h // less), Image.BOX); light = lambda i: Image.merge("LA", (tiny(i).convert("L"), tiny(i).getchannel("A"))); a, b, known = light(first), light(made), tiny(Image.fromarray(known)); B = np.asarray(b) / 255; b_, B = B[..., 0], B[..., 1]; best = (-9,)
    def move(im, k, dx, dy, less=1, how=Image.BILINEAR): x, y = mid[0] / less, mid[1] / less; return im.transform(im.size, Image.AFFINE, (1 / k, 0, x - (x + dx / less) / k, 0, 1 / k, y - (y + dy / less) / k), how)
    at, step = (1., 0., 0.), (.04, w * .03, h * .03)
    for _ in range(6):  # nearer and nearer
        for n in np.ndindex(5, 5, 5):
            p = tuple(v + (q - 2) * s for v, q, s in zip(at, n, step)); A, K = np.asarray(move(a, *p, less)) / 255, np.asarray(move(known, *p, less)) / 255; a_, A = A[..., 0], A[..., 1]; both = np.minimum(A, B) * K; much = both.sum() + 1e-6; dark = (a_ - b_) * both; off = np.abs(dark - dark.sum() / much * both).sum() / much  # the dark places, such as the mouth, have to meet
            good = much / max((np.maximum(A, B) * K).sum(), 1e-6) - 2 * off
            if good > best[0]: best = (good, p, float(much / max(min((A * K).sum(), (B * K).sum()), 1e-6)))
        at = best[1]; step = tuple(v / 2 for v in step)
    return move(first, *at, how=Image.BICUBIC), best[2]


def alike(first, made, size=320):
    """Does every place inside the figure still show the same (up to 1)? The outline does not tell when a hand in front of the body is gone. It compares the pattern of light and dark around each place, which may move a little. first: as lay() returns it."""
    from scipy.ndimage import gaussian_filter as soft, uniform_filter as mean
    k = size / max(made.size); (a, A), (b, B) = ((lambda v: (v[..., :3] @ [.3, .59, .11], (v[..., 3] > .9) * 1.))(np.asarray(i.resize((round(i.width * k), round(i.height * k)), Image.LANCZOS)) / 255) for i in (first, made)); x0, y0, x1, y1 = box(A > 0); tall = max(x1 - x0, y1 - y0); w = 2 * int(.035 * tall) + 1; far = int(.035 * tall); step = max(1, far // 3)
    def pattern(x, m): blur = lambda x, s: soft(x * m, s * tall) / (soft(m, s * tall) + 1e-6); return (blur(x, .012) - blur(blur(x, .012), .05)) * A
    pa = pattern(a, A); most = np.full(a.shape, -1.); size_a = mean(pa ** 2, w).clip(0) + 2e-5
    for dy in range(-far, far + 1, step):
        for dx in range(-far, far + 1, step): pb = pattern(np.roll(b, (dy, dx), (0, 1)), np.roll(B, (dy, dx), (0, 1))); most = np.maximum(most, mean(pa * pb, w) / np.sqrt(size_a * (mean(pb ** 2, w).clip(0) + 2e-5)))
    shows = A * (size_a > 4e-4 * mean(A, w)); return float((most * shows).sum() / max(shows.sum(), 1))


def only(first, made):
    """Without the things that the network invented beside the figure: parts that touch neither the figure nor its place in the first picture."""
    from scipy.ndimage import label
    a = np.asarray(made).copy(); parts, n = label(a[..., 3] > 60); hit = np.bincount(parts.ravel(), np.asarray(first)[..., 3].ravel() > 127, n + 1) / np.bincount(parts.ravel(), minlength=n + 1).clip(1); a[(parts > 0) & (hit[parts] < .15)] = 0; return Image.fromarray(a, "RGBA")


def lost(first, made):
    """How far the edited figure falls short of the first outline somewhere, against its height: a behind that sticks out, bent knees or a raised arm are gone then. Up to .02 is normal."""
    from scipy.ndimage import distance_transform_edt
    a, b = (np.asarray(i)[..., 3] > 127 for i in (first, made)); y0, y1 = box(b)[1::2]; gone = distance_transform_edt(~b)[a & ~b]; much = max(1, int(.002 * a.sum())); return float(np.sort(gone)[-much]) / (y1 - y0) if len(gone) >= much else 0.


def grown(first, made, sides):
    """Does what was added at the left, right or top belong to the figure? Where the outline already goes down towards the cut, it has to go on like that. When it goes up again, the network put something else there."""
    a, b = (np.asarray(i)[..., 3] > 127 for i in (first, made)); b = b.copy(); b[box(a)[3] - 2 if "bottom" in sides else len(b):] = False  # an arm may hang down below the picture
    for s, turn in (("right", 0), ("top", 3), ("left", 2)):  # turned so that the cut is on the right
        if s not in sides: continue
        one, two = np.rot90(a, turn), np.rot90(b, turn); x = box(one)[2]; two = two[:, :box(two)[2]]; near = max(4, round(.06 * (box(one)[3] - box(one)[1])))
        if x >= two.shape[1] - 2: continue
        tall = two[:, x - 3:].sum(0)
        if (tall - np.minimum.accumulate(tall)).max() > .12 * tall[0]: return False  # lower and then higher again
        for v, w in ((one, two), (one[::-1], two[::-1])):  # the upper edge, and the lower one
            top = lambda m: np.where(m.any(0), m.argmax(0), len(m)); before, at = top(v[:, max(0, x - 2 * near):x - near]).mean(), top(v[:, x - 5:x - 1]).mean()
            if at - before > .15 * near and at - top(w[:, x:]).min() > near: return False
    return True


def recolour(first, made, sides, kinds=8):
    """The made picture in the colours of the first one: the network makes orange yellow and yellow paler. Light and shadow stay as they were made. Returns it, how well the outlines agree (0..1), and how far apart the colours are in the end."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter, label
    from splat_fit import lab
    im, fit = lay(first, made, sides); made = only(im, made); right = grown(im, made, sides); a, b = (np.asarray(i).astype(float) / 255 for i in (im, made)); look = lambda x: lab(x.reshape(-1, 3)).reshape(x.shape); inside = b[..., 3] > .9; both = (a[..., 3] > .9) & inside; la, lb = look(a[..., :3]), look(b[..., :3]); W = np.array([.2, 1, 1]); r = np.random.default_rng(0); whole = inside.sum()
    if both.sum() < 500 or not right: return made, 0., 99.
    p = lb[inside]; p = p[r.choice(len(p), min(6000, len(p)), replace=False)] * W; mid = p[:1]
    while len(mid) < kinds: mid = np.concatenate([mid, p[[((p[:, None] - mid[None]) ** 2).sum(-1).min(1).argmax()]]])  # far apart at first, so that small coloured parts such as the eyes count
    for _ in range(25): q = ((p[:, None] - mid[None]) ** 2).sum(-1).argmin(1); mid = np.stack([p[q == j].mean(0) if (q == j).any() else mid[j] for j in range(kinds)])
    d = ((lb[..., None, :] * W - mid) ** 2).sum(-1); soft = np.exp(-(d - d.min(-1, keepdims=True)) / (2 * 5 ** 2)); soft /= soft.sum(-1, keepdims=True); near = d.argmin(-1); diff = la - lb; out = lb.copy(); body = np.bincount(near[inside], minlength=kinds).argmax()
    def change(own, least):  # what an area changes by: only when most of it says the same. Where a hand moved a little, it shows something else in the first picture, and then it stays as it was made
        if own.sum() < least: return None
        m = np.median(diff[own], 0); return m if (np.abs(diff[own] - m)[:, 1:].max(1) < 14).mean() > .6 and (np.abs(m) < [25, 40, 40]).all() else None
    step = {j: change(both & (near == j), max(60, 1e-3 * whole)) for j in range(kinds)}
    for j in range(kinds):
        if step[j] is None: step[j] = step[body] if step[body] is not None and np.linalg.norm((mid[j] - mid[body])[1:]) < 25 else np.zeros(3)  # another shade of the skin goes with the skin
        parts, n = label((near == j) & inside, np.ones((3, 3))); table = np.tile(step[j], (n + 1, 1))
        for q in np.flatnonzero(np.bincount(parts.ravel(), minlength=n + 1) > .03 * whole) if j != body else ():
            if not q: continue
            one = parts == q; own = change(both & one, 100); c = np.median(lb[one], 0)
            if c[0] < 60 or np.hypot(*c[1:]) > 25: continue
            if own is not None: table[q] = own
            elif (both & one).sum() < .05 * one.sum(): table[q] = .7 * (np.array([c[0], 5, 19]) - c)  # a pale belly that the picture does not show is cream, and does not get the colour of the teeth
        by = table[parts][tuple(distance_transform_edt(parts == 0, return_distances=False, return_indices=True))] if n else np.broadcast_to(step[j], lb.shape); out += soft[..., j:j + 1] * np.stack([gaussian_filter(by[..., c], 3) for c in range(3)], -1) * [.6, 1, 1]
    return Image.fromarray((np.concatenate([from_lab(out).clip(0, 1), b[..., 3:]], -1) * 255).round().astype("uint8"), "RGBA"), fit, float((np.abs(la - out) * [.5, 1, 1])[both].mean())


def holding(im, at, sides, air=0):
    """The part of im that the first picture shows, without what is close to where it was cut off. Then the same with the grey beside it, where nothing may grow: both stay as they are. at: the first picture, where it lies on im. air: how much of its height above the cut the grey under it is free, for a leg that starts there."""
    from scipy.ndimage import binary_dilation
    a = np.asarray(im).copy(); size = max(im.size); first = np.asarray(at)[..., 3] > 127; x0, y0, x1, y1 = box(first); known = np.ones_like(first); back = round(.027 * size)
    if "bottom" in sides: known[y1 - back:] = False
    if "top" in sides: known[:y0 + back] = False
    if "right" in sides: known[:, x1 - back:] = False
    if "left" in sides: known[:, :x0 + back] = False
    free = known & ~binary_dilation(first | (a[..., 3] > 40), iterations=round(.02 * size)); free[round(y1 - air * (y1 - y0)):, round(x0 + .15 * (x1 - x0)):round(x1 - .05 * (x1 - x0))] &= not air; part, both = a, a.copy(); part[..., 3] = np.where(first & (a[..., 3] > 240) & known, a[..., 3], 0); both[..., 3] = np.where(free, 255, part[..., 3]); return Image.fromarray(part, "RGBA"), Image.fromarray(both, "RGBA"), free


def on_grey(im): return Image.alpha_composite(Image.new("RGBA", im.size, GREY), im).convert("RGB")


def limbs(im, low, high):
    """How many things stand side by side between these two heights (0 is the top of the figure), on average over the rows. Legs or arms that hang down next to the body count, arms in front of it do not."""
    from scipy.ndimage import label
    a = np.asarray(im)[..., 3] > 127; x0, y0, x1, y1 = box(a); at = lambda v: round(y0 + v * (y1 - y0)); return float(np.mean([(np.bincount(label(row)[0])[1:] > .03 * (x1 - x0)).sum() for row in a[at(low):at(high)]]))


def yellow(p): turn = np.arctan2(p[..., 2], p[..., 1]); return (turn > .8) & (turn < 1.95) & (np.hypot(p[..., 1], p[..., 2]) > 10)


def dressed(part, high=.05):
    """Whether it wears clothes where the picture cuts it off: they go on below, so there it must not get a bare body."""
    from splat_fit import lab
    a = np.asarray(part); m = a[..., 3] > 127; y0, y1 = box(m)[1::2]; look = lambda k: lab(a[k][m[k]][:, :3] / 255.); low, top = look(slice(y1 - max(3, round(high * (y1 - y0))), y1 - 1)), look(slice(y0, y0 + round(.6 * (y1 - y0)))); own = yellow(low)
    if yellow(top).mean() < .15:  # a green, blue or white one
        _, i, n = np.unique((top // [20, 8, 8]).astype(int), axis=0, return_inverse=True, return_counts=True); most = np.median(top[i.ravel() == n.argmax()], 0); own = (np.linalg.norm((low - most)[:, 1:], axis=1) < 15) & (np.abs(low[:, 0] - most[0]) < 40) | (low[:, 0] > 65) & (np.hypot(low[:, 1], low[:, 2]) < 20)
    return float((~own).mean()) > .12


def under(first, part, far=.24):
    """The part that stays, on the lower body of the real 奶蛙, in the colours and as wide as in the first pass. Just below the part, the outline goes on from the first pass and becomes that of the real one slowly: a step looks like the end of a sleeve, and the network puts a hand there."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    a = np.asarray(first)[..., 3] > 127; x0, y0, x1, y1 = box(a); low = box(np.asarray(part)[..., 3] > 127)[3]; tall = y1 - y0; body = Image.open(BODY); body = matching(first, body.crop(box(np.asarray(body)[..., 3] > 127))); wide = (np.asarray(body)[..., 3] > 127).sum(1).max()
    ends = lambda y0, y1: [float(np.median(v)) for v in zip(*[(q[0], q[-1]) for q in map(np.flatnonzero, a[y0:y1]) if len(q)])]; l, r = ends(low + round(.02 * tall), low + round(.07 * tall)) or ends(low - 4, low); L, R = ends(low + 4, round(y1 - .22 * tall)) or (l, r)  # the body does not get narrower below the picture, because the belly and the hips are the widest part of him
    if r - l > R - L: L, R = l, r
    high = float(np.clip((R - L) / wide, .85 * tall / body.height, 1.15 * tall / body.height)); body = body.resize((round(body.width * float(np.clip((R - L) / wide, .85 * high, 1.25 * high))), round(body.height * high)), Image.LANCZOS); l, r = L, R
    f = np.asarray(first).astype(float); s = .03 * tall; w = f[..., 3:] / 255; soft = np.stack([gaussian_filter(f[..., c] * w[..., 0], s) for c in range(3)], -1) / np.maximum(gaussian_filter(w[..., 0], s), 1e-3)[..., None]; k = np.maximum(np.clip((np.arange(len(f)) - low) / s, 0, 1)[:, None], np.clip(distance_transform_edt(np.asarray(part)[..., 3] < 127) / s - 1, 0, 1))[..., None]; f[..., :3] = f[..., :3] * (1 - k) + soft * k  # only its colours go on: a 奶蛙 has no navel
    o = Image.new("RGBA", first.size); o.paste(body, (round((l + r) / 2 - body.width / 2), y1 - body.height)); o = np.array(o).astype(float); o[:low] = f[:low]; x = np.arange(o.shape[1]); end = round(low + far * tall)
    apart = (np.diff(np.flatnonzero(a[low])) > .02 * tall).any()  # the picture shows the legs already
    l0, r0 = ends(low - round(.02 * tall), low + 1) or (l, r)
    for y in range(low, min(end, len(o))):
        own, was = np.flatnonzero(o[y, :, 3] > 127), np.flatnonzero(a[y])
        if len(own) < 4 or len(was) < 4: continue
        if not apart: was = np.array([min(was[0], l0), max(was[-1], r0)])  # no waist between the belly and the hips
        t = (y - low) / (end - low); t = t * t * (3 - 2 * t); l, r = own[0] - .5, own[-1] + .5; L, R = (1 - t) * was[0] + t * l, (1 - t) * was[-1] + t * r; o[y] = np.stack([np.interp(l + (x - L) * (r - l) / (R - L), x, o[y, :, c], 0, 0) for c in range(4)], -1)
        for q in np.flatnonzero(np.diff(was) > max(.02 * tall, 1.6 * np.diff(own).max())) if apart else (): o[y, was[q] + 1:was[q + 1], 3] = 0  # its legs are apart here, while those of the real one may not be yet
    end = min(round(low + .16 * tall), len(o)); t = np.clip((np.arange(low, end) - low) / max(end - low, 1), 0, 1)[:, None, None]; t = t * t * (3 - 2 * t); here = np.minimum(f[low:end, :, 3:], o[low:end, :, 3:]) / 255; from splat_fit import lab  # the first pass is the bridge between the two
    L = lambda v: lab(v.reshape(-1, 3) / 255).reshape(v.shape); A, B = L(f[low:end, :, :3]), L(o[low:end, :, :3]); both = here[..., 0] > .9; off = np.median((A - B)[both], 0) if both.sum() > 200 else np.zeros(3); all_ = L(o[low:, :, :3]); skin = np.exp(-(((all_ - np.median(B[both], 0)) * [.35, 1, 1]) ** 2).sum(-1, keepdims=True) / 800) if both.sum() > 200 else 0; o[low:, :, :3] = from_lab(all_ + off * skin).clip(0, 1) * 255
    o[low:end, :, :3] = np.where(here > .5, (1 - t) * f[low:end, :, :3] + t * o[low:end, :, :3], o[low:end, :, :3]); return Image.alpha_composite(Image.fromarray(o.round().clip(0, 255).astype("uint8"), "RGBA"), part)


def hole(made):
    """Is there a hole where the belly should be? It stays when the picture shows a shopping cart there and the network does not fill it."""
    a = np.asarray(made)[..., 3] > 127; y0, y1 = box(a)[1::2]; h = y1 - y0; rows = [(np.where(v)[0], v) for v in a[y0 + round(.42 * h):y0 + round(.68 * h):max(1, h // 60)] if v.any()]
    return np.mean([v[round(x[0] + .38 * np.ptp(x)):round(x[0] + .62 * np.ptp(x)) + 1].mean() for x, v in rows]) < .95


def beside(made, free):
    """Whether nothing new stands beside the body. It may be a little fuller there, but only in the colour of its skin: a brown spot is another hand."""
    from splat_fit import lab
    a = np.asarray(made); m = a[..., 3] > 127; new = m & free; much = new.sum() / m.sum(); look = lab(a[new][:, :3] / 255.) if new.any() else np.zeros((0, 3)); hand = (np.hypot(look[:, 1], look[:, 2]) < 24) & (look[:, 0] < 66); return much < .01 or much < .03 and hand.sum() < .001 * m.sum()


def solid(rgba, subject, seeds=(0, 1), sides=None):
    """A photo of the whole solid figure that rgba shows (see-through around it), itself see-through around it, and nothing. Or None and why that did not work. subject: the function that cuts out.
    First the network makes a clean, whole toy with the same pose. Then what the first picture shows is held as it is, and the rest gets the body of a real 奶蛙."""
    sides = cut(rgba) if sides is None else sides; picture, at = canvas(rgba, sides); text = CLEAN.format(LEGS["bottom" in sides] + (BLURRY if small(rgba) else "")); best = other = (0, None); wrong = "the edited figure did not look like the same one"
    with tempfile.TemporaryDirectory() as d:
        def ask(name, **job): paint([dict(job, out=f"{d}/{name}.png", size=picture.size)]); return bare(subject(Image.open(f"{d}/{name}.png").convert("RGB")))
        picture.save(f"{d}/in.png")
        for s in seeds:
            try: made = ask(s, images=[f"{d}/in.png"], words=text, seed=s)
            except (RuntimeError, ValueError, OSError) as e: wrong = str(e); continue
            im, fit, far = recolour(at, made, sides); lies = lay(at, made, sides)[0]; same = alike(lies, made) if fit else 0
            if fit < SAME: continue
            if same < LIKE: wrong = "a hand or another part was not the same in the edited figure"
            score = same - far / 100; moved = lost(lies, made) > POSE; good = (score, warm(im, lies), lies) if same > LIKE else None
            if moved: other = max(other, good or other, key=lambda v: v[0]); wrong = "the edited figure stood in another way"; continue
            if good and score > best[0]: best = good
            if same > LIKE + .1: break
        ways = [(*best, False)] if best[0] else [(0, at, at, True)] * ("bottom" in sides and not small(rgba)) + [(*other, False)] * (other[0] > 0)  # when it moved: the picture itself stays, and only what is missing is added. If that fails too, only a chair may be gone
        for _, first, lies, apart in ways:
            made = whole(rgba, first, lies, apart, dict(sides), ask, seeds, d)
            if made: return made, ""
    return None, wrong


def whole(rgba, first, lies, apart, sides, ask, seeds, d):
    """The first figure with the body of a real 奶蛙 where the picture shows none. apart: first is the picture itself, which ends at the cut."""
    full, shown = (box(np.asarray(i)[..., 3] > 127) for i in (first, lies))
    if full[3] - shown[3] > .1 * (full[3] - full[1]): sides = {"bottom": 1., **sides}  # something in the picture hides its legs, and the network added them
    if not sides: return first  # all of it was in the picture
    part, hold, free = holding(first, lies, sides, .15 * apart)
    if "bottom" in sides and dressed(part): return None if apart else first
    hold.save(f"{d}/hold.png"); on_grey(Image.open(BODY)).save(f"{d}/body.png"); arms, plan = limbs(first, .42, .72), None
    if apart or arms > 1.1 or "bottom" not in sides: on_grey(part).save(f"{d}/part.png"); job = dict(images=[f"{d}/part.png", f"{d}/body.png"], words=STAND if apart else NAIWA)
    else: plan = under(first, part); on_grey(plan).save(f"{d}/part.png"); job = dict(images=[f"{d}/part.png"], words=JOIN)  # when both arms are there already, it would hang a second pair at the sides
    for s in seeds:
        try: made = only(part, ask(f"whole{s}", **job, seed=s, hold=f"{d}/hold.png"))
        except (RuntimeError, ValueError, OSError): continue
        made = calm(made, plan) if plan else made
        if alike(part, made) > .85 and limbs(made, .8, .95) < 2.3 and limbs(made, .42, .72) < max(arms, 1) + .2 and beside(made, free) and not (apart and hole(made)): return warm(made, part)  # no third leg, no arm that hangs down in addition, and nothing beside the body
    return None if apart else first


def bare(im, wide=.02, like=6.5):
    """Without the bits of the background that the cut-out kept in corners, such as between an arm and the belly. The model makes a sticker of such a bit."""
    from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter
    from splat_fit import lab
    a = np.array(im); full = a[..., 3] > 127; c = lab(a[..., :3].reshape(-1, 3) / 255.).reshape(*full.shape, 3); s = wide * max(full.shape); far = distance_transform_edt(~full) > 4; w = np.maximum(gaussian_filter(far * 1., s), 1e-4); ground = np.stack([gaussian_filter(c[..., k] * far, s) for k in range(3)], -1) / w[..., None]
    may = full & (np.linalg.norm(c - ground, axis=-1) < like) & (w > .02) & (distance_transform_edt(full) < s); gone = binary_dilation(~full, iterations=2) & may; gone = binary_dilation(gone, iterations=0, mask=may) if gone.any() else gone
    if gone.sum() > .01 * full.sum(): return im  # a grey figure
    rest = full & ~binary_dilation(gone, iterations=2); s = .005 * max(full.shape); near = binary_dilation(gone, iterations=round(3 * s)); a[..., 3][full & ~np.where(near, gaussian_filter(rest * 1., s) > .5, rest)] = 0; return Image.fromarray(a, "RGBA")  # without notches in hair


def calm(made, plan, wide=.02):
    """What the network made, in the colours of the picture that it started from: only its smooth surface counts. It sometimes paints a whole belly brown."""
    from scipy.ndimage import gaussian_filter
    from splat_fit import lab
    a, b = (np.asarray(i).astype(float) / 255 for i in (made, plan)); look = lambda x: lab(x[..., :3].reshape(-1, 3)).reshape(x[..., :3].shape); m = ((a[..., 3] > .9) & (b[..., 3] > .9)) * 1.; s = wide * max(made.size); la, lb = look(a), look(b); far = gaussian_filter(m, s); off = np.stack([gaussian_filter((lb - la)[..., c] * m, s) for c in range(3)], -1) / np.maximum(far, 1e-3)[..., None]
    a[..., :3] = from_lab(la + off * np.clip(far * 8, 0, 1)[..., None]).clip(0, 1); return Image.fromarray((a * 255).round().astype("uint8"), "RGBA")


def warm(made, shown):
    """Without the grey of the background, which the network sometimes lets run into what it adds: the belly gets cream, hands and feet olive brown. Not when the picture itself shows something grey. shown: the picture, where it lies on made."""
    from scipy.ndimage import binary_dilation, gaussian_filter, label
    from splat_fit import lab
    def grey(im): a = np.asarray(im).astype(float) / 255; look = lab(a[..., :3].reshape(-1, 3)).reshape(a[..., :3].shape); return a, look, a[..., 3] > .9, (a[..., 3] > .9) & (np.hypot(look[..., 1], look[..., 2]) < 11) & (look[..., 0] > 25) & (look[..., 0] < 76)
    (a, look, whole, dull), (_, _, own, there) = grey(made), grey(shown)
    if there.sum() > .02 * own.sum(): return made
    parts, n = label(dull); much = np.bincount(parts.ravel(), minlength=n + 1); out = look.copy()
    for q in np.flatnonzero(much > .003 * whole.sum()):
        if not q: continue
        one = parts == q; near = binary_dilation(one, iterations=round(.012 * max(one.shape))) & whole & ~dull
        if near.any() and yellow(look[near]).mean() < .5: continue  # the shine on a dark suit
        light = np.median(look[..., 0][one]); belly = much[q] > .04 * whole.sum(); soft = gaussian_filter(binary_dilation(one, iterations=2) * 1., 1.5)[..., None]; out += soft * (np.array([80 - light if belly else 0, *((5, 19) if belly else (4, 17))]) - look * [0, 1, 1])
    a[..., :3] = from_lab(out).clip(0, 1); return Image.fromarray((a * 255).round().astype("uint8"), "RGBA")


def outline(front, back):
    """For every place of the back: the colour that the front has at the nearest outline, best at the same height. Returns it, the colours along the outline with their heights, and where the figure is."""
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from splat_fit import lab
    m = np.asarray(back)[..., 3] > 127; x0, y0, x1, y1 = box(m); high = y1 - y0; f = front.crop(box(np.asarray(front)[..., 3] > 127)).transpose(Image.FLIP_LEFT_RIGHT).resize((x1 - x0, high), Image.LANCZOS); a = np.asarray(f).astype(float); far = distance_transform_edt(np.pad(a[..., 3] > 242, 1))[1:-1, 1:-1]; ring = (far > .012 * high) & (far < .05 * high)
    if not ring.any(): return None
    look = lab(a[..., :3].reshape(-1, 3) / 255).reshape(a[..., :3].shape); s = .008 * high; look = np.stack([gaussian_filter(look[..., i] * ring, s) for i in range(3)], -1) / np.maximum(gaussian_filter(ring * 1., s), 1e-3)[..., None]
    return look[tuple(distance_transform_edt(~ring, sampling=(5, 1), return_distances=False, return_indices=True))], look[ring], np.where(ring)[0], (slice(y0, y1), slice(x0, x1))


def washed(front, back):
    """The back without the places that the network left nearly white or grey: they get the colour that the front has at the nearest outline. A white shirt stays white, because it is white there too."""
    from scipy.ndimage import binary_dilation, distance_transform_edt, gaussian_filter, label
    from splat_fit import lab
    found = outline(front, back)
    if not found: return back
    near, rim, tall, at = found; b = lab(np.asarray(back).astype(float)[..., :3].reshape(-1, 3) / 255).reshape(back.height, back.width, 3); c, m = b[at], (np.asarray(back)[..., 3] > 127)[at]; high = len(m); full = lambda v: np.hypot(v[..., 1], v[..., 2])
    p = c * [.35, 1, 1]; mid = p[m][np.linspace(0, m.sum() - 1, 4000).astype(int)]; kinds = mid[:1]
    while len(kinds) < 7: kinds = np.concatenate([kinds, mid[[((mid[:, None] - kinds) ** 2).sum(-1).min(1).argmax()]]])
    for _ in range(15): q = ((mid[:, None] - kinds) ** 2).sum(-1).argmin(1); kinds = np.stack([mid[q == n].mean(0) if (q == n).any() else kinds[n] for n in range(7)])
    soft = np.stack([gaussian_filter(p[..., n], .003 * high) for n in range(3)], -1); q = ((soft[:, :, None] - kinds) ** 2).sum(-1).argmin(-1); parts = np.zeros(m.shape, int)
    for n in range(7): v, _ = label((q == n) & m); parts = np.where(v > 0, v + parts.max(), parts)
    size = np.bincount(parts.ravel()); small = (size < .002 * m.sum())[parts] | ~m; parts = parts[tuple(distance_transform_edt(small, return_distances=False, return_indices=True))] if not small.all() else parts
    middle = np.stack([np.median(p[m & (parts == n)], 0) if (m & (parts == n)).any() else np.full(3, 99.) for n in range(parts.max() + 1)]); sets = list(range(parts.max() + 1)); root = lambda n: n if sets[n] == n else root(sets[n]); d = max(2, round(.004 * high))
    for one, two, A, B in ((parts[d:], parts[:-d], soft[d:], soft[:-d]), (parts[:, d:], parts[:, :-d], soft[:, d:], soft[:, :-d])):
        k = (one != two) & ((m[d:] & m[:-d]) if one.shape[0] < len(m) else (m[:, d:] & m[:, :-d])); pair = np.stack([np.minimum(one, two)[k], np.maximum(one, two)[k]], 1); step = np.linalg.norm(A[k] - B[k], axis=1); kind, i = np.unique(pair, axis=0, return_inverse=True); i = i.ravel()
        for n, (g, h) in enumerate(kind):
            if (i == n).sum() > .02 * high and np.median(step[i == n]) < 3 and np.linalg.norm(middle[g] - middle[h]) < 15: sets[root(h)] = root(g)
    parts = np.array([root(n) for n in range(len(sets))])[parts]  # no edge between them: the same thing in another light. So each head, hand or jacket is one part
    for n in np.unique(parts[m]):
        k = m & (parts == n); now, to = np.median(c[k], 0), np.median(near[k], 0)
        pale = full(to) > 10 and full(now) < .6 * full(to) and now[0] > to[0] - 5; grey = 15 < now[0] - to[0] < 45 and now[0] < 65 and full(now) < full(to) + 5  # too little colour, or grey where it is nearly black
        low, end = np.quantile(np.where(k)[0], [.05, .95]); beside = rim[(tall >= low) & (tall <= end)]
        if len(beside) and (np.linalg.norm((beside - now) * [.35, 1, 1], axis=1) < 10).mean() > .25: continue  # the outline of the front has this colour too at this height, such as the other white wing
        if not (pale or grey): continue
        if yellow(to[None])[0]:  # skin gets the light of the skin beside it, or its edge would be seen
            ring = binary_dilation(k, iterations=round(.03 * high)) & m & ~binary_dilation(k, iterations=2); ring &= np.linalg.norm((c - to)[..., 1:], axis=-1) < .5 * full(to)
            if ring.sum() > .1 * k.sum() ** .5 * high * .03: to = np.array([np.median(c[ring][:, 0]), *to[1:]])
        u = np.clip(gaussian_filter(k * 1., 1.) * 1.6 - .3, 0, 1)[..., None]; c += u * (to + (c - now) * [.5, .3, .3] - c)
    a = np.array(back); a[..., :3] = (from_lab(b).clip(0, 1) * 255).round(); return Image.fromarray(a, "RGBA")


def skin_colour(front):
    """The places of the picture that show its skin, and the colour that most of them have (lab). Best on the head, because clothes can be yellow too."""
    from splat_fit import lab
    a = np.asarray(front); own = a[..., 3] > 242; p = lab(a[own][:, :3] / 255); y, (y0, y1) = np.where(own)[0], box(own)[1::2]; head = p[y < y0 + round(.32 * (y1 - y0))]; head = head[yellow(head) & (head[:, 0] > 45)]; p = head if len(head) > .02 * len(p) else p[yellow(p)] if yellow(p).mean() > .04 else p; full = np.hypot(p[:, 1], p[:, 2])
    _, i, n = np.unique((p // [8, 6, 6]).astype(int), axis=0, return_inverse=True, return_counts=True); i = i.ravel(); return p, np.median(p[i == (n * np.bincount(i, full + 1) / n).argmax()], 0)


def bare_skin(front):
    """The colour of its skin, if that is strong and most of the figure is skin or belly. On a dressed one, pale is a shirt."""
    from splat_fit import lab
    a = np.asarray(front); c = lab(a[a[..., 3] > 242][:, :3] / 255); most = skin_colour(front)[1]; full, strong = np.hypot(c[:, 1], c[:, 2]), np.hypot(*most[1:])
    if strong < 14: return None
    turn = np.abs((np.arctan2(c[:, 2], c[:, 1]) - np.arctan2(most[2], most[1]) + np.pi) % (2 * np.pi) - np.pi); return most if ((turn < .45) & (full > .45 * strong) | (full < .62 * strong) & (c[:, 0] > most[0] - 35)).mean() > .6 else None


def tones(front, back):
    """The back of the finished figure in the tones of the front. The network makes hidden skin too dark, too pale, or white like the belly: all of that gets the skin colour of the front, and half of its shading, because the viewer makes its own. Other colours move to the nearest ones that the front has."""
    from scipy.ndimage import gaussian_filter
    from splat_fit import lab
    back = washed(front, back); look = lambda i: lab(np.asarray(i).astype(float)[..., :3].reshape(-1, 3) / 255).reshape(i.height, i.width, 3); b = look(back); there = np.asarray(back)[..., 3] > 127; p, most = skin_colour(front); strong, turn = np.hypot(*most[1:]), np.arctan2(most[2], most[1])
    if strong < 14: return matching(front, back)  # a white, grey or black one
    ramp = lambda v, low, high: np.clip((v - low) / (high - low), 0, 1)
    def skin(c):  # from 0 to 1, so that no line appears where it ends. Pale skin is skin too
        s = np.hypot(c[..., 1], c[..., 2]); off = np.abs((np.arctan2(c[..., 2], c[..., 1]) - turn + np.pi) % (2 * np.pi) - np.pi); return ramp(off, .5, .25) * ramp(s, .1 * strong, .25 * strong) * np.maximum(ramp(c[..., 0], most[0] - 60, most[0] - 40) * ramp(s, .33 * strong, .48 * strong), ramp(c[..., 0], most[0] - 32, most[0] - 18))
    q = p[skin(p) > .9]; low, high = np.quantile(q[:, 0], [.45, .85]); mean = np.median(q[(q[:, 0] >= low) & (q[:, 0] <= high)], 0); out = look(matching(front, back)); k = skin(b) * there; found = outline(front, back)
    if found: near, at, far = found[0], found[3], lambda c, d: np.linalg.norm((c - d) * [.5, 1, 1], axis=-1); k[at] *= 1 - ramp(np.hypot(near[..., 1], near[..., 2]) / np.hypot(*mean[1:]), .76, .64) * ramp(mean[0] - near[..., 0], 14, 22) * ramp(far(b[at], near) - far(b[at], mean), 4, -4) * ramp(np.arange(len(near)) / len(near), .84, .87)[:, None]  # brown feet stay brown
    y0, y1, x0, x1 = (lambda v: (v[1], v[3], v[0], v[2]))(box(there)); high = y1 - y0; f = np.asarray(front.crop(box(np.asarray(front)[..., 3] > 127)).transpose(Image.FLIP_LEFT_RIGHT).resize((x1 - x0, high), Image.LANCZOS)).astype(float); a = f[..., 3] > 242; f = lab(f[..., :3].reshape(-1, 3) / 255).reshape(f[..., :3].shape); w = skin(f) * a * ramp(np.hypot(f[..., 1], f[..., 2]) / np.hypot(*mean[1:]), .68, .84); local = np.broadcast_to(mean, b.shape).copy()
    def spread(w): return sum(g * np.stack([gaussian_filter(v * w, r * high) for v in (*np.moveaxis(f, -1, 0), np.ones(w.shape))], -1) for r, g in ((.07, 1), (.15, .05), (.35, .002)))
    if w.sum() > .05 * a.sum(): v = spread(w); v = spread(w * ramp(f[..., 0] - v[..., 0] / np.maximum(v[..., 3], 1e-9), -8, 0)); local[y0:y1, x0:x1] = v[..., :3] / np.maximum(v[..., 3:], 1e-9)  # the skin of the photo at the mirrored place, without its shadows: so front and back meet in the same colour
    if (k > .5).sum() > 30: out = out + gaussian_filter(k, 1.5)[..., None] * (local + (b - np.median(b[k > .5], 0)) * [.4, .2, .2] - out)
    return Image.fromarray(np.concatenate([(from_lab(out).clip(0, 1) * 255).round(), np.asarray(back)[..., 3:]], -1).astype("uint8"), "RGBA")


def matching(front, back, kinds=10, near=30):
    """The back in the colours of the front: each kind of colour moves to the nearest kind that the front has. The large ones pull more."""
    from splat_fit import lab
    r = np.random.default_rng(0); a, b = (np.asarray(i).astype(float) / 255 for i in (front, back)); W = np.array([.35, 1, 1])
    def split(x):
        p = x[x[..., 3] > .95][:, :3]; p = lab(p[r.choice(len(p), min(6000, len(p)), replace=False)]) * W; mid = p[:1]
        while len(mid) < kinds: mid = np.concatenate([mid, p[[((p[:, None] - mid[None]) ** 2).sum(-1).min(1).argmax()]]])
        for _ in range(20): q = ((p[:, None] - mid[None]) ** 2).sum(-1).argmin(1); mid = np.stack([p[q == j].mean(0) if (q == j).any() else mid[j] for j in range(kinds)])
        return mid, np.bincount(q, minlength=kinds) / len(p)
    (A, much), (B, _) = split(a), split(b); A, much = A[much > .004], much[much > .004]; look = lab(b[..., :3].reshape(-1, 3)); d = ((look[:, None] * W - B) ** 2).sum(-1); soft = np.exp(-(d - d.min(1, keepdims=True)) / 72); soft /= soft.sum(1, keepdims=True); move = np.zeros((kinds, 3))
    for j in range(kinds):
        close = np.linalg.norm(A - B[j], axis=1) - 8 * much ** .5 + 99 * (np.abs(A - B[j])[:, 0] > 25 * W[0]); k = close.argmin()  # brown feet do not become black like the hair
        if close[k] < 60 and np.linalg.norm(A[k] - B[j]) < near: move[j] = (A[k] - B[j]) / W * [.7, 1, 1]
    b[..., :3] = from_lab(look + soft @ move).clip(0, 1).reshape(b[..., :3].shape); return Image.fromarray((b * 255).round().astype("uint8"), "RGBA")


if __name__ == "__main__":  # inside its own folder of packages
    from mflux.models.common.config.model_config import ModelConfig
    from mflux.models.flux2.variants import Flux2KleinEdit
    from mflux.models.flux2.variants.edit.flux2_klein_edit_helpers import _Flux2KleinEditHelpers as Helpers
    import mlx.core as mx
    net = Flux2KleinEdit(model_config=ModelConfig.flux2_klein_4b(), model_path=str(HOME))

    class Hold:
        """Puts what has to stay back into the picture after every step but the last one, with as much noise as the rest still has. The last step makes one picture of both."""
        what = None

        def take(self, job):
            self.what = None
            if "hold" not in job: return
            a = np.asarray(Image.open(job["hold"]))[..., 3]; h, w = (v // 16 for v in a.shape); self.where = mx.array((a[:h * 16, :w * 16].reshape(h, 16, w, 16).min((1, 3)) > 242).astype("f4").reshape(1, -1, 1)); self.what, _ = Helpers.prepare_reference_image_conditioning(vae=net.vae, tiling_config=net.tiling_config, image_paths=[Path(job["images"][0])], batch_size=1)

        def call_before_loop(self, latents, **_): self.noise = mx.array(latents)

        def call_in_loop(self, t, latents, config, **_):
            if self.what is None or t > 2: return
            much = config.scheduler.sigmas[t + 1]; latents[:] = (1 - self.where) * latents + self.where * ((1 - much) * self.what + much * self.noise)

    hold = Hold(); net.callbacks.register(hold)
    for j in json.load(open(sys.argv[1])): hold.take(j); net.generate_image(seed=j["seed"], prompt=j["words"], width=j["size"][0], height=j["size"][1], guidance=1., image_paths=[Path(i) for i in j["images"]], num_inference_steps=4).save(path=j["out"], overwrite=True)
