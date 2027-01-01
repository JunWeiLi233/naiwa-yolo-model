"""Finds the subject of a picture on any computer: its mask, its eyes, nose and head, and what it is. Needs only onnxruntime, numpy, pillow and opencv-python.

usage: student_cut.py PICTURE_OR_FOLDER OUT      saves the masks (white = subject)

From Python: cut(im) gives the mask of a PIL picture, in the same size. cut(im, box) keeps only what is in the box, (x0, y0, x1, y1) in parts of the picture. All black: no subject.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from student_core import open_picture, pictures, run, smaller

THINGS = """pig, dog, cat, cow, horse, sheep, goat, rabbit, mouse, hamster, squirrel, fox, wolf, lion, tiger, leopard, bear, panda, koala, monkey, gorilla, elephant, giraffe, hippopotamus, rhinoceros, zebra, camel, deer, kangaroo,
hedgehog, capybara, sloth, raccoon, llama, manatee, salamander, otter, seal, walrus, whale, dolphin, shark, fish, octopus, crab, turtle, frog, toad, lizard, snake, crocodile, dinosaur, dragon, chicken, chick, duck, goose, swan, bird, parrot, owl, eagle, penguin, bee, butterfly, snail,
man, woman, child, baby, astronaut, teddy bear, doll, toy robot, statue, snowman, apple, banana, pear, orange, lemon, strawberry, watermelon, pineapple, pumpkin, tomato, carrot, corn, potato, egg, mushroom, bread, hamburger, pizza,
cake, ice cream, donut, sushi, dumpling, mug, teapot, kettle, bottle, glass, bowl, vase, lamp, clock, chair, sofa, bed, table, book, phone, laptop, camera, television, guitar, piano, backpack, handbag, shoe, boot, hat, umbrella,
ball, balloon, cactus, flower, tree, cloud, rock, house, tower, car, bus, truck, train, airplane, boat, bicycle, motorcycle, rocket, fire hydrant, letter, number""".replace("\n", " ").split(", ")      # the same words as the teacher's
PEOPLE, CARS = {"man", "woman", "child", "baby", "statue"}, {"car", "bus", "truck", "train"}
SORTS = ["animal", "person", "car", "thing"]
SORT = np.array([1 if w in PEOPLE else 0 if i < THINGS.index("apple") else 2 if w in CARS else 3 for i, w in enumerate(THINGS)])     # which of SORTS each word is
SIDE = 384      # the network sees this square
CLOSE = .7      # a subject whose surroundings are longer than this part of the picture is not looked at a second time: it would be seen hardly larger, and takes as long again


def inputs(im, part, box=None):
    """The part of the picture (x0, y0, x1, y1 in pixels) as the network sees it, and how to get back: scale, x, y."""
    x0, y0, x1, y1 = part; k = SIDE / max(x1 - x0, y1 - y0); w, h = max(1, round(k * (x1 - x0))), max(1, round(k * (y1 - y0))); x, y = (SIDE - w) // 2, (SIDE - h) // 2
    out = np.full((4, SIDE, SIDE), .5, np.float32); out[3] = 0; out[:3, y:y + h, x:x + w] = np.asarray(im.resize((w, h), Image.BILINEAR, box=part), np.float32).transpose(2, 0, 1) / 255
    if box is not None:
        a, b, c, d = ((v * n - o) * k + p for v, n, o, p in zip(box, (*im.size, *im.size), (x0, y0, x0, y0), (x, y, x, y))); out[3] = -1; out[3, max(0, round(b)):max(0, round(d)), max(0, round(a)):max(0, round(c))] = 1
    return out, (k, x, y, w, h)


def peaks(at, size, most=1):
    """The surest places in a map: [(x, y, width, height, how sure)] in parts of the square."""
    n = at.shape[0]; top = np.where((at == cv2.dilate(at, np.ones((5, 5), np.uint8))) & (at > .05)); out = []
    for y, x in sorted(zip(*top), key=lambda p: -at[p])[:most]:
        a, b = slice(max(0, y - 1), y + 2), slice(max(0, x - 1), x + 2); s = at[a, b] ** 2; ys, xs = np.mgrid[a, b]
        if s.shape == (3, 3): out.append(((float((s * xs).sum() / s.sum()) + .5) / n, (float((s * ys).sum() / s.sum()) + .5) / n, float(size[0, y, x]), float(size[1, y, x]), float(at[y, x])))
        else: out.append(((x + .5) / n, (y + .5) / n, float(size[0, y, x]), float(size[1, y, x]), float(at[y, x])))
    return out


def look(im, part=None, box=None):
    """Everything the network says about a part of the picture. The mask is as large as that part, and glass() too: the windows and wheels of a car. Places are in pixels of the whole picture."""
    part = tuple(part or (0, 0, *im.size)); x, (k, px, py, w, h) = inputs(im, part, box); mask, at, size, glass, what = (y[0] for y in run("cut", x[None]))
    back = lambda p: ((p[0] * SIDE - px) / k + part[0], (p[1] * SIDE - py) / k + part[1], p[2] * SIDE / k, p[3] * SIDE / k, p[4]); wide, tall = int(part[2] - part[0]), int(part[3] - part[1])
    full = lambda m, z=1: np.clip(cv2.resize(m[py // z:(py + h + z - 1) // z, px // z:(px + w + z - 1) // z], (wide, tall), interpolation=cv2.INTER_CUBIC), 0, 1)
    eyes, noses, heads = ([back(p) for p in peaks(at[i], size[2 * i:2 * i + 2], n)] for i, n in enumerate((4, 1, 1)))
    return dict(mask=full(mask[0]), glass=lambda: full(glass[0], 4), eyes=eyes, nose=noses, head=heads, words=what)


def sharper(im, m, r=None, eps=2e-4, side=1200):
    """The mask m (0..1) with its edge moved to the edges of the picture (guided filter, He 2013), so that it is good in full size too."""
    w, h = im.size; k = min(1, side / max(w, h)); size = max(1, round(k * w)), max(1, round(k * h)); I = np.asarray(im.resize(size, Image.BOX) if k < 1 else im, np.float32); I = np.divide(I, 255, out=I if I.flags.writeable else None); p = cv2.resize(m, size, interpolation=cv2.INTER_AREA) if k < 1 else m.astype(np.float32)
    r = r or max(2, round(max(size) / 250)); mean = lambda a: cv2.blur(a, (2 * r + 1, 2 * r + 1)); mi, mp = mean(I), mean(p); c = mean(I * p[..., None]) - mi * mp[..., None]
    xx, xy, xz, yy, yz, zz = (mean(I[..., a] * I[..., b]) - mi[..., a] * mi[..., b] + (eps if a == b else 0) for a, b in ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)))
    I = p = None; whole = xx, xy, xz, yy, yz, zz, c; a = np.empty_like(c)
    for y in range(0, len(a), 64):      # the inverse of a 3 x 3 matrix at each pixel. In strips, here too
        xx, xy, xz, yy, yz, zz, c = (v[y:y + 64] for v in whole); A, B, C, D, E, F = yy * zz - yz * yz, xz * yz - xy * zz, xy * yz - xz * yy, xx * zz - xz * xz, xy * xz - xx * yz, xx * yy - xy * xy; det = np.maximum(xx * A + xy * B + xz * C, 1e-12)
        a[y:y + 64] = np.stack([A * c[..., 0] + B * c[..., 1] + C * c[..., 2], B * c[..., 0] + D * c[..., 1] + E * c[..., 2], C * c[..., 0] + E * c[..., 1] + F * c[..., 2]], -1) / det[..., None]
    del whole, xx, xy, xz, yy, yz, zz, c, A, B, C, D, E, F, det; mi *= a; b = mean(mp - mi.sum(-1)); del mi, mp; ab = np.dstack([mean(a), b]); del a, b; out = np.empty_like(m); soft = cv2.blur(m, (2 * r + 1, 2 * r + 1)); soft = np.abs(np.subtract(m, soft, out=soft), out=soft); X = ((np.arange(w, dtype=np.float32) + .5) * size[0] / w - .5)[None]
    for y in range(0, h, 256):  # in strips, because a large picture as decimal numbers fills the memory
        n = min(h, y + 256); q = m[y:n]; Y = ((np.arange(y, n, dtype=np.float32) + .5) * size[1] / h - .5)[:, None]; c = cv2.remap(ab, np.broadcast_to(X, q.shape).copy(), np.broadcast_to(Y, q.shape).copy(), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) if k < 1 else ab[y:n]
        near = np.clip(8 * np.minimum(q, 1 - q) + 8 * soft[y:n], 0, 1)      # far from the edge nothing changes
        out[y:n] = np.clip(q * (1 - near) + near * np.clip(((c[..., :3] * (np.asarray(im.crop((0, y, w, n)), np.float32) / 255)).sum(-1) + c[..., 3] - .5) * 1.5 + .5, 0, 1), 0, 1)
    return out


def around(m, size, margin=.12):
    """The box (pixels) around the white of a mask, a little larger. None if there is no white."""
    white = m > .5; ys, xs = (np.flatnonzero(white.any(i)) for i in (1, 0))
    if np.count_nonzero(white) < 1e-4 * m.size: return None
    x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1; p = int(margin * max(x1 - x0, y1 - y0)); return int(max(0, x0 - p)), int(max(0, y0 - p)), int(min(size[0], x1 + p)), int(min(size[1], y1 + p))


def find(im, box=None):
    """The subject: its mask (array 0..1, as large as the picture) and what look() says about the part around it. A small subject is looked at twice, the second time close up."""
    w, h = im.size
    if box is not None:
        x0, y0, x1, y1 = (v * n for v, n in zip(box, (w, h, w, h))); p = .2 * max(x1 - x0, y1 - y0, 8); part = int(max(0, x0 - p)), int(max(0, y0 - p)), int(min(w, x1 + p)) or 1, int(min(h, y1 + p)) or 1; seen = look(im, part, box); near = seen["mask"]
    else:
        seen = look(im); part = around(seen["mask"], im.size)
        if part is None: return np.zeros((h, w), np.float32), seen
        if max(part[2] - part[0], part[3] - part[1]) > CLOSE * max(w, h): seen["part"] = 0, 0, w, h; return sharper(im, seen["mask"]), seen
        first = seen.pop("mask"); seen = look(im, part); near = seen["mask"]; r = max(3, round(.04 * max(part[2] - part[0], part[3] - part[1]))); wide = cv2.blur(cv2.dilate(first[part[1]:part[3], part[0]:part[2]], np.ones((2 * r + 1, 2 * r + 1), np.uint8)), (r, r)); del first; wide *= 2; near = near * np.clip(wide, 0, 1, out=wide); del wide      # nothing new far away from what the first look saw
    out = np.zeros((h, w), np.float32); out[part[1]:part[3], part[0]:part[2]] = sharper(im.crop(part), near); seen["part"] = part; return out, seen


def cut(im, box=None):
    """The mask of the subject as a grey picture (L) as large as im."""
    size = im.size; im = smaller(im if im.mode == "RGB" else im.convert("RGB"), 2048, Image.BOX); m = find(im, box)[0]; m *= 255; m += .5; m = Image.fromarray(m.astype(np.uint8)); return m if m.size == size else m.resize(size, Image.BICUBIC)      # more than 2048 pixels would only cost memory


if __name__ == "__main__":
    if len(sys.argv) != 3: raise SystemExit(__doc__)
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    for f in pictures(sys.argv[1]):
        try: im = open_picture(f)
        except (ValueError, OSError, Image.DecompressionBombError) as e: print(f"{f.name}: skipped, {e}", flush=True); continue
        im.thumbnail((2048, 2048)); m, seen = find(im); Image.fromarray((255 * m + .5).astype(np.uint8)).save(out / (f.stem + ".png")); print(f"{f.name}: {THINGS[int(seen['words'].argmax())]}, subject {m.mean():.0%} of the picture", flush=True)
