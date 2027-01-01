"""Draws a blurry caption again with clean letters. Used by restore.py; works on macOS, which reads the text, and does nothing elsewhere.

A line is only replaced when the clean letters, made as blurry as the picture was, look the same as the picture. So a misread
character or a font we do not have leaves the caption as it was.
"""
import json, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

READER = Path(__file__).parent.parent / "review" / "read_text"


def read(rgb):
    """[(text, confidence, x, y, w, h in pixels)]"""
    if sys.platform != "darwin": return []
    if not READER.exists():
        if not shutil.which("swiftc"): return []
        READER.parent.mkdir(exist_ok=True)
        try: subprocess.run(["swiftc", "-O", str(Path(__file__).with_name("read_text.swift")), "-o", str(READER)], check=True, capture_output=True)
        except (subprocess.CalledProcessError, OSError): return []      # a Mac without Apple's command line tools: captions stay as they are
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "a.png"; Image.fromarray(rgb).save(f); r = subprocess.run([str(READER)], input=str(f) + "\n", capture_output=True, text=True).stdout
    H, W = rgb.shape[:2]; return [(t, c, x * W, y * H, w * W, h * H) for t, c, x, y, w, h in json.loads(r or "[]")]


def fonts():
    from restore_data import FACES  # the fonts captions are drawn with in training
    return sorted(set(FACES))


def ncc(a, b): a, b = a - a.mean(), b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum() + 1e-9))


def letter(c, font, W, H, x, y, wide, tall, extra, up=2):
    """One character drawn as coverage 0..1 in a W x H picture. x, y: its middle; extra: thicker strokes, in pixels."""
    f = ImageFont.truetype(font[0], max(4, int(tall * up)), index=font[1]); w, h = int(tall * up * 1.6), int(tall * up * 1.6); im = Image.new("L", (w, h))
    ImageDraw.Draw(im).text((w / 2, h / 2), c, fill=255, font=f, anchor="mm", stroke_width=extra * up); k = wide / max(4, int(tall * up)) * up; k = k / up, tall / max(4, int(tall * up))
    return cv2.warpAffine(np.asarray(im, np.float32) / 255, np.float32([[k[0], 0, x - w / 2 * k[0]], [0, k[1], y - h / 2 * k[1]]]), (int(W), int(H)), flags=cv2.INTER_LINEAR)


def fit(cover, c, font, p):
    """Moves and sizes one character until it covers the same pixels. Returns (likeness, x, y, wide, tall, extra)."""
    H, W = cover.shape; p = np.array(p, float); score = lambda p: ncc(cv2.GaussianBlur(letter(c, font, W, H, *p), (0, 0), 1), cover); best = score(p); z = p[3]
    for d in (.06, .03, .015, .007):
        for _ in range(3):
            before = best
            for i, unit in enumerate((z, z, z, z, z * .15)):
                for s in (1, -1):
                    while True:
                        q = p.copy(); q[i] += s * d * unit
                        if q[4] < 0 or not .75 < q[2] / q[3] < 1.3 or (v := score(q)) <= best + 1e-5: break
                        p, best = q, v
            if best - before < 1e-4: break
    return best, *p


def redraw(out, scale, note=None):
    """out: the restored picture, RGB 0..1; scale: how much larger it is than the source. Returns it with the captions that could be drawn again."""
    H, W = out.shape[:2]; z = min(1, 1200 / max(H, W)); mid = cv2.resize(out, None, fx=z, fy=z, interpolation=cv2.INTER_AREA)
    for text, _, x, y, tw, th in read((mid * 255).round().astype(np.uint8)):
        say = lambda why: note is not None and note.append((text, why)); chars = [c for c in text if c != " "]; n = len(chars)
        if n < 2 or not all("\u4e00" <= c <= "\u9fff" for c in chars): say("not a plain Chinese line"); continue
        if tw < th * n * .55 or th < 24: say("too small or not in one line"); continue
        m = .3 * th; x0, y0, x1, y1 = int(max(0, x - m)), int(max(0, y - m)), int(min(mid.shape[1], x + tw + m)), int(min(mid.shape[0], y + th + m)); a = mid[y0:y1, x0:x1]
        g = a @ [.3, .59, .11]; _, _, c = cv2.kmeans(a.reshape(-1, 3), 3, None, (3, 30, 1e-4), 2, cv2.KMEANS_PP_CENTERS); ink = c[(c @ [.3, .59, .11]).argmax()]
        if ink.mean() < .8: say("not light letters"); continue
        far = np.sqrt(((a - ink) ** 2).sum(2)); core = far[int(y - y0):int(y - y0 + th), int(x - x0):int(x - x0 + tw)]
        if not core.size or (core > .25).mean() < .3: say("no contrast"); continue
        full = np.median(core[core > .25]); cover = np.clip(1.1 - far / (.9 * full), 0, 1).astype(np.float32); e = int(.08 * th)
        inside = np.zeros_like(cover); inside[max(0, int(y - y0) - e):int(y - y0 + th) + e, max(0, int(x - x0) - e):int(x - x0 + tw) + e] = 1; cover *= inside
        cols, rows = np.flatnonzero(cover.max(0) > .5), np.flatnonzero(cover.max(1) > .5)
        if len(cols) < 9 or len(rows) < 9: say("no letters"); continue
        first = fonts()[0]; starts = [(l, r_, (t + b) / 2, (b - t) * f) for l, r_, t, b in ((cols[0], cols[-1], rows[0], rows[-1]), (x - x0, x - x0 + tw, y - y0, y - y0 + th)) for f in (.7, .8, .9, 1.05)]
        def line_like(v): l, r_, m_, t_ = v; st = (r_ - l - t_ * .93) / (n - 1); f = 24 / t_; return ncc(cv2.GaussianBlur(sum(letter(c, first, cover.shape[1] * f, cover.shape[0] * f, (l + t_ * .465 + i * st) * f, m_ * f, 24, 24, 0) for i, c in enumerate(chars)), (0, 0), 1.5), cv2.GaussianBlur(cv2.resize(cover, (int(cover.shape[1] * f), int(cover.shape[0] * f)), interpolation=cv2.INTER_AREA), (0, 0), 1.5))
        l, r_, my, tall = max(starts, key=line_like); step = (r_ - l - tall * .93) / (n - 1); mx = l + tall * .465; q = 60 / tall  # letters of 60 pixels are enough to compare
        small = cv2.resize(cover, None, fx=q, fy=q, interpolation=cv2.INTER_AREA if q < 1 else cv2.INTER_LINEAR); parts = []
        for i in range(n): l = int(max(0, (mx + (i - .62) * step) * q)); parts.append((l, small[:, l:int((mx + (i + .62) * step) * q)]))

        def test(font): return font, np.array([fit(v, c, font, ((mx + i * step) * q - l, my * q, 60, 60, 0)) for i, (c, (l, v)) in enumerate(zip(chars, parts))])
        with ThreadPoolExecutor(8) as pool: font, r = max(pool.map(test, fonts()), key=lambda t: t[1][:, 0].mean())
        say(f"{Path(font[0]).stem} {font[1]}: " + " ".join(f"{v:.2f}" for v in r[:, 0]))
        if r[:, 0].min() < .72 or r[:, 0].mean() < .8: continue  # other characters than the right one reach .66 at most
        big = 1 / (q * z); xs = np.array([l for l, _ in parts]) + r[:, 1]; line = np.polyfit(np.arange(n), xs, 1); xs = np.clip(xs, np.polyval(line, np.arange(n)) - 2, np.polyval(line, np.arange(n)) + 2)
        X0, Y0, X1, Y1 = round(x0 / z), round(y0 / z), min(W, round(x1 / z)), min(H, round(y1 / z)); old = out[Y0:Y1, X0:X1]; h, w = old.shape[:2]; my, wide, tall, extra = np.median(r[:, 2:], 0) * big
        cover = cv2.resize(cover, (w, h)); draw = lambda e: np.max([letter(c, font, w, h, v * big, my, wide, tall, e) for c, v in zip(chars, xs)], 0); sizes = np.linspace(0, tall * .06, 13); extra = min(sizes, key=lambda e: abs((draw(e) > .5).sum() - (cover > .5).sum())); new = draw(extra)
        if extra > .04 * tall: say("lettering thicker than our fonts"); continue
        ink = np.percentile(old[cover > .95], 80, axis=0) if (cover > .95).any() else ink; out = out.copy(); old = out[Y0:Y1, X0:X1]
        under = clean(out, (X0, Y0, X1, Y1), np.maximum(cover, new), scale); out[Y0:Y1, X0:X1] = under * (1 - new[..., None]) + np.minimum(ink * 1.01, 1) * new[..., None]
    return out


def clean(out, box, cover, scale):
    """The caption area without letters. A plain banner is painted evenly as a whole, which also removes stains; anything else is filled from around the letters."""
    X0, Y0, X1, Y1 = box; old = out[Y0:Y1, X0:X1]; h, w = old.shape[:2]; r = max(1, round(scale * .8)); gone = cv2.dilate((cover > .5).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1)))
    f = min(1, 500 / w); t = lambda a, i: cv2.resize(a, (max(1, round(w * f)), max(1, round(h * f))), interpolation=i); rest = old[gone == 0]
    if len(rest) > 100:
        c = np.median(rest, 0); m = int(.3 * h / 1.6); core = (gone == 0) & (np.arange(h)[:, None] > m) & (np.arange(h)[:, None] < h - m)
        if core.sum() > 50 and (np.abs(old[core] - c).max(1) < .09).mean() > .85:  # a plain banner
            like = np.abs(out - c).max(2); part = (like < .1).astype(np.uint8); part[Y0:Y1, X0:X1] |= gone; _, lab = cv2.connectedComponents(cv2.morphologyEx(part, cv2.MORPH_OPEN, np.ones((9, 9)))); ids = lab[Y0 + h // 2, X0:X1]; ids = ids[ids > 0]
            if len(ids):
                part = lab == np.bincount(ids).argmax(); full = np.percentile(part[Y0:Y1].sum(1), 90); rows = np.flatnonzero(part.sum(1) > .6 * full); cols = np.flatnonzero(part[Y0:Y1].sum(0) > .4 * h)
                bar = len(rows) and len(cols) and rows[-1] - rows[0] < 2.6 * h / 1.6 and part[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1].mean() > .6
                e = round(scale * 2) + 2; bar = bar and rows[0] >= e and rows[-1] + e < len(out) and min((like[v, cols[0]:cols[-1] + 1] > .12).mean() for v in (rows[0] - e, rows[-1] + e)) > .7  # a real banner is a bar with an edge above and below, not a wall or a jacket
            if len(ids) and bar:
                area = np.zeros(like.shape, np.uint8); area[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1] = 1; area &= (part | (like < .3)).astype(np.uint8); other = (like > .3).astype(np.uint8); other[Y0:Y1, X0:X1] &= 1 - gone; inner = np.zeros_like(area); e = round(scale * 2); inner[rows[0] + e:rows[-1] - e, cols[0] + e:cols[-1] - e] = 1; other &= inner; other = cv2.morphologyEx(other, cv2.MORPH_OPEN, np.ones((2 * r + 1, 2 * r + 1)))
                e = 2 * round(scale * 1.5) + 1; area &= 1 - cv2.dilate(other, np.ones((e, e)))  # an emoji next to the text keeps its edge
                area = cv2.erode(area, np.ones((2 * r + 1, 2 * r + 1))).astype(np.float32); s = 1 / 8; sm = lambda a: cv2.GaussianBlur(cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), (0, 0), h * s * .5)
                sure = area * (like < .07); even = sm(out * sure[..., None]) / (sm(sure)[..., None] + 1e-4); even = cv2.resize(even, out.shape[1::-1], interpolation=cv2.INTER_CUBIC); a = cv2.GaussianBlur(area, (0, 0), max(1, scale / 2))[..., None]
                out[:] = np.clip(out * (1 - a) + even * a, 0, 1); return out[Y0:Y1, X0:X1].copy()
    fill = cv2.inpaint((t(old, cv2.INTER_AREA) * 255).round().astype(np.uint8), t(gone, cv2.INTER_NEAREST), 4, cv2.INPAINT_TELEA); fill = cv2.resize(cv2.GaussianBlur(fill, (0, 0), 1.5).astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_CUBIC)
    g = np.maximum(cv2.GaussianBlur(gone.astype(np.float32), (0, 0), max(1, scale / 2)), gone)[..., None]; return old * (1 - g) + fill * g
