"""分类合集: sorts 奶蛙 pictures into collections with a title, such as 二创艺术. Every picture gets one collection.

usage: collect.py show PICTURE...                        prints the collection of each picture
       collect.py sort FOLDER OUT.json [--page P.html]   makes collections out of FOLDER: title, number of pictures, three covers, pictures
                  [--manifest M.json] [--least 3]

--manifest  writes the collections as "series" into M.json, for the website's import_images --manifest. Tags already in M.json (from tag.py) stay
--page      a page that shows the collections the way the website does
--least     a title needs this many pictures to become a collection; pictures of smaller ones go to their next title that fits, or stay without one
From a website: c = Collector(); c.collect("new.jpg") returns {"title": "二创艺术", "sure": True, "next": [...]}
The first run downloads SigLIP 2 (1.5 GB) from huggingface.co. Needs: pip install transformers
"""
import argparse, base64, html, json, sys
from collections import Counter
from io import BytesIO
from pathlib import Path
import torch
from gallery_check import KINDS, ROOT, Checker, open_picture
from similar import views
from tag import Top, best_device, encode, hint_scores, siglip, tiles

MODEL = ROOT / "model" / "collections.pt"
FITS = .35          # a second title fits when it scores this much


class Collector:
    def __init__(self, model=MODEL, device=None, tagger=None):
        """tagger: a loaded tag.Tagger, to share its SigLIP and detector instead of loading them twice."""
        self.device = tagger.device if tagger else device or best_device(); self.saved = s = torch.load(model, map_location="cpu", weights_only=True); self.titles = s["words"]
        self.vision = tagger.vision if tagger else siglip().vision_model.to(self.device); self.top = Top(self.vision, len(self.titles)); self.top.load_state_dict({k: v.float() for k, v in s["top"].items()}); self.top.eval().to(self.device)
        self.checker = tagger.checker if tagger else Checker(); self.checker.model.overrides["device"] = self.device

    @torch.no_grad()
    def look(self, path):
        """(score of each title, vector of the picture). ValueError if the file is not a picture."""
        r = self.checker.check(path)
        if r["score"] is None: raise ValueError(r["note"])
        im = open_picture(path, r["frame"]); s = self.saved; h, f = encode(self.vision, torch.cat([views(im, r["boxes"]), tiles(im)])[None].to(self.device)); f = f.float().cpu()
        plain = ((f[:, :2].flatten(1) - s["mean"]) / s["std"]) @ s["weight"].float() + s["bias"]
        return ((1 - s["mix"]) * self.top(h[:, :2]).float().cpu() + s["mix"] * plain + s["hint"] * hint_scores(f[:, 2:, :768], s)).sigmoid()[0], f[0, 0, :768]

    def answer(self, p):
        i = p.argsort(descending=True).tolist(); return dict(title=self.titles[i[0]], sure=bool(p[i[0]] >= self.saved["sure"]), next=[self.titles[j] for j in i[1:4] if p[j] >= FITS])

    def collect(self, path): return self.answer(self.look(path)[0])

    def sort(self, looks, least=3):
        """looks: {name: look(path)}. Returns the collections, biggest first, and the names left without one."""
        order = {n: [j for k, j in enumerate(p.argsort(descending=True).tolist()) if k == 0 or p[j] >= FITS] for n, (p, _) in looks.items()}; keep = set(range(len(self.titles)))
        while True:         # drop the smallest title that is too small, and see where its pictures go
            place = {n: next((j for j in o if j in keep), None) for n, o in order.items()}; count = Counter(j for j in place.values() if j is not None); small = [j for j in count if count[j] < least]
            if not small: break
            keep.discard(min(small, key=lambda j: (count[j], j)))
        out = []
        for j, n in count.most_common():
            mine = sorted((x for x in place if place[x] == j), key=lambda x: -float(looks[x][0][j])); covers = []
            for alike in (.9, 2):       # covers: the surest pictures that do not look the same
                for x in mine:
                    if len(covers) < 3 and x not in covers and all(float(looks[x][1] @ looks[c][1]) < alike for c in covers): covers.append(x)
            out.append(dict(title=self.titles[j], count=n, covers=covers, pictures=mine, unsure=[x for x in mine if float(looks[x][0][j]) < self.saved["sure"]]))
        return out, [n for n, j in place.items() if j is None]


def page(folder, collections, out):
    def img(name):
        im = open_picture(folder / name); w, h = im.size; k = max(256 / w, 320 / h); im = im.resize((max(256, round(w * k)), max(320, round(h * k)))); w, h = im.size; im = im.crop(((w - 256) // 2, (h - 320) // 2, (w + 256) // 2, (h + 320) // 2))
        b = BytesIO(); im.save(b, "JPEG", quality=82); return f'<img alt="{html.escape(name, quote=True)}" src="data:image/jpeg;base64,{base64.b64encode(b.getvalue()).decode()}">'
    cards = "".join(f'<figure><div>{"".join(img(c) for c in x["covers"])}</div><figcaption><b>{html.escape(x["title"])}</b><span>{x["count"]} 项</span></figcaption></figure>' for x in collections)
    out.write_text(f"""<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>分类合集</title><style>
body{{margin:32px auto;max-width:1240px;padding:0 16px;font-family:system-ui,"PingFang SC",sans-serif;color:#1c1c1c;background:#fff}}main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:28px 24px}}
figure{{margin:0}}figure div{{display:grid;grid-template-columns:repeat(3,1fr);gap:2px;border-radius:20px;overflow:hidden;background:#eee}}img{{width:100%;aspect-ratio:4/5;object-fit:cover;display:block}}
figcaption{{padding:10px 4px;display:grid;gap:2px}}b{{font-size:18px}}span{{color:#666;font-size:14px}}</style><h1>分类合集</h1><main>{cards}</main></html>""", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); c = p.add_subparsers(dest="do", required=True)
    c.add_parser("show").add_argument("pictures", type=Path, nargs="+"); m = c.add_parser("sort"); m.add_argument("folder", type=Path); m.add_argument("out", type=Path)
    m.add_argument("--page", type=Path); m.add_argument("--manifest", type=Path); m.add_argument("--least", type=int, default=3); a = p.parse_args()
    files = a.pictures if a.do == "show" else sorted(f for f in a.folder.iterdir() if f.is_file() and not f.is_symlink() and not f.name.startswith(".") and f.suffix.lower() in KINDS) if a.folder.is_dir() else []
    if not files: sys.exit(f"no pictures in {a.folder}")
    old = json.loads(a.manifest.read_text()) if a.do == "sort" and a.manifest and a.manifest.exists() else {}
    t = Collector(); looks, failed = {}, 0
    for f in files:
        try: looks[f.name] = t.look(f)
        except (OSError, ValueError) as e: failed += 1; print(f"FAILED  {f}  {e}"); continue
        if a.do == "show": r = t.answer(looks[f.name][0]); print(f"{f.name}  {r['title']}{'' if r['sure'] else ' (unsure)'}" + (f"  also fits: {' '.join(r['next'])}" if r["next"] else ""), flush=True)
    if a.do == "sort":
        found, left = t.sort(looks, a.least); a.out.write_text(json.dumps(dict(collections=found, without=left), ensure_ascii=False, indent=1))
        for x in found: print(f"{x['title']}  {x['count']} 项  covers: {', '.join(x['covers'])}")
        print(f"{a.out}: {len(found)} collections, {len(looks) - len(left)} pictures ({sum(len(x['unsure']) for x in found)} unsure), {len(left)} without a collection, {failed} could not be read")
        if a.manifest:
            title = {n: x["title"] for x in found for n in x["pictures"]}; a.manifest.write_text(json.dumps({**old, **{n: {**old.get(n, {}), "series": title.get(n)} for n in looks}}, ensure_ascii=False, indent=1))
        if a.page: page(a.folder, found, a.page)
    if failed: sys.exit(1)
