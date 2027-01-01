"""One small network answers three questions about a picture of 奶蛙: which pictures are like it (相似图片), which tags fit (标签), and which collection it belongs to (分类合集).
The light version of similar.py, tag.py and collect.py, for a plain processor without PyTorch.

usage: student_look.py show PICTURE...                 tags and collection of each picture
       student_look.py index FOLDER                    makes the index hold exactly the pictures in FOLDER; run it again after changes
       student_look.py find PICTURE [-n 8]             similar pictures for any picture, in the index or not
       student_look.py export OUT.json [-n 8]          similar pictures for every indexed picture, ready for a website
       student_look.py manifest FOLDER OUT.json        tags for every picture in FOLDER, in the format of the website's import_images --manifest
       student_look.py sort FOLDER OUT.json [--page P.html] [--manifest M.json] [--least 3]      makes collections out of FOLDER
       student_look.py person PICTURE NAME             this picture shows 奶蛙 made up as NAME: pictures that look the same get the name too
       student_look.py person --list | --forget NAME   the names given so far

From a website: eyes = Eyes(); s, t, c = Similar(eyes), Tagger(eyes), Collector(eyes); then s.add(path), s.recommend(path), t.tag(path) and c.collect(path)
give the same kind of answers as similar.py, tag.py and collect.py. They share one look at the picture, so all of them together cost hardly more than one.

A second, larger network is asked about the tags and the collection of every picture too, if its files second.onnx (103.8 MB) and second.npz are in model/student. Its answer counts four times as much as that of the small one, and together they answer as the large models do.
The quick setting never asks it: --quick, or Eyes(second=False). That is less exact and saves about 0.7 seconds for each picture on a slow processor. The same happens when its files are missing.
It is loaded when it is first needed and let go of after two minutes without work, or at once with eyes.second.forget().
"""
import argparse, base64, hashlib, html, json, sqlite3, sys, threading
from collections import Counter, OrderedDict
from io import BytesIO
from pathlib import Path

import numpy as np

from student_core import KINDS, MODELS, ROOT, load, net, open_picture, pictures, run, sigmoid, tiles, unit, views

DB, PEOPLE = ROOT / "review" / "student_similar.db", ROOT / "review" / "student_people.json"
BROAD = ["艺术", "节日", "变身", "形态", "场景", "日常", "表情", "经典"]       # every picture has exactly one
SERIES = {"艺术": "二创艺术", "形态": "形态变体", "变身": "形态变体", "场景": "场景艺术", "节日": "场景艺术", "表情": "抽象梗图", "日常": "抽象梗图", "经典": "经典原图"}
BRAND, STAR = "品牌联名", "名人模仿"
FITS = .35          # a second title fits when it scores this much, and a tag this sure but below its limit is listed as unsure


def name_scores(v, text):
    """How well each name fits a picture. v: (parts, 768). A part that resembles every name a little resembles none."""
    s = v @ text.T; return (s - np.sort(s, 1)[:, -8:].mean(1, keepdims=True)).max(0)


def file_hash(path):
    """The SHA-256 of a file, read in small pieces."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20): h.update(b)
    return h.digest()


class Second:
    """The larger network: SigLIP 2 with the tuned layers of tag.py and collect.py, in 8 bits. there: are its files installed?"""
    def __init__(self, folder=MODELS, rest=120):
        self.file, notes = Path(folder) / "second.onnx", Path(folder) / "second.npz"; self.there = self.file.exists() and notes.exists(); self.rest, self.lock, self.session, self.clock = rest, threading.Lock(), None, None
        if self.there:
            with np.load(notes) as s: self.saved = {k: s[k] for k in s.files}
            if "sure" not in self.saved: raise ValueError(f"{notes} belongs to an older version of this program. Take second.npz from the same version as student_look.py, or use --quick, in Python Eyes(second=False)")

    def forget(self):
        """Gives its memory back, about 80 MB. The next question loads it again, which takes half a second, on a weak processor two."""
        with self.lock: self.session = None

    def run(self, x):
        with self.lock:
            if self.clock: self.clock.cancel()
            if self.session is None: self.session = load(str(self.file))         # not kept by student_core
            try: return self.session.run(None, {"x": x})
            finally: self.clock = threading.Timer(self.rest, self.forget); self.clock.daemon = True; self.clock.start()

    def hints(self, v, what):
        """What the English descriptions add to each tag or title; the same rule as tag.hint_scores. v: vectors of the whole picture, which comes first, and of its parts."""
        text, owner, mean, std = (self.saved[f"{what}_hint_{k}"] for k in ("text", "owner", "mean", "std")); a = v @ text.astype(np.float32).T; a = (a - a.mean(1, keepdims=True) - mean) / std; out = np.zeros(len(self.saved[f"{what}_words"]), np.float32)
        for j in np.unique(owner): b = a[:, owner == j]; out[j] = .3 * (b[0].max() + b.max())
        return self.saved[f"{what}_weight"] * out

    def join(self, r):
        """The answers of both networks together. r: those of the small one, and in r["second"] those of the larger one for the whole picture and the part with 奶蛙. limits, sure: from which chance on a tag is given and a title is sure, for the joint answers.
        The descriptions of the tags also look at 13 more parts of the picture, if they are there: for these the small network's vectors are good enough. For the titles they bring nothing."""
        v, *z = r["second"]; s = self.saved; out = dict(limits=s["limits"], sure=float(s["sure"]))
        for what, y, own, see in zip(("tags", "titles"), z, s["own"], (np.concatenate([v[:2], r["tiles"]]), v[:2])): p = np.clip(r[what].astype(np.float64), 1e-7, 1 - 1e-7); out[what] = sigmoid(own * np.log(p / (1 - p)) + (1 - own) * (y[0] + self.hints(see, what))).astype(np.float32)
        return out


class Eyes:
    """Looks at a picture once and answers everything about it. Remembers the last pictures, so that asking again costs nothing."""
    def __init__(self, folder=MODELS, checker=None, remember=64, second=True):
        self.second = Second(folder) if second else None
        self.file = str(Path(folder) / "look.onnx"); net(self.file)
        with np.load(Path(folder) / "look.npz") as s: self.saved = {k: s[k].tolist() if s[k].dtype.kind == "U" or not s[k].ndim else s[k] for k in s.files}
        self.saved["text"] = self.saved["text"].astype(np.float32); self.parts = self.saved["parts"].tolist(); self.checker = checker; self.seen, self.remember = OrderedDict(), remember

    def ready(self):
        if self.checker is None: from student_detect import Checker; self.checker = Checker()
        return self.checker

    @property
    def larger(self): return bool(self.second and self.second.there)         # is the second network asked too?

    @property
    def sure(self): return float(self.second.saved["sure"] if self.larger else self.saved["sure"])       # from which chance on a title is sure

    @property
    def version(self):
        """Vectors from different models cannot be compared, so the index remembers which ones made it."""
        if not hasattr(self, "_version"):
            f = getattr(self.ready(), "file", None); f = f and Path(f if str(f).endswith(".onnx") else MODELS / f"{f}.onnx")
            self._version = hashlib.sha256(b"".join(file_hash(p) for p in (self.file, f) if p and Path(p).exists())).hexdigest()
        return self._version

    def look(self, path, names=False, sure=False):
        """What the network says: theme and crop (vectors for similar pictures), tags and titles (chance of each), whole and part (SigLIP's vectors), and with names=True also names (score of each).
        With sure=True the larger network is asked too, and tags and titles are those of both (for the tags use names=True as well: their descriptions look at the same parts as the names); limits and sure: from which chance on a tag is given and a title is sure.
        ValueError if the file is not a picture."""
        key = hashlib.sha256(Path(path).read_bytes()).hexdigest(); r = self.seen.pop(key, None); x = None; both = sure and self.larger; more = [i for i in self.parts if i < 14] if names else []
        if r is None:
            c = self.ready(); kept = []; found = c.check(path, kept) if getattr(c, "keeps", False) else c.check(path)
            if found["score"] is None: raise ValueError(found["note"])
            im = kept.pop() if kept else open_picture(path, found["frame"]); x = views(im, found["boxes"]); x = np.concatenate([x, tiles(im, only=more)]) if more else x; del im; v, theme, crop, tags, titles = run(self.file, x)
            r = dict(found=found, id=key, theme=unit(theme), crop=unit(crop), tags=tags, titles=titles, limits=self.saved["limits"], sure=self.saved["sure"], whole=v[0], part=v[1], names=None, tiles=v[2:], second=None)
        elif more and not len(r["tiles"]): r["tiles"] = run(self.file, tiles(open_picture(path, r["found"]["frame"]), only=more))[0]
        if names and r["names"] is None: r["names"] = name_scores(np.concatenate([r["whole"][None], *([r["part"][None]] if 14 in self.parts else []), r["tiles"]]), self.saved["text"])
        if both and r["second"] is None: r["second"] = self.second.run(x[:2] if x is not None else views(open_picture(path, r["found"]["frame"]), r["found"]["boxes"]))
        self.seen[key] = r
        while len(self.seen) > self.remember: self.seen.popitem(last=False)
        return {**r, **self.second.join(r)} if both else r


class Similar:
    def __init__(self, eyes=None, db=DB):
        self.eyes = eyes or Eyes(); self.same = self.eyes.saved["same"]; self.version = self.eyes.version; self.path = Path(db); self.path.parent.mkdir(parents=True, exist_ok=True)

    def open(self):
        db = sqlite3.connect(self.path, timeout=30); db.execute("create table if not exists pictures(name text primary key, id text, version text, theme blob, crop blob)"); return db

    def vectors(self, path):
        """Two numpy vectors, theme and crop; compare each kind with a dot product. ValueError if the file is not a picture."""
        r = self.eyes.look(path); return r["theme"], r["crop"]

    def add(self, path, name=None):
        """Puts a picture in the index as `name` (default: its file name). True if it had to be computed."""
        path = Path(path); name = name or path.name; pid = hashlib.sha256(path.read_bytes()).hexdigest(); db = self.open()
        try:
            old = db.execute("select name, theme, crop from pictures where id=? and version=? order by name<>?", (pid, self.version, name)).fetchone()
            if old and old[0] == name: return False
            t, c = old[1:] if old else (v.astype(np.float32).tobytes() for v in self.vectors(path))
            db.execute("insert or replace into pictures values(?,?,?,?,?)", (name, pid, self.version, t, c)); db.commit(); return not old
        finally: db.close()

    def remove(self, name):
        db = self.open()
        try: n = db.execute("delete from pictures where name=?", (name,)).rowcount; db.commit(); return bool(n)
        finally: db.close()

    def names(self):
        db = self.open()
        try: return [r[0] for r in db.execute("select name from pictures order by name")]
        finally: db.close()

    def load(self):
        db = self.open()
        try: rows = db.execute("select name, id, theme, crop from pictures where version=? order by name", (self.version,)).fetchall()
        finally: db.close()
        stack = lambda k: np.frombuffer(b"".join(r[k] for r in rows), np.float32).reshape(len(rows), -1 if rows else 0)
        return [r[0] for r in rows], [r[1] for r in rows], stack(2), stack(3)

    def rank(self, index, pid, theme, crop, n):
        names, ids, T, C = index; score = T @ theme; copy = C @ crop >= self.same; out = []
        for j in np.argsort(-score, kind="stable"):
            if len(out) == n: break
            if copy[j] or ids[j] == pid or any(C[j] @ C[k] >= self.same or ids[j] == ids[k] for k in out): continue
            out.append(j)
        return [dict(name=names[j], score=round(float(score[j]), 3)) for j in out]

    def recommend(self, path, n=8):
        """Best first. Fewer than n only when the index holds too few different pictures."""
        index = self.load(); pid = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        theme, crop = (index[2][index[1].index(pid)], index[3][index[1].index(pid)]) if pid in index[1] else self.vectors(path); return self.rank(index, pid, theme, crop, n)

    def everything(self, n=8):
        index = self.load(); return {name: self.rank(index, index[1][i], index[2][i], index[3][i], n) for i, name in enumerate(index[0])}


class Tagger:
    def __init__(self, eyes=None, people=PEOPLE): self.eyes = eyes or Eyes(); self.saved = s = self.eyes.saved; self.words, self.names, self.kind = s["words"], s["names"], s["kind"]; self.people = Path(people)

    def look(self, path):
        """(probability of each trained tag, score of each name, vector of the part with 奶蛙). ValueError if the file is not a picture."""
        r = self.eyes.look(path, names=True, sure=True); return r["tags"], r["names"], r["part"]

    def tag(self, path):
        r = self.eyes.look(path, names=True, sure=True); p, q, v = r["tags"], r["names"], r["part"]; s = {**self.saved, "limits": r["limits"]}; b = len(BROAD); i = int(p[:b].argmax()); tags, unsure, series = [], [], None
        if p[i] >= s["limits"][i]: tags.append(self.words[i]); series = SERIES[self.words[i]]
        else: unsure += [self.words[j] for j in np.argsort(-p[:b], kind="stable")[:2]]
        for j in np.argsort(-p[b:], kind="stable").tolist():
            if p[b + j] >= s["limits"][b + j]: tags.append(self.words[b + j])
            elif p[b + j] >= FITS: unsure.append(self.words[b + j])
        found = [j for j in np.argsort(-q, kind="stable").tolist() if q[j] >= s["name_limits"][j]]
        # one picture parodies one artwork or character; several brands can be in one picture
        for kind in ("名作", "角色", "品牌"): tags += [self.names[j] for j in found if self.kind[j] == kind][:3 if kind == "品牌" else 1]
        brand = max((j for j in range(len(self.names)) if self.kind[j] == "品牌"), key=lambda j: float(q[j]))
        if any(self.kind[j] == "品牌" for j in found): tags.append(BRAND)
        elif q[brand] >= s["maybe"]: unsure.append(self.names[brand])
        known = [(float(np.dot(v, e["vector"])), e["name"]) for e in self.load_people() if len(e["vector"]) == len(v)]
        if known and max(known)[0] >= s["same_look"]: tags += [max(known)[1]] + [STAR] * (STAR not in tags); unsure = [u for u in unsure if u != STAR]
        return dict(tag=tags, series=series, unsure=unsure)

    def load_people(self): return json.loads(self.people.read_text(encoding="utf-8")) if self.people.exists() else []

    def save_people(self, e): self.people.parent.mkdir(parents=True, exist_ok=True); self.people.write_text(json.dumps(e, ensure_ascii=False), encoding="utf-8")

    def person(self, path, name):
        name = name.strip()
        if not 1 <= len(name) <= 40: raise ValueError("a tag has 1 to 40 characters")
        self.save_people(self.load_people() + [dict(name=name, picture=Path(path).name, vector=[round(float(a), 5) for a in self.look(path)[2]])])


class Collector:
    def __init__(self, eyes=None): self.eyes = eyes or Eyes(); self.saved = self.eyes.saved; self.titles = self.saved["titles"]

    def look(self, path):
        """(score of each title, vector of the picture). ValueError if the file is not a picture."""
        r = self.eyes.look(path, sure=True); return r["titles"], r["whole"]

    def answer(self, p):
        i = np.argsort(-p, kind="stable").tolist(); return dict(title=self.titles[i[0]], sure=bool(p[i[0]] >= self.eyes.sure), next=[self.titles[j] for j in i[1:4] if p[j] >= FITS])

    def collect(self, path): return self.answer(self.look(path)[0])

    def sort(self, looks, least=3):
        """looks: {name: look(path)}. Returns the collections, biggest first, and the names left without one."""
        order = {n: [j for k, j in enumerate(np.argsort(-p, kind="stable").tolist()) if k == 0 or p[j] >= FITS] for n, (p, _) in looks.items()}; keep = set(range(len(self.titles)))
        while True:         # drop the smallest title that is too small, and see where its pictures go
            place = {n: next((j for j in o if j in keep), None) for n, o in order.items()}; count = Counter(j for j in place.values() if j is not None); small = [j for j in count if count[j] < least]
            if not small: break
            keep.discard(min(small, key=lambda j: (count[j], j)))
        out = []
        for j, n in count.most_common():
            mine = sorted((x for x in place if place[x] == j), key=lambda x: -float(looks[x][0][j])); covers = []
            for alike in (self.saved["alike"], 2):       # covers: the surest pictures that do not look the same
                for x in mine:
                    if len(covers) < 3 and x not in covers and all(float(looks[x][1] @ looks[c][1]) < alike for c in covers): covers.append(x)
            out.append(dict(title=self.titles[j], count=n, covers=covers, pictures=mine, unsure=[x for x in mine if float(looks[x][0][j]) < self.eyes.sure]))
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


def run_index(s, folder):
    if not folder.is_dir(): sys.exit(f"not a folder: {folder}")
    files = {f.relative_to(folder).as_posix(): f for f in sorted(folder.rglob("*")) if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in KINDS}
    if not files: sys.exit(f"no pictures in {folder}; the index was left as it is")
    new, failed = 0, 0
    for name, f in files.items():
        try: new += s.add(f, name)
        except (OSError, ValueError) as e: failed += 1; s.remove(name); print(f"FAILED  {f}  {e}")
    gone = [n for n in s.names() if n not in files]
    for n in gone: s.remove(n)
    print(f"{len(files) - failed} pictures in the index: {new} computed now, {len(gone)} removed, {failed} could not be read")
    if failed: sys.exit(1)


def each(files, look):
    """look(file) for every picture; says which ones cannot be read."""
    out, failed = {}, 0
    for f in files:
        try: out[f.name] = look(f)
        except (OSError, ValueError) as e: failed += 1; print(f"FAILED  {f}  {e}")
    return out, failed


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--db", type=Path, default=DB, help="where the index is kept"); p.add_argument("--model", type=Path, default=MODELS, help="folder with look.onnx and look.npz, and second.onnx and second.npz if wanted"); p.add_argument("--quick", action="store_true", help="never ask the second network: less exact, but about 0.7 seconds less for each picture on a slow processor")
    c = p.add_subparsers(dest="do", required=True); c.add_parser("show").add_argument("pictures", type=Path, nargs="+"); c.add_parser("index").add_argument("folder", type=Path)
    for do, arg in (("find", "picture"), ("export", "out")): q = c.add_parser(do); q.add_argument(arg, type=Path); q.add_argument("-n", type=int, default=8)
    m = c.add_parser("manifest"); m.add_argument("folder", type=Path); m.add_argument("out", type=Path)
    m = c.add_parser("sort"); m.add_argument("folder", type=Path); m.add_argument("out", type=Path); m.add_argument("--page", type=Path); m.add_argument("--manifest", type=Path); m.add_argument("--least", type=int, default=3)
    n = c.add_parser("person"); n.add_argument("picture", type=Path, nargs="?"); n.add_argument("name", nargs="?"); n.add_argument("--list", action="store_true"); n.add_argument("--forget", metavar="NAME"); a = p.parse_args(); failed = 0
    if a.do == "person" and (a.list or a.forget):
        old = json.loads(PEOPLE.read_text(encoding="utf-8")) if PEOPLE.exists() else []
        if a.forget: PEOPLE.write_text(json.dumps([e for e in old if e["name"] != a.forget], ensure_ascii=False), encoding="utf-8") if old else None; print(f"forgot {sum(e['name'] == a.forget for e in old)} pictures of {a.forget}")
        else: print("\n".join(f"{e['name']}  {e['picture']}" for e in old) or "no names yet")
        sys.exit()
    if a.do == "person" and not a.name: sys.exit("usage: student_look.py person PICTURE NAME")
    if a.do in ("manifest", "sort"):
        files = pictures(a.folder) if a.folder.is_dir() else []
        if not files: sys.exit(f"no pictures in {a.folder}")
    try: eyes = Eyes(a.model, second=not a.quick)
    except ValueError as e: sys.exit(str(e))
    if a.do in ("index", "find", "export"):
        s = Similar(eyes, a.db)
        if a.do == "index": run_index(s, a.folder)
        elif not s.load()[0]: sys.exit("the index is empty or was made with another model; run: student_look.py index FOLDER")
        elif a.do == "find":
            try: r = s.recommend(a.picture, a.n)
            except (OSError, ValueError) as e: sys.exit(f"{a.picture}: {e}")
            for x in r: print(f"{x['score']:.3f}  {x['name']}")
        else: r = s.everything(a.n); a.out.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8"); print(f"{a.out}: similar pictures for {len(r)} pictures")
    elif a.do == "person":
        try: Tagger(eyes).person(a.picture, a.name)
        except (OSError, ValueError) as e: sys.exit(f"{a.picture}: {e}")
        print(f"pictures that look like {a.picture.name} now get the tag {a.name}")
    elif a.do in ("show", "manifest"):
        t, o = Tagger(eyes), Collector(eyes)
        def line(f):
            r = t.tag(f); k = o.collect(f) if a.do == "show" else None
            print(f"{f.name}  {' '.join('#' + w for w in r['tag']) or '-'}  [{r['series'] or '-'}]" + (f"  unsure: {' '.join(r['unsure'])}" if r["unsure"] else "") + (f"\n    collection: {k['title']}{'' if k['sure'] else ' (unsure)'}" + (f"  also fits: {' '.join(k['next'])}" if k["next"] else "") if k else ""), flush=True); return r
        done, failed = each(a.pictures if a.do == "show" else files, line)
        if a.do == "manifest": a.out.write_text(json.dumps({n: dict(tag=r["tag"], series=r["series"]) for n, r in done.items()}, ensure_ascii=False, indent=1), encoding="utf-8"); print(f"{a.out}: {len(done)} pictures, {sum(bool(r['tag']) for r in done.values())} with tags, {failed} could not be read")
    else:
        old = json.loads(a.manifest.read_text(encoding="utf-8")) if a.manifest and a.manifest.exists() else {}; o = Collector(eyes); looks, failed = each(files, o.look); found, left = o.sort(looks, a.least); a.out.write_text(json.dumps(dict(collections=found, without=left), ensure_ascii=False, indent=1), encoding="utf-8")
        for x in found: print(f"{x['title']}  {x['count']} 项  covers: {', '.join(x['covers'])}")
        print(f"{a.out}: {len(found)} collections, {len(looks) - len(left)} pictures ({sum(len(x['unsure']) for x in found)} unsure), {len(left)} without a collection, {failed} could not be read")
        if a.manifest: title = {n: x["title"] for x in found for n in x["pictures"]}; a.manifest.write_text(json.dumps({**old, **{n: {**old.get(n, {}), "series": title.get(n)} for n in looks}}, ensure_ascii=False, indent=1), encoding="utf-8")
        if a.page: page(a.folder, found, a.page)
    if failed: sys.exit(1)
