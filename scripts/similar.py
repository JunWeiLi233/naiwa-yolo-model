"""相似图片: which gallery pictures are most like this one? Goes by pose, expression, outfit, props and scene.

usage: similar.py index FOLDER                 makes the index hold exactly the pictures in FOLDER; run it again after changes
       similar.py find PICTURE [-n 8]          similar pictures for any picture, in the index or not
       similar.py export OUT.json [-n 8]       similar pictures for every indexed picture, ready for a website

Copies of the picture itself (re-uploads, screenshots, crops) are left out, and so are copies of a picture already in the list.
From a website: s = Similar(); s.add("new.jpg"); s.recommend("new.jpg") returns [{"name": ..., "score": ...}, ...], best first.
"""
import argparse, hashlib, json, sqlite3, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from gallery_check import CONFIG, KINDS, ROOT, Checker, open_picture

MODEL = ROOT / "model" / "similar.pt"
DB = ROOT / "review" / "similar.db"
SIDE = 224      # both views of a picture are resized to this square
SHARED = 8      # DINOv2 layers used by both halves of the model


class Block(torch.nn.Module):
    def __init__(self, d, heads):
        super().__init__(); L = torch.nn.Linear
        self.heads, self.norm1, self.norm2 = heads, torch.nn.LayerNorm(d, 1e-6), torch.nn.LayerNorm(d, 1e-6)
        self.q, self.k, self.v, self.o, self.fc1, self.fc2 = L(d, d), L(d, d), L(d, d), L(d, d), L(d, 4 * d), L(4 * d, d)
        self.scale1, self.scale2 = torch.nn.Parameter(torch.ones(d)), torch.nn.Parameter(torch.ones(d))

    def forward(self, x):
        b, n, d = x.shape; y = self.norm1(x); q, k, v = (f(y).view(b, n, self.heads, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        x = x + self.scale1 * self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d))
        return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class Net(torch.nn.Module):
    """DINOv2 (small: d = 384, base: d = 768) whose last layers exist twice: as downloaded, and tuned on 奶蛙 themes. Input: (pictures, 2 views, 3, SIDE, SIDE), values 0 to 255."""
    def __init__(self, d=384, out=256):
        super().__init__(); self.cls = torch.nn.Parameter(torch.zeros(1, 1, d)); self.pos = torch.nn.Parameter(torch.zeros(1, 257, d))
        self.patch = torch.nn.Conv2d(3, d, 14, 14); self.blocks = torch.nn.ModuleList(Block(d, d // 64) for _ in range(12)); self.norm = torch.nn.LayerNorm(d, 1e-6)
        self.tuned = torch.nn.ModuleList(Block(d, d // 64) for _ in range(12 - SHARED)); self.tuned_norm = torch.nn.LayerNorm(d, 1e-6)
        self.register_buffer("mean", torch.zeros(4 * d)); self.head = torch.nn.Linear(4 * d, out, bias=False); self.tuned_head = torch.nn.Linear(4 * d, out)

    def early(self, x):
        """(views, 257, d) after the shared layers."""
        x = (x / 255 - x.new_tensor([.485, .456, .406]).view(3, 1, 1)) / x.new_tensor([.229, .224, .225]).view(3, 1, 1)
        x = self.patch(x).flatten(2).transpose(1, 2); x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1) + self.pos
        for b in self.blocks[:SHARED]: x = b(x)
        return x

    @staticmethod
    def merge(x):
        """Averages every 2 by 2 neighbouring places, which makes the tuned layers four times faster."""
        n, _, d = x.shape; return torch.cat([x[:, :1], x[:, 1:].reshape(n, 8, 2, 8, 2, d).mean((2, 4)).flatten(1, 2)], 1)

    @staticmethod
    def summary(x, blocks, norm):
        """(pictures, 4 d): the overall and the average vector of both views."""
        for b in blocks: x = b(x)
        x = norm(x); return torch.cat([F.normalize(x[:, 0], dim=1), F.normalize(x[:, 1:].mean(1), dim=1)], 1).view(len(x) // 2, -1)

    def plain(self, x): return self.summary(x, self.blocks[SHARED:], self.norm)
    def themes(self, x, drop=0.): return F.dropout(self.summary(x, self.tuned, self.tuned_norm) - self.mean, drop, self.training)      # x: merged

    def forward(self, x):
        """(theme vector for "similar", crop vector for "same picture"), both of length 1."""
        x = self.early(x.flatten(0, 1)); f = self.plain(x); d = self.cls.shape[-1]
        theme = torch.cat([F.normalize(self.head(f - self.mean), dim=1), F.normalize(self.tuned_head(self.themes(self.merge(x))), dim=1)], 1) / 2 ** .5
        return theme, f[:, 2 * d:3 * d]


def views(im, boxes):
    """The whole picture and the part with 奶蛙 in it. boxes: [x0, y0, x1, y1, confidence] as fractions of the picture."""
    sure = [b for b in boxes if b[4] >= .25] or sorted(boxes, key=lambda b: -b[4])[:1]; crop = im
    if sure:
        w, h = im.size; x0, y0, x1, y1 = min(b[0] for b in sure) * w, min(b[1] for b in sure) * h, max(b[2] for b in sure) * w, max(b[3] for b in sure) * h
        m = .04 * max(x1 - x0, y1 - y0); crop = im.crop((int(max(0, x0 - m)), int(max(0, y0 - m)), int(min(w, x1 + m)), int(min(h, y1 + m))))
    return torch.stack([torch.from_numpy(np.array(v.resize((SIDE, SIDE), Image.BICUBIC))).permute(2, 0, 1) for v in (im, crop)])


class Similar:
    def __init__(self, db=DB, model=MODEL, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        saved = torch.load(model, map_location="cpu", weights_only=True); self.same = saved["same"]
        self.net = Net(saved["net"]["cls"].shape[-1]); self.net.load_state_dict({k: v.float() for k, v in saved["net"].items()}); self.net.eval().to(self.device)
        self.checker = Checker(); self.checker.model.overrides["device"] = self.device
        # vectors from different models cannot be compared, so the index remembers which ones made it
        self.version = hashlib.sha256(b"".join(hashlib.sha256(Path(p).read_bytes()).digest() for p in (model, ROOT / CONFIG["weights"]))).hexdigest()
        self.path = Path(db); self.path.parent.mkdir(parents=True, exist_ok=True)

    def open(self):
        db = sqlite3.connect(self.path, timeout=30)
        db.execute("create table if not exists pictures(name text primary key, id text, version text, theme blob, crop blob)")
        return db

    @torch.no_grad()
    def vectors(self, path):
        """Two numpy vectors, theme and crop; compare each kind with a dot product. ValueError if the file is not a picture."""
        r = self.checker.check(path)
        if r["score"] is None: raise ValueError(r["note"])
        theme, crop = self.net(views(open_picture(path, r["frame"]), r["boxes"])[None].to(self.device).float())
        return theme[0].cpu().numpy(), crop[0].cpu().numpy()

    def add(self, path, name=None):
        """Puts a picture in the index as `name` (default: its file name). True if it had to be computed."""
        path = Path(path); name = name or path.name; pid = hashlib.sha256(path.read_bytes()).hexdigest(); db = self.open()
        try:
            old = db.execute("select name, theme, crop from pictures where id=? and version=? order by name<>?", (pid, self.version, name)).fetchone()
            if old and old[0] == name: return False
            t, c = old[1:] if old else (v.astype(np.float32).tobytes() for v in self.vectors(path))
            db.execute("insert or replace into pictures values(?,?,?,?,?)", (name, pid, self.version, t, c)); db.commit()
            return not old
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
        theme, crop = (index[2][index[1].index(pid)], index[3][index[1].index(pid)]) if pid in index[1] else self.vectors(path)
        return self.rank(index, pid, theme, crop, n)

    def everything(self, n=8):
        index = self.load(); return {name: self.rank(index, index[1][i], index[2][i], index[3][i], n) for i, name in enumerate(index[0])}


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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=DB, help="where the index is kept")
    c = p.add_subparsers(dest="do", required=True)
    c.add_parser("index").add_argument("folder", type=Path)
    for do, arg in (("find", "picture"), ("export", "out")): q = c.add_parser(do); q.add_argument(arg, type=Path); q.add_argument("-n", type=int, default=8)
    a = p.parse_args(); s = Similar(a.db)
    if a.do == "index": run_index(s, a.folder)
    elif not s.load()[0]: sys.exit("the index is empty or was made with another model; run: similar.py index FOLDER")
    elif a.do == "find":
        try: r = s.recommend(a.picture, a.n)
        except (OSError, ValueError) as e: sys.exit(f"{a.picture}: {e}")
        for x in r: print(f"{x['score']:.3f}  {x['name']}")
    else:
        r = s.everything(a.n); a.out.write_text(json.dumps(r, ensure_ascii=False, indent=1)); print(f"{a.out}: similar pictures for {len(r)} pictures")
