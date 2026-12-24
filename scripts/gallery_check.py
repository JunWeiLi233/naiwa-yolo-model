"""Does an uploaded picture contain 奶蛙? Answers yes, no or unsure; a person decides the unsure ones.

usage: gallery_check.py check PICTURE_OR_FOLDER...    answers each picture and adds it to the review list
       gallery_check.py review [--port 8765]          opens the review page, where a person decides or corrects
       gallery_check.py export FOLDER                 makes FOLDER hold every accepted picture; run it again after corrections

A person's answer always wins, and checking the same picture again never erases it.
From a website: Checker().check_and_save(path) returns {"id": ..., "answer": "yes" | "no" | "unsure", ...} and puts the
picture on the review list. Checker().check(path) only answers; nobody will see its unsure pictures.
"""
import argparse, hashlib, json, shutil, sqlite3, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.load(open(ROOT / "model" / "gallery.json"))   # model file and the two limits, chosen on validation pictures
KINDS = {".jpg", ".jpeg", ".jfif", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".avif", ".heic", ".heif"}
DB = ROOT / "review" / "pictures.db"    # answers; a copy of every checked picture is kept beside it
FRAMES = 8                              # an animation is checked at this many moments and the surest one counts
# final answer: the person's if there is one, otherwise the model's
FINAL = "coalesce(human, auto)"


def frames(path):
    from PIL import Image
    with Image.open(path) as im: n = getattr(im, "n_frames", 1)
    return sorted({round(i * (n - 1) / (FRAMES - 1)) for i in range(FRAMES)})


def open_picture(path, frame=0):
    from PIL import Image, ImageOps
    with Image.open(path) as im:
        if frame: im.seek(frame)
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "P"):      # see-through parts become white, as on a web page
            im = im.convert("RGBA"); white = Image.new("RGBA", im.size, "white"); im = Image.alpha_composite(white, im)
        return im.convert("RGB")


def answer(score, low=CONFIG["low"], high=CONFIG["high"]):
    return "yes" if score >= high else "no" if score < low else "unsure"


class Checker:
    def __init__(self, weights=ROOT / CONFIG["weights"]):
        from ultralytics import YOLO
        self.model = YOLO(weights)

    def check(self, path):
        """A picture that cannot be opened is unsure, never silently accepted or refused."""
        score, frame, b = -1.0, 0, None
        try:
            for i in frames(path):
                q = self.model.predict(open_picture(path, i), conf=0.01, imgsz=640, verbose=False)[0].boxes
                c = float(q.conf.max()) if len(q) else 0.0
                if c > score: score, frame, b = c, i, q
        except Exception as e: return dict(answer="unsure", score=None, boxes=[], frame=0, note=f"could not open: {type(e).__name__}")
        boxes = [[*(round(v, 4) for v in xyxy), round(c, 3)] for xyxy, c in zip(b.xyxyn.tolist(), b.conf.tolist()) if c >= CONFIG["low"]]
        return dict(answer=answer(score), score=round(score, 4), boxes=boxes, frame=frame, note="")

    def check_and_save(self, path, db_path=DB):
        """The answer after any correction by a person; `human` is None until somebody decides."""
        db = database(Path(db_path))
        try: return save(db, Path(path), self)
        finally: db.close()


def database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=30, factory=type("Database", (sqlite3.Connection,), {})); db.row_factory = sqlite3.Row
    db.executescript("""
        create table if not exists pictures(id text primary key, name text, file text, auto text, score real, boxes text, frame int, note text, human text, checked real, decided real);
        create table if not exists exported(folder text, name text, primary key(folder, name));""")
    db.kept = path.parent / f"{path.stem}_pictures"; db.kept.mkdir(exist_ok=True)
    return db


def save(db, path, checker):
    """Checks a kept copy named after its contents, so a reused file name can never swap the picture being judged."""
    data = path.read_bytes(); sha = hashlib.sha256(data).hexdigest()
    old = db.execute("select file from pictures where id=?", (sha,)).fetchone()
    kept = db.kept / (old["file"] if old else sha + path.suffix.lower())
    if not kept.is_file(): kept.write_bytes(data)
    r = checker.check(kept)
    db.execute("""insert into pictures(id, name, file, auto, score, boxes, frame, note, checked) values(?,?,?,?,?,?,?,?,?)
        on conflict(id) do update set name=excluded.name, auto=excluded.auto, score=excluded.score, boxes=excluded.boxes, frame=excluded.frame, note=excluded.note, checked=excluded.checked""",
        (sha, path.name, kept.name, r["answer"], r["score"], json.dumps(r["boxes"]), r["frame"], r["note"], time.time()))
    db.commit()
    human = db.execute("select human from pictures where id=?", (sha,)).fetchone()["human"]
    return {**r, "id": sha, "model": r["answer"], "human": human, "answer": human or r["answer"]}


def run_check(db, inputs):
    files, skipped, failed = [], [], []
    for p in map(Path, inputs):
        if p.is_dir():
            for f in sorted(f for f in p.rglob("*") if f.is_file() and not f.name.startswith(".")): (files if f.suffix.lower() in KINDS else skipped).append(f)
        elif p.is_file(): files.append(p)
        else: sys.exit(f"not found: {p}")
    if not files and not skipped: sys.exit("no pictures found")
    checker, n = Checker() if files else None, dict(yes=0, no=0, unsure=0)
    for f in files:
        try: r = save(db, f, checker)
        except OSError as e: failed.append(f); print(f"FAILED        {f}  {e.strerror}"); continue
        n[r["answer"]] += 1
        score = "  -  " if r["score"] is None else f"{r['score']:.3f}"
        print(f"{r['model']:<7}{score}  {f}{'  ' + r['note'] if r['note'] else ''}{f'  (a person said {r["human"]})' if r['human'] else ''}")
    for f in skipped: print(f"SKIPPED       {f}  not a known picture type; name the file itself to check it anyway")
    print(f"\n{len(files) - len(failed)} pictures: {n['yes']} yes, {n['no']} no, {n['unsure']} waiting for a person; {len(skipped)} skipped, {len(failed)} could not be read")
    if failed: sys.exit(1)


def export(db, folder):
    folder.mkdir(parents=True, exist_ok=True); key = str(folder.resolve())
    want = {f"{Path(r['name']).stem}_{r['id'][:8]}{Path(r['file']).suffix}": db.kept / r["file"] for r in db.execute(f"select * from pictures where {FINAL}='yes'")}
    old = {r["name"] for r in db.execute("select name from exported where folder=?", (key,))} - set(want)
    for name in old: (folder / name).unlink(missing_ok=True)      # only files this command wrote earlier
    for name, src in want.items(): shutil.copy2(src, folder / name)
    db.execute("delete from exported where folder=?", (key,)); db.executemany("insert into exported values(?,?)", [(key, n) for n in want]); db.commit()
    waiting = db.execute(f"select count(*) from pictures where {FINAL}='unsure'").fetchone()[0]
    print(f"{folder} holds {len(want)} accepted pictures; {len(old)} no longer accepted removed; {waiting} still waiting for a person")


def handler(db_path, port):
    page = (Path(__file__).parent / "review.html").read_bytes()
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def send(self, code, body, kind="application/json"):
            if not isinstance(body, bytes): body = json.dumps(body).encode()
            self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)

        def local(self):    # other websites open in the same browser must not reach this page
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in hosts and (origin is None or urlparse(origin).netloc in hosts): return True
            self.send(403, {"error": "local use only"}); return False

        def do_GET(self):
            if not self.local(): return
            u = urlparse(self.path); q = parse_qs(u.query)
            if u.path == "/": return self.send(200, page, "text/html; charset=utf-8")
            db = database(db_path)
            try:
                if u.path == "/list":
                    rows = db.execute(f"select id, name path, auto, score, boxes, note, human, {FINAL} final from pictures order by abs(coalesce(score, 0.5) - 0.5), id").fetchall()
                    return self.send(200, [{**dict(r), "boxes": json.loads(r["boxes"])} for r in rows])
                if u.path == "/picture":
                    r = db.execute("select file, frame from pictures where id=?", (q.get("id", [""])[0],)).fetchone()
                    try: im = open_picture(db.kept / r["file"], r["frame"])
                    except Exception: return self.send(404, {"error": "picture cannot be opened"})
                    im.thumbnail((1200, 1200)); out = BytesIO(); im.save(out, "JPEG", quality=88)
                    return self.send(200, out.getvalue(), "image/jpeg")
            finally: db.close()
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if not self.local(): return
            try: d = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0)))); pid, human = d["id"], d["human"]
            except (ValueError, KeyError, TypeError): return self.send(400, {"error": "bad request"})
            if self.path != "/decide" or human not in ("yes", "no", None) or not isinstance(pid, str): return self.send(400, {"error": "bad request"})
            db = database(db_path)
            try:
                n = db.execute("update pictures set human=?, decided=? where id=?", (human, time.time() if human else None, pid)).rowcount; db.commit()
            finally: db.close()
            self.send(200 if n else 404, {"changed": n})
    return H


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--db", type=Path, default=DB, help="where answers are kept")
    s = p.add_subparsers(dest="do", required=True)
    s.add_parser("check").add_argument("inputs", nargs="+")
    s.add_parser("review").add_argument("--port", type=int, default=8765)
    s.add_parser("export").add_argument("folder", type=Path)
    a = p.parse_args()
    if a.do == "check": run_check(database(a.db), a.inputs)
    elif a.do == "export": export(database(a.db), a.folder)
    else:
        database(a.db).close(); print(f"review page: http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
        try: ThreadingHTTPServer(("127.0.0.1", a.port), handler(a.db, a.port)).serve_forever()
        except KeyboardInterrupt: pass
