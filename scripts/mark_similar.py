"""A page where a person marks which 相似图片 suggestions are right or wrong. The answers show how good the model is; train_similar.py does not read them yet.

usage: mark_similar.py FOLDER [--port 8766]      FOLDER is the one given to "similar.py index"
       mark_similar.py FOLDER --score            only prints the result so far

Each screen shows one picture and its suggestions. Click the wrong ones, then press Enter: the others count as right.
Answers are kept in review/similar_marks.db and belong to the picture itself, so they survive renaming and a new model.
"""
import argparse, json, sqlite3, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from gallery_check import ROOT, open_picture
from similar import DB, Similar

MARKS = ROOT / "review" / "similar_marks.db"
SHOWN, FIRST = 8, 5     # suggestions on a screen, and how many of them the score counts


def database(path):
    path.parent.mkdir(parents=True, exist_ok=True); db = sqlite3.connect(path, timeout=30); db.row_factory = sqlite3.Row
    db.execute("""create table if not exists marks(picture text, other text, picture_name text, other_name text, place int, score real, right int, version text, marked real, primary key(picture, other))""")
    return db


class Marking:
    def __init__(self, folder, similar, marks=MARKS):
        self.similar, self.marks, index = similar, marks, similar.load(); there = [i for i, n in enumerate(index[0]) if (folder / n).is_file()]
        if not there: sys.exit(f"no indexed pictures in {folder}; run: similar.py index {folder}")
        self.index = names, ids, theme, crop = [index[0][i] for i in there], [index[1][i] for i in there], index[2][there], index[3][there]
        self.at = {p: i for i, p in reversed(list(enumerate(ids)))}; self.file = {p: folder / names[i] for p, i in self.at.items()}; self.lists = {}
        self.order = []     # by contents, which is as good as shuffled, so the first answers are already a fair sample; copies are asked once
        for p in sorted(self.at):
            if not self.order or (crop[[self.at[q] for q in self.order]] @ crop[self.at[p]]).max() < similar.same: self.order.append(p)

    def suggestions(self, p):
        if p not in self.lists:
            names, ids, theme, crop = self.index; i = self.at[p]; place = {n: j for j, n in enumerate(names)}
            self.lists[p] = [dict(id=ids[place[r["name"]]], **r) for r in self.similar.rank(self.index, p, theme[i], crop[i], SHOWN)]
        return self.lists[p]

    def screen(self, p):
        db = database(self.marks)
        try: old = {r["other"]: bool(r["right"]) for r in db.execute("select other, right from marks where picture=?", (p,))}
        finally: db.close()
        return dict(id=p, name=self.index[0][self.at[p]], others=[dict(s, right=old.get(s["id"])) for s in self.suggestions(p)])

    def save(self, p, wrong):
        """Replaces the answers for the suggestions on the screen; earlier answers about other pictures stay."""
        db = database(self.marks); now = time.time()
        try:
            with db:
                db.execute("update marks set place=null where picture=?", (p,))      # no longer on the screen, so not part of the score
                db.executemany("insert or replace into marks values(?,?,?,?,?,?,?,?,?)", [(p, s["id"], self.index[0][self.at[p]], s["name"], k + 1, s["score"], s["id"] not in wrong, self.similar.version, now) for k, s in enumerate(self.suggestions(p))])
        finally: db.close()

    def state(self):
        """Pictures done, and the score of the model in use: answers about an older model's suggestions do not count for it."""
        db = database(self.marks)
        try: rows = db.execute("select picture, sum(right) good, count(*) n from marks where version=? and place<=? group by picture", (self.similar.version, FIRST)).fetchall()
        finally: db.close()
        good = [r["good"] for r in rows if r["picture"] in self.at]
        return dict(order=self.order, done=[r["picture"] for r in rows if r["picture"] in self.at], first=FIRST, average=sum(good) / len(good) if good else None, full=sum(g == FIRST for g in good))


def handler(marking, port):
    page = (Path(__file__).parent / "mark_similar.html").read_bytes(); hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass

        def send(self, code, body, kind="application/json", cache="no-store"):
            if not isinstance(body, bytes): body = json.dumps(body).encode()
            self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache); self.end_headers(); self.wfile.write(body)

        def local(self):    # other websites open in the same browser must not reach this page
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in hosts and (origin is None or urlparse(origin).netloc in hosts): return True
            self.send(403, {"error": "local use only"}); return False

        def do_GET(self):
            if not self.local(): return
            u = urlparse(self.path); p = parse_qs(u.query).get("id", [""])[0]
            if u.path == "/": return self.send(200, page, "text/html; charset=utf-8")
            if u.path == "/state": return self.send(200, marking.state())
            if p in marking.at and u.path == "/screen": return self.send(200, marking.screen(p))
            if p in marking.at and u.path == "/picture":
                try: im = open_picture(marking.file[p])
                except Exception: return self.send(404, {"error": "picture cannot be opened"})
                im.thumbnail((700, 700)); out = BytesIO(); im.save(out, "JPEG", quality=88)
                return self.send(200, out.getvalue(), "image/jpeg", "private, max-age=3600")
            self.send(404, {"error": "not found"})

        def do_POST(self):
            if not self.local(): return
            try: d = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 100_000))); p, wrong = d["id"], set(d["wrong"])
            except (ValueError, KeyError, TypeError): return self.send(400, {"error": "bad request"})
            if self.path != "/save" or not isinstance(p, str) or p not in marking.at or not wrong <= {s["id"] for s in marking.suggestions(p)}: return self.send(400, {"error": "bad request"})
            marking.save(p, wrong); self.send(200, marking.state())
    return H


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path); p.add_argument("--port", type=int, default=8766); p.add_argument("--score", action="store_true")
    p.add_argument("--db", type=Path, default=DB, help="the index"); p.add_argument("--marks", type=Path, default=MARKS, help="where the answers are kept"); a = p.parse_args()
    m = Marking(a.folder, Similar(a.db), a.marks)
    if a.score:
        s = m.state(); n = len(s["done"]); print(f"{n} pictures marked" + (f": {s['average']:.2f} of the first {FIRST} right, all {FIRST} right for {s['full'] / n:.0%}" if n else "")); sys.exit()
    print(f"marking page: http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    try: ThreadingHTTPServer(("127.0.0.1", a.port), handler(m, a.port)).serve_forever()
    except KeyboardInterrupt: pass
