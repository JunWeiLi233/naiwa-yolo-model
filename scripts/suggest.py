"""Predicts what somebody is typing in the search bar, like the list under the search bar of Google. Used by search.py, which offers only searches that find a picture.

All of these find 好累: 好, hao, haol, hl, 好l and 累. Nothing is learned about the visitors: how popular a search is, is an estimate of the model in model/suggest.pt (see train_suggest.py).
"""
import json, re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PINYIN = ROOT / "data" / "search_pinyin.json"
ENDING = re.compile("(?<=..)[了啊呀呢吧嘛哦啦]+$")      # 好烦 and 好烦啊 do not both need a place in the list
HAN = re.compile("[\u4e00-\u9fff]")
START, WORD, INSIDE, INITIALS, WHOLE = 6., 5., 1., 4., 2.      # how much it counts that a search begins with what was typed, that one of its English words does, that it has it further on, that only the first letters of its characters fit, and that the last syllable is complete: ha is 哈 rather than 好


class Pinyin:
    def __init__(self, path=PINYIN):
        d = json.loads(Path(path).read_text(encoding="utf-8")); self.said = {c: p for p, cs in d["said"].items() for c in cs}; self.words = {w: p.split() for w, p in d["words"].items()}; self.longest = max(map(len, self.words))

    def __call__(self, text):
        """One syllable for every character: 睡觉了 is [shui, jiao, le]. Other characters stay as they are."""
        out, i = [], 0
        while i < len(text):
            n = next((n for n in range(min(self.longest, len(text) - i), 1, -1) if text[i:i + n] in self.words), 0)
            if n: out += self.words[text[i:i + n]]; i += n
            else: out.append(self.said.get(text[i], text[i])); i += 1
        return out


def follows(typed, text, said):
    """Whether typed can be the beginning of text: 3 when all its syllables are complete, 2 when every syllable but the last is complete, 1 when some are only first letters, 0 when it can not."""
    best, open_ = 0, [(0, 0, 3)]
    while open_:
        i, j, how = open_.pop()
        if i == len(typed): best = max(best, how); continue
        if j == len(text) or how <= best: continue
        if typed[i] == text[j]: open_.append((i + 1, j + 1, how))
        elif HAN.match(text[j]) and typed[i].isascii():
            s = said[j]; n = 0
            while n < len(s) and i + n < len(typed) and typed[i + n] == s[n]: n += 1
            for k in range(1, n + 1):
                if k == len(s): open_.append((i + k, j + 1, how))
                elif i + k == len(typed): open_.append((i + k, j + 1, min(how, 2)))
                elif k == 1 or s[:k] in ("zh", "ch", "sh"): open_.append((i + k, j + 1, 1))
    return best


class Suggester:
    """rows: [{"text": "好累", "likely": 0 to 5, "sha256": [...]}, ...]"""
    def __init__(self, rows, pinyin=None):
        self.pinyin = pinyin or Pinyin(); self.rows = [dict(x, plain=x["text"].replace(" ", "")) for x in rows]
        for x in self.rows: x["said"] = self.pinyin(x["plain"]); x["at"] = [m.start() for m in re.finditer("(?<= )[a-z0-9]", x["text"])]

    def fit(self, typed, plain, x):
        if x["text"].startswith(typed): return START + WHOLE * (typed.isascii() and len(typed) > 2)
        if any(x["text"].startswith(typed, k) for k in x["at"]): return WORD
        how = follows(plain, x["plain"], x["said"])
        if how: return {3: START + WHOLE, 2: START, 1: INITIALS}[how]
        return INSIDE if HAN.search(plain) and plain in x["plain"] else 0.

    def __call__(self, typed, n=8):
        """The n most likely searches for what was typed so far, best first. typed is already clean()."""
        plain = re.sub("[ ']", "", typed)      # a pinyin keyboard shows "hao lei" or "hao'lei"
        if not plain: return []
        found = [(s + x["likely"], -len(x["plain"]), x["text"], x) for x in self.rows for s in [self.fit(typed, plain, x)] if s and x["plain"] != plain]
        out, seen = [], {ENDING.sub("", plain)}
        for *_, x in sorted(found, key=lambda f: f[:3], reverse=True):
            same = ENDING.sub("", x["plain"])
            if same not in seen: seen.add(same); out.append(x)
            if len(out) == n: break
        return out
