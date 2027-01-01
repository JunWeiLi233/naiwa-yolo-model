"""搜索 on a weak computer: does what search.py does, with a small model that learned from the large one. Needs only: pip install onnxruntime numpy pillow

usage: student_search.py index PARAGRAPHS.json... [--pictures FOLDER]     reads the paragraphs that can be found; run it again after changes
                                                         with FOLDER, the results also have the SHA-256 of each picture file, by which naiwa-archive finds it
       student_search.py find WORDS... [-n 8]           the best pictures for these words, each with its paragraph
       student_search.py serve [--port 8770] [--pictures FOLDER]     a page to try it, GET /search?q=...&n=8 and GET /suggest?q=...&n=8 for a website

The files, the results and the answers over HTTP are the same as those of search.py, which explains PARAGRAPHS. Only the index is another one: review/student_search_index.npz
From a website: s = Searcher(); s.find("下雨天") returns [{"name", "score", "text", "part"}, ...], best first; s.suggest("hao") returns [{"text": "好累", "sha256": [...]}, ...]
The rules (FEELING, SAYING, OTHER ...) are copies of those in search.py. When you change one there, change it here too: "train_student_search.py same" says whether they agree.
"""
import argparse, functools, hashlib, json, re, sys, unicodedata
from pathlib import Path

import numpy as np

from student_core import MODELS, ROOT, net, run
from suggest import Suggester

MODEL = MODELS / "search.onnx"      # one file: the network, its words, and the limits and weights that belong to it
INDEX = ROOT / "review" / "student_search_index.npz"
TYPED = ROOT / "data" / "search_typed.json"
WORD, WHOLE = 128, 256      # size of the vector of one word, and of a whole text
LONG = 224                  # words and characters read of a paragraph
LONGEST = 80                # the website cuts what is typed after this many characters
MOST = 200                  # results that one request can ask for
SAID, MEANT, NEAR = 15., 17., .7     # explained in search.py. These are the limits of the large model; the small one has its own in its file
OFFERED = 8                 # the longest search in Chinese characters that is offered while somebody types
UNASKED = re.compile("(?<!抱)胸|奶子|奶蛋|蛙奶|内裤|内衣|屁股|拉屎|坨屎|牛逼|sexy|butt|naked")      # can be searched, but is not offered to somebody who did not type it
FOUND = 30                  # so many of its pictures are remembered for each of them
SHORT = 5                   # with fewer characters (an English word counts as 2) nothing is guessed: such guesses were right only one time in three
LONGER, SPREAD = 8, 1.5      # so many characters or English words describe one picture well enough: then the paragraph decides, and results have to be this close to the best
EMOJI = {"😂": "笑死", "🤣": "笑死", "😄": "开心", "😀": "开心", "😆": "大笑", "😁": "咧嘴笑", "😊": "微笑", "🙂": "微笑", "😭": "大哭", "😢": "流泪", "😞": "难过", "😔": "难过", "😡": "生气", "😠": "生气", "🤬": "愤怒", "😱": "尖叫", "😨": "害怕",
         "😮": "震惊", "😲": "震惊", "😍": "喜欢", "🥰": "喜欢", "😘": "亲亲", "❤": "爱心", "😎": "墨镜", "🤔": "疑惑", "🙄": "白眼", "😏": "坏笑", "😴": "睡觉", "💤": "睡觉", "🥱": "困", "🤮": "恶心", "🤢": "恶心", "😜": "吐舌头", "😛": "吐舌头",
         "🙏": "祈祷", "👍": "点赞", "✌": "比耶", "👋": "挥手", "💪": "肌肉", "🤡": "小丑", "👻": "鬼", "💩": "便便", "🐸": "青蛙", "🐱": "猫", "🐶": "狗", "🐰": "兔子", "🐔": "鸡", "🎄": "圣诞节", "🎅": "圣诞老人", "🎂": "生日蛋糕",
         "🎉": "庆祝", "🌧": "下雨", "☔": "下雨", "❄": "雪", "🔥": "火", "🌊": "海浪", "🌹": "玫瑰", "🌻": "向日葵", "🍺": "啤酒", "🍻": "干杯", "☕": "咖啡", "🍜": "面条", "🍉": "西瓜", "🎤": "唱歌", "🎧": "耳机", "💃": "跳舞", "🏃": "跑步", "⚽": "足球", "🏀": "篮球"}


# 好累, 累死了 and 累成狗 all mean 累: only that word has to be in the text of a picture. Without this, 累成狗 finds a laughing dog
FEELING = dict.fromkeys("饿累疼痛酸穷丑惨羞晕渴冻笑哭") | {"困": "困(?![难惑境扰住])", "烦": "(?<!麻)烦", "忙": "(?<!帮)忙", "怕": "怕|吓|惊恐", "吓": "怕|吓|惊恐", "气": "生气|气死(?!你)|气炸|气鼓|气到|气坏|气疯|愤怒|发火|红温",
                                                        "热": "好热|热死|热化|热到|热疯|炎热|怕热|避暑|中暑", "冷": "好冷|冷死|很冷|天冷|寒冷|怕冷|冻"}      # where the word also has other meanings, what to look for
VERY = re.compile(rf"(?:我|害|真|好|太|很|超|超级|有点|快|快要|要)*([{''.join(FEELING)}])(?:死我了|死了|死我|死|成狗了?|炸了|坏了|坏我了|极了|爆了|到爆|惨了|得要命|得不行|了|啊|呀)*")
OTHER = set("风车 秘书 热狗 单身狗 落汤鸡 炸鸡 吃炸鸡 摸鱼 牛马 一字马 杀马特 刘海 长刘海 齐刘海 人山人海 口水 流口水 泪水 水花 发火 侧面 水面 海面 路面 地面 桌面 电脑桌面 界面 来电界面 面对面 后面 正面".split())      # 狗 finds 小狗, but not these
VERB = re.compile("^[打吃喝玩穿戴拿骑弹](?=..)")       # 打篮球 is answered by a picture with a 篮球, when there is no better one
SAYING = {"笑不活了": "笑死", "笑发财了": "笑死", "疑问": "疑惑", "拜拜": "再见", "破大防了": "破防", "裂开了": "崩溃", "我裂开了": "崩溃"}      # other ways to say it; add those that visitors use
SMALL = re.compile("^(?:我|好|太|真|很|超)+(?=..)|(?<=..)[了啊呀呢吧嘛哦啦]+$")      # 没钱了 is 没钱
ABOUT = re.compile("的?(?:奶蛙|表情包?|动图|图片|照片|梗图|配图)的?")      # every picture here is one of these: 奶蛙睡觉 and 睡觉的图片 are 睡觉
DOG = re.compile("(?<=[饿累困冷热烦气忙穷冻])成狗")


def clean(text, simple):
    """The same text whatever keyboard it came from: full-width and traditional characters, capitals, common emoji."""
    for k, v in EMOJI.items(): text = text.replace(k, f" {v} ")
    text = unicodedata.normalize("NFKC", text).lower(); return re.sub(r"\s+", " ", "".join(simple.get(c, c) for c in text)).strip()


def passage(x):
    """The text of a picture that the model reads."""
    return " ".join(p for p in (x.get("zh"), " ".join([*x.get("tag", []), *([x["series"]] if x.get("series") else [])]), x.get("en"), "；".join(x.get("also", []))) if p)


class Splitter:
    """Splits a text into the words, parts of words and characters that the model knows. Agrees exactly with BertWordPieceTokenizer(lowercase=True) of the package tokenizers.

    signs: the characters that package leaves out ("gone"), takes off a letter ("marks") and sets apart ("points"), each as first, last, first, last ... of a range. Python knows newer characters and would differ."""
    SPECIAL = re.compile(r"(\[(?:UNK|SEP|CLS|PAD|MASK)\])"); LONGEST_WORD = 100
    CHINESE = [(0x3400, 0x4dbf), (0x4e00, 0x9fff), (0xf900, 0xfaff), (0x20000, 0x2a6df), (0x2a700, 0x2b81f), (0x2b920, 0x2ceaf), (0x2f800, 0x2fa1f)]

    def __init__(self, vocab, signs):
        self.at = {w: i for i, w in enumerate(vocab)}; self.gone, self.marks, self.points = ([*zip(signs[k][::2], signs[k][1::2])] for k in ("gone", "marks", "points")); self.unknown, self.first, self.last = (self.at[k] for k in ("[UNK]", "[CLS]", "[SEP]")); self.sign = functools.lru_cache(1 << 16)(self.sign)

    def sign(self, c):
        """What becomes of one character: its letters, and for each whether it goes on with the word (0), stands alone (1) or ends the word (2)."""
        def among(x, ranges): return any(a <= ord(x) <= b for a, b in ranges)
        if among(c, self.gone): return ()
        if c.isspace(): return ((" ", 2),)
        out = [(y, 2 if y.isspace() else 1 if among(y, self.points) else 0) for x in unicodedata.normalize("NFD", c) if not among(x, self.marks) for y in x.lower()]
        return ((" ", 2), *out, (" ", 2)) if among(c, self.CHINESE) else tuple(out)

    def words(self, text):
        """Lists of (letter, place in the text)."""
        word = []
        for i, c in enumerate(text):
            for x, how in self.sign(c):
                if how and word: yield word; word = []
                if how == 0: word.append((x, i))
                elif how == 1: yield [(x, i)]
        if word: yield word

    def __call__(self, text):
        """The numbers of the words, and where each begins and ends in the text."""
        ids, places, start = [self.first], [(0, 0)], 0
        for piece in self.SPECIAL.split(text):
            if self.SPECIAL.fullmatch(piece): ids.append(self.at[piece]); places.append((start, start + len(piece)))
            else:
                for word in self.words(piece):
                    letters = "".join(x for x, _ in word); got, i, n = [], 0, len(letters)
                    while i < n and n <= self.LONGEST_WORD:     # always the longest known part
                        k = next((k for k in range(n, i, -1) if ("##" if i else "") + letters[i:k] in self.at), 0)
                        if not k: break
                        got.append((self.at[("##" if i else "") + letters[i:k]], (word[i][1], word[k - 1][1] + 1))); i = k
                    if i < n or not got: got = [(self.unknown, (word[0][1], word[-1][1] + 1))]
                    for a, (b, e) in got: ids.append(a); places.append((start + b, start + e))
            start += len(piece)
        return [*ids, self.last], [*places, (0, 0)]


def pieces(text):
    """Single and neighbouring Chinese characters, English words and numbers."""
    out = set(re.findall(r"[a-z0-9]{2,}", text))
    for run in re.findall(r"[\u4e00-\u9fff]+", text): out |= {run[i:i + 2] for i in range(len(run) - 1)} | set(run)
    return out


def places(sets):
    """{piece: the numbers of the sets that have it}"""
    out = {}
    for i, g in enumerate(sets):
        for x in g or (): out.setdefault(x, []).append(i)
    return {x: np.array(i) for x, i in out.items()}


class Letters:
    """Plain comparison of characters, for names and rare words that the model has never read."""
    def __init__(self, texts): self.has = places(map(pieces, texts)); self.count = len(texts); self.rare = {g: np.log(1 + self.count / len(i)) for g, i in self.has.items()}; self.most = np.log(1 + 2 * self.count)

    def score(self, q):
        """Share of the typed pieces, rare ones counting more, that each paragraph contains: 0 to 1."""
        out = np.zeros(self.count); total = 0.
        for x in pieces(q):
            w = self.rare.get(x, self.most) * (1. if len(x) > 1 else .3); total += w
            if x in self.has: out[self.has[x]] += w
        return (out / (total or 1)).astype(np.float32)


def facts(s, texts, pictures):
    """What estimate() knows of each search: its meaning, its length and how many pictures it finds."""
    size = np.array([[float(t.isascii()), *(float(len(t.split()) if t.isascii() else len(t)) == k for k in range(1, 7))] for t in texts], np.float32); return np.concatenate([s.vectors(texts), size, np.log1p(np.array(pictures, np.float32))[:, None]], 1)


def estimate(s, texts, pictures, d):
    """How likely it is that somebody types each of these, 0 to 5. d: "likely" in the model file"""
    return np.clip(facts(s, texts, pictures) @ np.array(d["weight"], np.float32) + d["bias"], 0, 5)


CUT = r"[，。！？；：,.!?;:]"


class Searcher:
    def __init__(self, index=INDEX, model=MODEL, device="cpu"):
        """index: made by "index", or None to fill it with add(). device is only there because search.Searcher has it."""
        self.model = str(model); d = json.loads(net(self.model).get_modelmeta().custom_metadata_map["search"]); self.simple, self.tok, self.stamp, self.letters_count, self.scale, self.likely = d["simple"], Splitter(d["vocab"], d["signs"]), d["stamp"], d["letters"], d["scale"], d.get("likely")
        self.said, self.meant, self.near, self.spread = (d.get("limits", {}).get(k, v) for k, v in (("said", SAID), ("meant", MEANT), ("near", NEAR), ("spread", SPREAD))); self.items = []; self.ready(); self.suggester = Suggester([])
        if index:
            if not Path(index).exists(): raise FileNotFoundError(f"no index at {index}: run student_search.py index PARAGRAPHS.json first")
            with np.load(index) as z:
                d = json.loads(z["about"].tobytes())
                if d["stamp"] != self.stamp: raise ValueError("the index was made with another model or an older version: run student_search.py index again")
                w, p, h = (np.split(z[k], np.cumsum([x[n] for x in d["items"]])[:-1]) for k, n in (("words", "n"), ("part", "n"), ("show", "m"))); whole = z["whole"]
            self.items = [dict({k: x[k] for k in ("name", "text", "read", "shows", "sha256")}, words=a, part=b, show=c, whole=v) for x, a, b, c, v in zip(d["items"], w, p, h, whole)]; self.ready(); self.suggester = Suggester(d["suggest"])

    def encode(self, texts, longest=LONGEST):
        """The network: for each text the vectors of its words, and the one of the whole text."""
        ids = [self.tok(t)[0] for t in texts]; ids = [i if len(i) <= longest else i[:longest - 1] + i[-1:] for i in ids]; a = np.zeros((len(ids), max(map(len, ids))), np.int64); m = np.zeros_like(a)
        for k, i in enumerate(ids): a[k, :len(i)] = i; m[k, :len(i)] = 1
        w, v = run(self.model, a, m); return [(w[k, :len(i)], v[k]) for k, i in enumerate(ids)]

    def add(self, paragraphs):
        """paragraphs: {name: {"zh": ..., "en": ..., "tag": [...], "series": ..., "sha256": ...}}. Pictures already there are replaced."""
        new = [dict(name=n, text=x.get("zh") or x.get("en") or passage(x), read=clean(passage(x), self.simple), shows=None if x.get("shows") is None else [clean(e, self.simple) for e in x["shows"]], sha256=x.get("sha256")) for n, x in paragraphs.items() if passage(x)]
        for k in range(0, len(new), 16):
            some = new[k:k + 16]
            for x, (w, v) in zip(some, self.encode([x["read"] for x in some], LONG)):
                marks = [m.end() for m in re.finditer(CUT, x["read"])]; at = [a for a, _ in self.tok(x["read"])[1]][:len(w)]; x.update(words=w.astype(np.float16), whole=v, part=np.array([sum(m <= a for m in marks) for a in at], np.int16))
        each = sorted({e for x in new for e in x["shows"] or []}, key=len); at = {e: i for i, e in enumerate(each)}; v = self.vectors(each).astype(np.float16)
        for x in new: x["show"] = v[[at[e] for e in x["shows"] or []]]
        names = {x["name"] for x in new}; self.items = [x for x in self.items if x["name"] not in names] + new; self.ready(); return len(new)

    def ready(self):
        """Puts the vectors of all pictures into one table, and notes which pictures show what."""
        join = lambda k, n: np.concatenate([x[k] for x in self.items]) if self.items else np.zeros((0, n), np.float16)
        self.words, self.show = join("words", WORD), join("show", WHOLE).astype(np.float32); self.begin = np.cumsum([0, *(len(x["words"]) for x in self.items)])[:-1]; self.owner = np.array([i for i, x in enumerate(self.items) for _ in x["show"]], int)
        for x, a in zip(self.items, self.begin): x["words"] = self.words[a:a + len(x["words"])]      # kept once, with 16 bits; compare() needs 32
        self.whole = np.stack([x["whole"] for x in self.items]).astype(np.float32) if self.items else np.zeros((0, WHOLE), np.float32); self.letters = Letters([x["read"] for x in self.items]); self.listed = np.array([x["shows"] is not None for x in self.items], bool)
        self.has = places(set().union(*map(pieces, x["shows"])) if x["shows"] is not None else None for x in self.items); self.ends = places({e[-1:] for e in x["shows"] or [] if e not in OTHER} for x in self.items); self.feel = {}

    def compare(self, w, v, some=None):
        """How well every typed word is found in each paragraph, plus how alike the texts are as a whole. some: only for the pictures with these numbers, which is much faster."""
        if some is None: words, begin, whole = self.words, self.begin, self.whole
        else: parts = [self.words[self.begin[i]:self.begin[i] + len(self.items[i]["words"])] for i in some]; words, begin, whole = np.concatenate(parts), np.cumsum([0, *map(len, parts)])[:-1], self.whole[some]
        best = np.empty((len(w), len(begin)), np.float32); ends = [*begin[1:], len(words)]
        for i in range(0, len(begin), 128):     # in strips, because the table needs twice the memory while it is used
            j = min(i + 128, len(begin)); a = begin[i]; best[:, i:j] = np.maximum.reduceat(w @ words[a:ends[j - 1]].astype(np.float32).T, begin[i:j] - a, axis=1)
        return self.scale[0] * best.mean(0) + self.scale[1] * (whole @ v)

    def with_all(self, where, g):
        """Which pictures have all of these pieces."""
        n = np.zeros(len(self.items), int)
        for x in g:
            if x in where: n[where[x]] += 1
        return n == len(g)

    def shown(self, q, word, same, enough):
        """Which pictures really show what was typed. A picture without such a list has to have the words in its paragraph."""
        if word:
            if word[1] not in self.feel: k = re.compile(FEELING[word[1]] or word[1]); self.feel[word[1]] = np.array([any(map(k.search, x["shows"])) if x["shows"] is not None else bool(k.search(x["read"])) for x in self.items], bool)
            fits = self.feel[word[1]]; return fits & self.listed | enough(fits & ~self.listed, self.said)
        if len(q) == 1: fits = np.zeros(len(self.items), bool); fits[self.ends.get(q, [])] = True; return fits
        fits = enough(~self.listed & (same > .999), self.said)
        for g in {frozenset(pieces(z)) for z in (q, SMALL.sub("", q))}:
            if g: fits |= self.listed & self.with_all(self.has, g)
        return fits

    def save(self, index=INDEX):
        index = Path(index); index.parent.mkdir(parents=True, exist_ok=True); about = dict(stamp=self.stamp, items=[dict({k: x[k] for k in ("name", "text", "read", "shows", "sha256")}, n=len(x["words"]), m=len(x["show"])) for x in self.items], suggest=[{k: x[k] for k in ("text", "likely", "sha256")} for x in self.suggester.rows])
        table = lambda k, n: np.concatenate([x[k] for x in self.items]) if self.items else np.zeros((0, *n), np.float16)
        with open(index, "wb") as f: np.savez(f, about=np.frombuffer(json.dumps(about, ensure_ascii=False).encode(), np.uint8), words=table("words", (WORD,)), part=table("part", ()), show=table("show", (WHOLE,)), whole=self.whole)

    def vectors(self, texts):
        """One vector for each text. Texts of about the same length are read together."""
        out = np.zeros((len(texts), WHOLE), np.float32); order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for k in range(0, len(order), 128): some = order[k:k + 128]; out[some] = [v for _, v in self.encode([texts[i] for i in some])]
        return out

    def predict(self, paragraphs, typed, likely=True):
        """Collects the searches to offer while somebody types: what the pictures show, their tags, and those in typed, {"好累": 5}. Only searches that find a picture stay. likely=None: without an estimate of how popular each is."""
        typed = {clean(e, self.simple): p for e, p in typed.items()}
        say = {clean(e, self.simple) for x in paragraphs.values() for e in [*(x.get("shows") or []), *x.get("tag", [])]} | set(typed); say = sorted((e for e in say if 2 <= len(e) and (len(e.split()) <= 3 and e.isascii() or len(e) <= OFFERED) and not re.search(r"[^\w ]", e) and not UNASKED.search(e) and not e.isdecimal()), key=len)
        found = []
        for k in range(0, len(say), 128): some = say[k:k + 128]; found += [self.rank(e, FOUND, x)[0] for e, x in zip(some, self.read([self.meaning(e)[0] for e in some]))]
        say, found = [e for e, f in zip(say, found) if f], [f for f in found if f]; guess = estimate(self, say, [len(f) for f in found], self.likely).tolist() if likely and self.likely and say else [0.] * len(say)
        rows = [dict(text=e, likely=round(typed.get(e) or g, 3), sha256=[self.items[i]["sha256"] for i in f if self.items[i].get("sha256")], pictures=len(f)) for e, f, g in zip(say, found, guess)]
        self.suggester = Suggester(rows); return len(rows)

    def suggest(self, typed, n=8): return self.suggester(clean(typed, self.simple)[:LONGEST], n)

    def meaning(self, typed):
        """What was typed without 奶蛙 and other words that fit every picture, the feeling when it is only one, and whether nothing else was typed."""
        q = clean(typed, self.simple)[:LONGEST]; bare = ABOUT.sub("", q).strip(); q, every = bare if len(bare) > 1 or bare in FEELING else q, bool(q) and not bare; q = SAYING.get(q, q); return q, VERY.fullmatch(q), every

    def read(self, texts):
        """Vectors of the words and of the whole text, for each of these."""
        return self.encode([DOG.sub("死了", q) for q in texts])

    def rank(self, typed, n=8, read=None):
        """The numbers of the n best pictures for what was typed, how well each fits, and the vectors of the typed words."""
        q, word, all_ = self.meaning(typed)
        if not q or not self.items: return [], None, None
        w, v = read or self.read([q])[0]; same = self.letters.score(q); like = np.full(len(self.items), np.nan, np.float32)

        def enough(some, least):
            """Those of some pictures whose paragraph is like enough. Reading paragraphs is the slowest part, so only these are read."""
            at = np.flatnonzero(some & np.isnan(like))
            if len(at): like[at] = self.compare(w, v, at if len(at) < len(like) else None)
            return some & (like >= least)

        fits = np.ones(len(self.items), bool) if all_ else self.shown(q, word, same, enough)
        if not fits.any() and not word and VERB.match(q): fits = self.shown(VERB.sub("", q), None, same, enough)
        full = clean(typed, self.simple); size = len(re.findall("[\u4e00-\u9fff]", full)) + 2 * len(re.findall("[a-z0-9]+", full))
        if not fits.any() and not word and size >= 4: fits = enough(same > .999, self.meant)
        long = len(re.findall("[\u4e00-\u9fff]|[a-z0-9]+", q)) >= LONGER
        if not fits.any() and long:
            most = self.scale[0] + self.scale[1] * (self.whole @ v) + .05; enough(most >= np.sort(most)[-16:][0], 0)      # a paragraph can not be more like it than this: most of them can not win and are not read
            fits = enough(most >= max(self.meant, np.nanmax(like) - self.spread), self.meant); fits &= like >= np.nanmax(like) - self.spread
        elif not fits.any() and not word and size >= SHORT:
            near = np.full(len(self.items), -1., np.float32); np.maximum.at(near, self.owner, self.show @ v); fits = near >= self.near
            if re.match("不|没|别|讨厌", q): fits &= np.array([not any(len(e) > 1 and e in q for e in x["shows"] or []) for x in self.items], bool)      # 上班 is no answer to 不想上班
            fits = enough(fits, self.meant)
        enough(fits, 0); at = np.flatnonzero(fits); s = np.full(len(self.items), -np.inf, np.float32); s[at] = like[at] + np.float32(self.letters_count) * same[at]
        return np.argsort(-s, kind="stable")[:min(n, len(at))].tolist(), s, w

    def find(self, typed, n=8):
        """The n best pictures for what was typed: those that show it. When there are none, a longer description finds those closest in meaning. Empty when nothing fits."""
        at, s, w = self.rank(typed, n); out = []
        for i in at:
            x = self.items[i]; fit = w[1:-1] @ x["words"].astype(np.float32).T; cuts = re.split(CUT, x["text"]); best = max((k for k, p in enumerate(cuts) if p.strip()), key=lambda k: float(fit[:, x["part"] == k].max(1).mean()) if len(fit) and (x["part"] == k).any() else -1., default=0)
            out.append(dict(name=x["name"], score=round(float(s[i]), 2), text=x["text"], part=cuts[best].strip(), **({"sha256": x["sha256"]} if x.get("sha256") else {})))
        return out


PAGE = """<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>搜索奶蛙</title><style>
body{margin:32px auto;max-width:1100px;padding:0 16px;font-family:system-ui,"PingFang SC",sans-serif;color:#1c1c1c;background:#fff}input{width:100%;box-sizing:border-box;font-size:20px;padding:14px 18px;border:2px solid #ddd;border-radius:14px}input:focus{outline:none;border-color:#f0b400}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:22px;margin-top:24px}figure{margin:0}img{width:100%;aspect-ratio:1;object-fit:contain;background:#f4f4f4;border-radius:14px}figcaption{font-size:14px;line-height:1.6;padding:8px 2px;color:#555}mark{background:#ffe9a3;color:#1c1c1c;border-radius:4px}p{color:#777}
</style><input id="q" autofocus maxlength="80" placeholder="想找什么样的奶蛙？" aria-label="搜索"><p id="say" role="status"></p><main id="out"></main><script>
const q=document.getElementById('q'),out=document.getElementById('out'),say=document.getElementById('say');let turn=0,wait
async function go(){const my=++turn,t=q.value.trim();if(!t){out.replaceChildren();say.textContent='';return}const r=await(await fetch('/search?n=12&q='+encodeURIComponent(t))).json();if(my!==turn)return
say.textContent=r.data.length?'':'没有找到合适的奶蛙，换个词试试';out.replaceChildren(...r.data.map(x=>{const f=document.createElement('figure'),i=document.createElement('img'),c=document.createElement('figcaption');i.src='/picture/'+encodeURIComponent(x.name);i.alt=x.text;const k=x.part?x.text.indexOf(x.part):-1
if(k<0)c.textContent=x.text;else{const m=document.createElement('mark');m.textContent=x.part;c.append(x.text.slice(0,k),m,x.text.slice(k+x.part.length))}f.append(i,c);return f}))}
q.oninput=e=>{if(e.isComposing)return;clearTimeout(wait);wait=setTimeout(go,120)};q.addEventListener('compositionend',go)</script></html>"""


def serve(s, port, folder):
    import mimetypes, threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, unquote, urlsplit
    names, one = {x["name"] for x in s.items}, threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def send(self, body, kind, code=200): self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            u = urlsplit(self.path); ask = parse_qs(u.query); name = unquote(u.path[9:])
            try: n = min(MOST, max(1, int(ask.get("n", ["8"])[0])))
            except ValueError: n = 8
            if u.path == "/": self.send(PAGE.encode(), "text/html; charset=utf-8")
            elif u.path == "/search":
                with one: found = s.find(ask.get("q", [""])[0], n)
                self.send(json.dumps(dict(data=found), ensure_ascii=False).encode(), "application/json; charset=utf-8")
            elif u.path == "/suggest": self.send(json.dumps(dict(data=[dict(text=x["text"], sha256=x["sha256"]) for x in s.suggest(ask.get("q", [""])[0], n)]), ensure_ascii=False).encode(), "application/json; charset=utf-8")
            elif u.path.startswith("/picture/") and folder and name in names and (folder / name).is_file(): self.send((folder / name).read_bytes(), mimetypes.guess_type(name)[0] or "application/octet-stream")
            else: self.send(b"not found", "text/plain", 404)

        def log_message(self, *a): pass
    print(f"http://localhost:{port}  (Ctrl+C stops it)", flush=True); ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("--index", type=Path, default=INDEX); p.add_argument("--model", type=Path, default=MODEL); c = p.add_subparsers(dest="do", required=True)
    i = c.add_parser("index"); i.add_argument("paragraphs", type=Path, nargs="+"); i.add_argument("--pictures", type=Path); f = c.add_parser("find"); f.add_argument("words", nargs="+"); f.add_argument("-n", type=int, default=8)
    v = c.add_parser("serve"); v.add_argument("--port", type=int, default=8770); v.add_argument("--pictures", type=Path); a = p.parse_args()
    if a.do == "index":
        s, all = Searcher(None, a.model), {}
        for f in a.paragraphs:
            for k, x in json.loads(f.read_text(encoding="utf-8")).items(): all[k] = {**all.get(k, {}), **x}
        if a.pictures:
            if not a.pictures.is_dir(): sys.exit(f"no folder at {a.pictures}")
            there = [k for k in all if (a.pictures / k).is_file()]; print(f"{len(there)} of {len(all)} pictures are in {a.pictures}")
            for k in there: all[k]["sha256"] = hashlib.sha256((a.pictures / k).read_bytes()).hexdigest()
        n = s.add(all); m = s.predict(all, json.loads(TYPED.read_text(encoding="utf-8"))); s.save(a.index); print(f"{a.index}: {n} pictures can be found, {m} searches can be predicted"); sys.exit()
    try: s = Searcher(a.index, a.model)
    except (FileNotFoundError, ValueError) as e: sys.exit(str(e))
    if a.do == "serve": serve(s, a.port, a.pictures)
    else:
        found = s.find(" ".join(a.words), a.n)
        for x in found: print(f"{x['score']:6.2f}  {x['name']}  [{x['part']}]  {x['text']}")
        if not found: print("nothing fits")
