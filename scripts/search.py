"""搜索: finds the paragraph, and so the picture, that fits best what somebody types in the search bar. Chinese, English, one word or a sentence.

usage: search.py index PARAGRAPHS.json... [--pictures FOLDER]     reads the paragraphs that can be found; run it again after changes
                                                 with FOLDER, the results also have the SHA-256 of each picture file, by which naiwa-archive finds it
       search.py find WORDS... [-n 8]           the best pictures for these words, each with its paragraph
       search.py serve [--port 8770] [--pictures FOLDER]     a page to try it, GET /search?q=...&n=8 and GET /suggest?q=...&n=8 for a website

PARAGRAPHS  {"a.jpg": {"zh": "奶蛙在雨里撑着红伞……", "en": "...", "also": ["没带伞", "等人"], "tag": ["场景"], "series": "雨夜都市"}}. A paragraph finds much more than tags.
            "shows": what the picture really shows, one word or short phrase each. With it, a word finds only pictures that show it, and not every picture whose paragraph mentions it
            "also": other things people would type for this picture, most of all feelings and slang. They help to find it and are not shown
            Several files are put together, for example the paragraphs and the manifest.json of tag.py
From a website: s = Searcher(); s.find("下雨天") returns [{"name", "score", "text", "part"}, ...], best first; "part" is the piece of the paragraph that fits best, "sha256" is there when known
                     s.suggest("hao") returns what somebody is probably typing: [{"text": "好累", "sha256": [...]}, ...]; "sha256" are pictures that it finds
Needs: pip install transformers
"""
import argparse, hashlib, json, re, sys, unicodedata
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from suggest import Suggester

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "model" / "search.pt"
INDEX = ROOT / "review" / "search_index.pt"
LIKELY = ROOT / "model" / "suggest.pt"      # how likely it is that somebody types a search, made by train_suggest.py
TYPED = ROOT / "data" / "search_typed.json"
WORD, WHOLE = 128, 256      # size of the vector of one word, and of a whole text
LONG = 224                  # words and characters read of a paragraph
LONGEST = 80                # the website cuts what is typed after this many characters
MOST = 200                  # results that one request can ask for
SAID, MEANT, NEAR = 15., 17., .7     # chosen on 50 searches judged by eye. SAID: the least likeness of a typed text and a paragraph that has all its words, when nobody listed what the picture shows
# When no picture shows what was typed: MEANT is the least likeness to the paragraph, NEAR the least to one of the things the picture shows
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


def tokenizer(vocab):
    from tokenizers import BertWordPieceTokenizer
    t = BertWordPieceTokenizer({w: i for i, w in enumerate(vocab)}, lowercase=True); return t


class Net(torch.nn.Module):
    """SciBERT that also knows Chinese characters. Gives a vector for every word and one for the whole text."""
    def __init__(self, words, layers=12):
        super().__init__(); from transformers import BertConfig, BertModel
        self.bert = BertModel(BertConfig(vocab_size=words, num_hidden_layers=layers), add_pooling_layer=False); self.word = torch.nn.Linear(768, WORD, bias=False); self.whole = torch.nn.Linear(1536, WHOLE)
        self.scale = torch.nn.Parameter(torch.tensor([2.5, 2.5]))       # how much each of the two comparisons counts, as a logarithm

    def summary(self, ids, mask):
        h = self.bert(input_ids=ids, attention_mask=mask).last_hidden_state; m = mask[..., None].to(h.dtype); return h, torch.cat([h[:, 0], (h * m).sum(1) / m.sum(1)], 1)

    def forward(self, ids, mask):
        h, s = self.summary(ids, mask); return F.normalize(self.word(h), dim=-1) * mask[..., None], F.normalize(self.whole(s), dim=-1)

    def compare(self, q, qm, qs, p, pm, ps):
        """(questions, paragraphs): how well every typed word is found in the paragraph, plus how alike the texts are as a whole."""
        s = torch.einsum("qid,pjd->qpij", q, p).masked_fill(~pm.bool()[None, :, None, :], -1.).amax(3); return self.scale[0].exp() * (s * qm[:, None]).sum(2) / qm.sum(1)[:, None] + self.scale[1].exp() * qs @ ps.T


def batch(tok, texts, longest, dev="cpu", step=1):
    ids = [tok.encode(t).ids for t in texts]; ids = [i if len(i) <= longest else i[:longest - 1] + i[-1:] for i in ids]; n = -(-max(map(len, ids)) // step) * step
    return torch.tensor([i + [0] * (n - len(i)) for i in ids], device=dev), torch.tensor([[1] * len(i) + [0] * (n - len(i)) for i in ids], device=dev)


def pieces(text):
    """Single and neighbouring Chinese characters, English words and numbers."""
    out = set(re.findall(r"[a-z0-9]{2,}", text))
    for run in re.findall(r"[\u4e00-\u9fff]+", text): out |= {run[i:i + 2] for i in range(len(run) - 1)} | set(run)
    return out


class Letters:
    """Plain comparison of characters, for names and rare words that the model has never read."""
    def __init__(self, texts):
        self.has = [pieces(t) for t in texts]; n = {}
        for h in self.has:
            for g in h: n[g] = n.get(g, 0) + 1
        self.rare = {g: np.log(1 + len(texts) / c) for g, c in n.items()}; self.most = np.log(1 + 2 * len(texts))

    def score(self, q):
        """Share of the typed pieces, rare ones counting more, that each paragraph contains: 0 to 1."""
        g = pieces(q); w = {x: self.rare.get(x, self.most) * (1. if len(x) > 1 else .3) for x in g}; total = sum(w.values()) or 1; return np.array([sum(w[x] for x in g & h) / total for h in self.has], np.float32)


def facts(s, texts, pictures):
    """What estimate() knows of each search: its meaning, its length and how many pictures it finds."""
    size = torch.tensor([[float(t.isascii()), *(float(len(t.split()) if t.isascii() else len(t)) == k for k in range(1, 7))] for t in texts]); return torch.cat([s.vectors(texts), size, torch.tensor(pictures)[:, None].float().log1p()], 1)


def estimate(s, texts, pictures, d):
    """How likely it is that somebody types each of these, 0 to 5. d: model/suggest.pt"""
    return (facts(s, texts, pictures) @ d["weight"] + d["bias"]).clamp(0, 5)


CUT = r"[，。！？；：,.!?;:]"


class Searcher:
    def __init__(self, index=INDEX, model=MODEL, device="cpu"):
        """index: made by "index", or None to fill it with add(). The processor is fast enough for one search at a time."""
        s = torch.load(model, map_location="cpu", weights_only=True); self.device, self.simple, self.tok, self.stamp = device, s["simple"], tokenizer(s["vocab"]), s["stamp"]; self.letters_count = s["letters"]
        self.net = Net(len(s["vocab"]), s["layers"]); left = self.net.load_state_dict({k: v[0].float() * v[1] if isinstance(v, list) else v for k, v in s["net"].items()}, strict=False); assert not left.unexpected_keys and all("position_ids" in k for k in left.missing_keys), left
        self.net.eval().to(device); self.items = []; self.suggester = Suggester([])
        if index:
            if not Path(index).exists(): raise FileNotFoundError(f"no index at {index}: run search.py index PARAGRAPHS.json first")
            d = torch.load(index, map_location="cpu", weights_only=True)
            if d["stamp"] != self.stamp or any("shows" not in x for x in d["items"]): raise ValueError("the index was made with another model or an older version: run search.py index again")
            self.items = d["items"]; self.ready(); self.suggester = Suggester(d.get("suggest", []))

    @torch.no_grad()
    def add(self, paragraphs):
        """paragraphs: {name: {"zh": ..., "en": ..., "tag": [...], "series": ..., "sha256": ...}}. Pictures already there are replaced."""
        new = [dict(name=n, text=x.get("zh") or x.get("en") or passage(x), read=clean(passage(x), self.simple), shows=None if x.get("shows") is None else [clean(e, self.simple) for e in x["shows"]], sha256=x.get("sha256")) for n, x in paragraphs.items() if passage(x)]
        for k in range(0, len(new), 32):
            some = new[k:k + 32]; ids, mask = batch(self.tok, [x["read"] for x in some], LONG, self.device); w, v = self.net(ids, mask)
            for j, x in enumerate(some):
                n = int(mask[j].sum()); marks = [m.end() for m in re.finditer(CUT, x["read"])]; at = [a for a, _ in self.tok.encode(x["read"]).offsets][:n]
                x.update(words=w[j, :n].half().cpu(), whole=v[j].cpu(), part=torch.tensor([sum(m <= a for m in marks) for a in at] + [0] * (n - len(at))))
        each = sorted({e for x in new for e in x["shows"] or []}, key=len); at = {e: i for i, e in enumerate(each)}
        v = torch.cat([self.net(*batch(self.tok, each[k:k + 256], LONGEST, self.device))[1].cpu() for k in range(0, len(each), 256)]) if each else torch.zeros(0, WHOLE)
        for x in new: x["show"] = v[[at[e] for e in x["shows"] or []]]
        names = {x["name"] for x in new}; self.items = [x for x in self.items if x["name"] not in names] + new; self.ready(); return len(new)

    def ready(self):
        n = max((len(x["words"]) for x in self.items), default=1); self.words = torch.zeros(len(self.items), n, WORD); self.mask = torch.zeros(len(self.items), n)
        for i, x in enumerate(self.items): self.words[i, :len(x["words"])] = x["words"].float(); self.mask[i, :len(x["words"])] = 1
        self.whole = torch.stack([x["whole"] for x in self.items]) if self.items else torch.zeros(0, WHOLE); self.letters = Letters([x["read"] for x in self.items])
        self.has = [set().union(*map(pieces, x["shows"])) if x["shows"] is not None else None for x in self.items]; self.show = torch.cat([x["show"] for x in self.items]) if self.items else torch.zeros(0, WHOLE); self.owner = np.array([i for i, x in enumerate(self.items) for _ in x["show"]], int)

    def shown(self, q, word, like, same):
        """Which pictures really show what was typed. A picture without such a list has to have the words in its paragraph."""
        if word: k = re.compile(FEELING[word[1]] or word[1]); return torch.tensor([any(map(k.search, x["shows"])) if x["shows"] is not None else bool(k.search(x["read"])) and l >= SAID for x, l in zip(self.items, like.tolist())])
        if len(q) == 1: return torch.tensor([any(e[-1:] == q and e not in OTHER for e in x["shows"] or []) for x in self.items])
        ways = [g for g in {frozenset(pieces(z)) for z in (q, SMALL.sub("", q))} if g]
        return torch.tensor([any(g <= h for g in ways) if h is not None else s > .999 and l >= SAID for h, s, l in zip(self.has, same.tolist(), like.tolist())])

    def save(self, index=INDEX): Path(index).parent.mkdir(exist_ok=True); torch.save(dict(stamp=self.stamp, items=self.items, suggest=[{k: x[k] for k in ("text", "likely", "sha256")} for x in self.suggester.rows]), index)

    @torch.no_grad()
    def vectors(self, texts): return torch.cat([self.net(*batch(self.tok, texts[k:k + 256], LONGEST, self.device))[1].cpu() for k in range(0, len(texts), 256)])

    def predict(self, paragraphs, typed, likely=LIKELY):
        """Collects the searches to offer while somebody types: what the pictures show, their tags, and those in typed, {"好累": 5}. Only searches that find a picture stay."""
        typed = {clean(e, self.simple): p for e, p in typed.items()}
        say = {clean(e, self.simple) for x in paragraphs.values() for e in [*(x.get("shows") or []), *x.get("tag", [])]} | set(typed); say = sorted((e for e in say if 2 <= len(e) and (len(e.split()) <= 3 and e.isascii() or len(e) <= OFFERED) and not re.search(r"[^\w ]", e) and not UNASKED.search(e) and not e.isdecimal()), key=len)
        found = []
        for k in range(0, len(say), 128): some = say[k:k + 128]; found += [self.rank(e, FOUND, x)[0] for e, x in zip(some, self.read([self.meaning(e)[0] for e in some]))]
        say, found = [e for e, f in zip(say, found) if f], [f for f in found if f]; guess = estimate(self, say, [len(f) for f in found], torch.load(likely, map_location="cpu", weights_only=True)).tolist() if likely else [0.] * len(say)
        rows = [dict(text=e, likely=round(typed.get(e) or g, 3), sha256=[self.items[i]["sha256"] for i in f if self.items[i].get("sha256")], pictures=len(f)) for e, f, g in zip(say, found, guess)]
        self.suggester = Suggester(rows); return len(rows)

    def suggest(self, typed, n=8): return self.suggester(clean(typed, self.simple)[:LONGEST], n)

    def meaning(self, typed):
        """What was typed without 奶蛙 and other words that fit every picture, the feeling when it is only one, and whether nothing else was typed."""
        q = clean(typed, self.simple)[:LONGEST]; bare = ABOUT.sub("", q).strip(); q, every = bare if len(bare) > 1 or bare in FEELING else q, bool(q) and not bare; q = SAYING.get(q, q); return q, VERY.fullmatch(q), every

    @torch.no_grad()
    def read(self, texts):
        """Vectors of the words and of the whole text, for each of these."""
        ids, mask = batch(self.tok, [DOG.sub("死了", q) for q in texts], LONGEST, self.device); w, v = (x.cpu() for x in self.net(ids, mask)); return [(w[i:i + 1, :n], v[i:i + 1]) for i, n in enumerate(mask.sum(1).tolist())]

    @torch.no_grad()
    def rank(self, typed, n=8, read=None):
        """The numbers of the n best pictures for what was typed, how well each fits, and the vectors of the typed words."""
        q, word, all_ = self.meaning(typed)
        if not q or not self.items: return [], None, None
        w, v = read or self.read([q])[0]; like = self.net.compare(w, torch.ones(w.shape[:2]), v, self.words, self.mask, self.whole)[0]; same = torch.from_numpy(self.letters.score(q)); s = like + self.letters_count * same
        fits = torch.ones(len(self.items), dtype=torch.bool) if all_ else self.shown(q, word, like, same)
        if not fits.any() and not word and VERB.match(q): fits = self.shown(VERB.sub("", q), None, like, same)
        full = clean(typed, self.simple); size = len(re.findall("[\u4e00-\u9fff]", full)) + 2 * len(re.findall("[a-z0-9]+", full))
        if not fits.any() and not word and size >= 4: fits = (same > .999) & (like >= MEANT)
        long = len(re.findall("[\u4e00-\u9fff]|[a-z0-9]+", q)) >= LONGER
        if not fits.any() and long: fits = (like >= MEANT) & (like >= like.max() - SPREAD)
        elif not fits.any() and not word and size >= SHORT:
            near = np.full(len(self.items), -1., np.float32); np.maximum.at(near, self.owner, (v @ self.show.T)[0].numpy()); fits = torch.from_numpy(near >= NEAR) & (like >= MEANT)
            if re.match("不|没|别|讨厌", q): fits &= torch.tensor([not any(len(e) > 1 and e in q for e in x["shows"] or []) for x in self.items])      # 上班 is no answer to 不想上班
        return s.masked_fill(~fits, -torch.inf).argsort(descending=True)[:min(n, int(fits.sum()))].tolist(), s, w

    def find(self, typed, n=8):
        """The n best pictures for what was typed: those that show it. When there are none, a longer description finds those closest in meaning. Empty when nothing fits."""
        at, s, w = self.rank(typed, n); out = []
        for i in at:
            x = self.items[i]; fit = (w[0] @ x["words"].float().T)[1:-1]; cuts = [p for p in re.split(CUT, x["text"])]; best = max((k for k, p in enumerate(cuts) if p.strip()), key=lambda k: float(fit[:, x["part"] == k].amax(1).mean()) if (x["part"] == k).any() else -1., default=0)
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
