"""标签: which tags fit a 奶蛙 picture? Uses the tags of the naiwa-archive website, plus names of brands, characters and artworks.

usage: tag.py show PICTURE...                 prints the tags of each picture
       tag.py manifest FOLDER OUT.json        tags for every picture in FOLDER, in the format of the website's import_images --manifest
       tag.py person PICTURE NAME             this picture shows 奶蛙 made up as NAME: pictures that look the same get the name too
       tag.py person --list | --forget NAME   the names given so far

Tags the model is not sure about are left out and listed as "unsure", for a person to decide.
From a website: t = Tagger(); t.tag("new.jpg") returns {"tag": [...], "series": ..., "unsure": [...]}
The first run downloads SigLIP 2 (1.5 GB) from huggingface.co. Needs: pip install transformers
"""
import argparse, copy, json, sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
from PIL import Image
from gallery_check import KINDS, ROOT, Checker, open_picture
from similar import views

MODEL = ROOT / "model" / "tags.pt"
PEOPLE = ROOT / "review" / "people.json"
ENCODER, REVISION = "google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
SHARED = 8          # SigLIP layers used by both the original and the tuned half
BROAD = ["艺术", "节日", "变身", "形态", "场景", "日常", "表情", "经典"]       # every picture has exactly one
SERIES = {"艺术": "二创艺术", "形态": "形态变体", "变身": "形态变体", "场景": "场景艺术", "节日": "场景艺术", "表情": "抽象梗图", "日常": "抽象梗图", "经典": "经典原图"}
BRAND, STAR = "品牌联名", "名人模仿"
MAYBE = .04         # a brand that scores this much, but below its limit, is listed as unsure


def best_device(): return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def siglip():
    from transformers import AutoModel, logging
    logging.set_verbosity_error(); return AutoModel.from_pretrained(ENCODER, revision=REVISION).eval()


def run(layers, h):
    for l in layers: h = l(h, attention_mask=None); h = h[0] if isinstance(h, tuple) else h
    return h


class Top(torch.nn.Module):
    """A tuned copy of SigLIP's last layers that names the tags. Input: (pictures, 2 views, 49 places, 768)."""
    def __init__(self, vision, n):
        super().__init__(); self.layers, self.post, self.pool = (copy.deepcopy(m) for m in (vision.encoder.layers[SHARED:], vision.post_layernorm, vision.head)); self.out = torch.nn.Linear(4 * 768, n)

    def forward(self, h, drop=0.):
        b = len(h); h = self.post(run(self.layers, h.flatten(0, 1))); f = torch.cat([F.normalize(self.pool(h), dim=1), F.normalize(h.mean(1), dim=1)], 1).view(b, -1)
        return self.out(F.dropout(8 * f, drop, self.training))


@torch.no_grad()
def encode(vision, x):
    """x: (pictures, k, 3, 224, 224), values 0 to 255. Input for the tuned layers, and the unchanged SigLIP summary: (pictures, k, 1536), overall vector first."""
    b, k = x.shape[:2]; h = run(vision.encoder.layers[:SHARED], vision.embeddings(x.flatten(0, 1).float() / 127.5 - 1)); n, _, d = h.shape
    top = vision.post_layernorm(run(vision.encoder.layers[SHARED:], h)); f = torch.cat([F.normalize(vision.head(top), dim=1), F.normalize(top.mean(1), dim=1)], 1)
    return h.reshape(n, 7, 2, 7, 2, d).mean((2, 4)).flatten(1, 2).view(b, k, 49, d), f.view(b, k, -1)


def tiles(im):
    """The whole picture and 13 overlapping parts of it, so that small logos are seen too."""
    w, h = im.size; out = [im]
    for k in (2, 3):
        s = 1.35 / k
        for i in range(k):
            for j in range(k): x, y = (1 - s) * i / (k - 1) * w, (1 - s) * j / (k - 1) * h; out.append(im.crop((int(x), int(y), max(int(x + s * w), int(x) + 1), max(int(y + s * h), int(y) + 1))))
    return torch.stack([torch.from_numpy(np.array(t.resize((224, 224), Image.BICUBIC))).permute(2, 0, 1) for t in out])


def name_scores(t, text):
    """How well each name fits, per picture. t: (pictures, 14, 768). A part that resembles every name a little resembles none."""
    s = t @ text.T; return (s - s.topk(8, dim=2).values.mean(2, keepdim=True)).amax(1)


def hint_scores(t, s):
    """What the English descriptions of the tags add to each tag's score; helps most with tags that have few example pictures. t as above."""
    a = (t @ s["hint_text"].T); a = (a - a.mean(2, keepdim=True) - s["hint_mean"]) / s["hint_std"]; own = s["hint_owner"]
    return torch.stack([.3 * (a[:, 0, own == j].amax(1) + a[:, :, own == j].amax((1, 2))) if (own == j).any() else a.new_zeros(len(a)) for j in range(len(s["words"]))], 1)


class Tagger:
    def __init__(self, model=MODEL, people=PEOPLE, device=None, checker=None):
        self.device = device or best_device(); self.saved = s = torch.load(model, map_location="cpu", weights_only=True); self.words, self.names, self.kind = s["words"], s["names"], s["kind"]
        self.vision = siglip().vision_model.to(self.device); self.top = Top(self.vision, len(self.words)); self.top.load_state_dict({k: v.float() for k, v in s["top"].items()}); self.top.eval().to(self.device)
        self.checker = checker or Checker(); self.checker.model.overrides["device"] = self.device; self.people = Path(people)

    @torch.no_grad()
    def look(self, path):
        """(probability of each trained tag, score of each name, vector of the part with 奶蛙). ValueError if the file is not a picture."""
        r = self.checker.check(path)
        if r["score"] is None: raise ValueError(r["note"])
        im = open_picture(path, r["frame"]); s = self.saved; h, f = encode(self.vision, torch.cat([views(im, r["boxes"]), tiles(im)])[None].to(self.device)); f = f.float().cpu()
        plain = ((f[:, :2].flatten(1) - s["mean"]) / s["std"]) @ s["weight"].float() + s["bias"]; z = (1 - s["mix"]) * self.top(h[:, :2]).float().cpu() + s["mix"] * plain + hint_scores(f[:, 2:, :768], s)
        return z.sigmoid()[0], name_scores(f[:, 2:, :768], s["text"])[0], f[0, 1, :768].numpy()

    def tag(self, path):
        p, q, v = self.look(path); s = self.saved; b = len(BROAD); i = int(p[:b].argmax()); tags, unsure, series = [], [], None
        if p[i] >= s["limits"][i]: tags.append(self.words[i]); series = SERIES[self.words[i]]
        else: unsure += [self.words[j] for j in p[:b].topk(2).indices.tolist()]
        for j in p[b:].argsort(descending=True).tolist():
            if p[b + j] >= s["limits"][b + j]: tags.append(self.words[b + j])
            elif p[b + j] >= .35: unsure.append(self.words[b + j])
        found = [j for j in q.argsort(descending=True).tolist() if q[j] >= s["name_limits"][j]]
        # one picture parodies one artwork or character; several brands can be in one picture
        for kind in ("名作", "角色", "品牌"): tags += [self.names[j] for j in found if self.kind[j] == kind][:3 if kind == "品牌" else 1]
        brand = max((j for j in range(len(self.names)) if self.kind[j] == "品牌"), key=lambda j: float(q[j]))
        if any(self.kind[j] == "品牌" for j in found): tags.append(BRAND)
        elif q[brand] >= MAYBE: unsure.append(self.names[brand])
        known = [(float(np.dot(v, e["vector"])), e["name"]) for e in self.load_people()]
        if known and max(known)[0] >= s["same_look"]: tags += [max(known)[1]] + [STAR] * (STAR not in tags); unsure = [u for u in unsure if u != STAR]
        return dict(tag=tags, series=series, unsure=unsure)

    def load_people(self): return json.loads(self.people.read_text()) if self.people.exists() else []

    def save_people(self, e): self.people.parent.mkdir(parents=True, exist_ok=True); self.people.write_text(json.dumps(e, ensure_ascii=False))

    def person(self, path, name):
        name = name.strip()
        if not 1 <= len(name) <= 40: raise ValueError("a tag has 1 to 40 characters")
        self.save_people(self.load_people() + [dict(name=name, picture=Path(path).name, vector=[round(float(a), 5) for a in self.look(path)[2]])])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); c = p.add_subparsers(dest="do", required=True)
    c.add_parser("show").add_argument("pictures", type=Path, nargs="+"); m = c.add_parser("manifest"); m.add_argument("folder", type=Path); m.add_argument("out", type=Path)
    n = c.add_parser("person"); n.add_argument("picture", type=Path, nargs="?"); n.add_argument("name", nargs="?"); n.add_argument("--list", action="store_true"); n.add_argument("--forget", metavar="NAME"); a = p.parse_args()
    if a.do == "person" and (a.list or a.forget):
        old = json.loads(PEOPLE.read_text()) if PEOPLE.exists() else []
        if a.forget: PEOPLE.write_text(json.dumps([e for e in old if e["name"] != a.forget], ensure_ascii=False)) if old else None; print(f"forgot {sum(e['name'] == a.forget for e in old)} pictures of {a.forget}")
        else: print("\n".join(f"{e['name']}  {e['picture']}" for e in old) or "no names yet")
        sys.exit()
    if a.do == "person" and not a.name: sys.exit("usage: tag.py person PICTURE NAME")
    files = a.pictures if a.do == "show" else sorted(f for f in a.folder.iterdir() if f.is_file() and not f.is_symlink() and not f.name.startswith(".") and f.suffix.lower() in KINDS) if a.do == "manifest" else []
    if a.do == "manifest" and not files: sys.exit(f"no pictures in {a.folder}")
    t = Tagger(); done, failed, sure = {}, 0, 0
    if a.do == "person":
        try: t.person(a.picture, a.name)
        except (OSError, ValueError) as e: sys.exit(f"{a.picture}: {e}")
        print(f"pictures that look like {a.picture.name} now get the tag {a.name}")
    for f in files:
        try: r = t.tag(f)
        except (OSError, ValueError) as e: failed += 1; print(f"FAILED  {f}  {e}"); continue
        done[f.name] = dict(tag=r["tag"], series=r["series"]); sure += bool(r["tag"]); print(f"{f.name}  {' '.join('#' + w for w in r['tag']) or '-'}  [{r['series'] or '-'}]" + (f"  unsure: {' '.join(r['unsure'])}" if r["unsure"] else ""), flush=True)
    if a.do == "manifest": a.out.write_text(json.dumps(done, ensure_ascii=False, indent=1)); print(f"{a.out}: {len(done)} pictures, {sure} with tags, {failed} could not be read")
    if failed: sys.exit(1)
