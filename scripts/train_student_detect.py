"""Trains the light detectors: a YOLO11s and a YOLO11n that learn from the large one (model/naiwa.pt). Runs with student_detect.py afterwards.

usage: train_student_detect.py start                  makes both starting points: yolo11s.pt, and half of its channels as a YOLO11n
       train_student_detect.py compare [--steps 60]   does the halved network learn faster than random weights?
       train_student_detect.py train [--students s,n] [--steps N] [--minutes N]
                                                      labels + the teacher's features + the teacher's answers, everything on the same pictures
                                                      a second round goes on with what the run "train" learned, on more pictures (student_detect_pictures.py copies, then make, then weigh round2):
                                                      train --students s --start train --name round2 --list round2 --sizes 512 --exam-size 512 --mosaic .5 --wear .1 --lr 3e-4 --steps 20000 --exam 1000 --minutes 30
       train_student_detect.py weigh NAME [--start train] [--minutes N]
                                                      which training pictures does a trained student get wrong and the teacher right? Writes the list NAME: they are shown more often
       train_student_detect.py finish [--runs train,NAME] [--students s] [--minutes N]
                                                      scores on val what was trained, next to the teacher, and puts the best into model/student
       train_student_detect.py score FILE.onnx val|test [--set SETTINGS.json] [--size 640] [--flip]
                                                      the numbers of evaluate.py, gallery_score.py and band_score.py. val chooses the settings, test needs them
                                                      the teacher in the same way: score teacher val, score teacher test --set teacher
       train_student_detect.py export FILE.pt OUT.onnx
       train_student_detect.py same FILE.pt OUT.onnx  40 pictures: does the runtime find the same boxes as ultralytics?
The installed detect.onnx is runs/student/detect/round2/s_best.pt after one more step: student_eight_detect.py make, which lets it calculate in 8 bits (10.3 MB instead of 19.0). `finish` installs the 32-bit file
train, weigh, finish and score stop after --minutes with exit code 75; the same command goes on until it ends with 0. The settings of `train` must stay the same.
Everything is written to runs/student/detect. The teacher never saw a val or test picture, and neither do the students. But 51 training pictures of dataset_v15 are nearly the same as one
of them (near_copies.json): the teacher and the first round learned from these, the second round leaves them out. `score` also prints the numbers without the val or test pictures in question.
"""
import argparse, copy, hashlib, json, math, os, random, sys, time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from gallery_check import ROOT
from student_core import MODELS
import student_detect as runtime

HERE = ROOT / "runs" / "student" / "detect"; TEACHER = ROOT / "model" / "naiwa.pt"; DATA = ROOT / "dataset_v15"
SETS = dict(normal=ROOT / "dataset_v11", gallery=ROOT / "dataset_gallery", animals=ROOT / "dataset_animals", hard=ROOT / "dataset_hard")   # as in score_all.sh
SHAPE = dict(s="yolo11s.yaml", n="yolo11n.yaml")
MAC = "mps"
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", ".3")      # the GPU gives unused memory back from about 4 GB on: 5.0 instead of 5.8 GB, and as fast


MORE = 75       # exit code: stopped after --minutes, the same command goes on later


def say(*a): print(*a, flush=True)


def save(x, path):
    """Writes next to the file first, so that a crash never leaves half a file."""
    import torch
    path.parent.mkdir(parents=True, exist_ok=True); torch.save(x, str(path) + ".new"); os.replace(str(path) + ".new", path)


# ---------------------------------------------------------------- networks

def empty(kind):
    """A student without weights that mean anything."""
    from ultralytics.nn.tasks import DetectionModel
    m = DetectionModel(SHAPE[kind], nc=1, verbose=False); m.names = {0: "naiwa"}; return m


def load(path, dev="cpu", fused=False):
    """The network in an ultralytics file, ready to use. fused: batch norms are part of the convolutions, for a network that only answers; the large one is nearly twice as fast that way."""
    import torch
    c = torch.load(path, map_location="cpu", weights_only=False); m = (c.get("ema") or c["model"]).float(); return (m.fuse(verbose=False) if fused else m).to(dev).eval()


def store(m, path):
    """An ultralytics file: YOLO(path) can open it."""
    import torch
    m = copy.deepcopy(m).cpu(); m.criterion = None; m.args = dict(task="detect", imgsz=640); m = m.half()
    for p in m.parameters(): p.requires_grad = False
    save(dict(model=m, ema=None, epoch=-1, optimizer=None, train_args=dict(task="detect", imgsz=640, data=str(DATA / "data.yaml"))), path)


def raw(m, x):
    """The votes for the box sides, the scores before the sigmoid and the three feature maps. Works for a sleeping network too."""
    m.model[-1].training = True; return m.predict(x)


def halve(big, small):
    """Fills `small` with half of the channels of `big`: those with the largest batch-norm scale, the same half wherever a channel is used again.
    Returns the pairs of layers with the kept channels, in the order in which the network uses them."""
    import torch
    pairs = []; half = lambda size: torch.sort(size.abs().argsort(descending=True)[:len(size) // 2])[0]; g = lambda conv: conv.bn.weight.detach().abs()

    def conv(b, s, i, o=None):
        o = half(g(b)) if o is None else o; w = b.conv.weight.data[o]; w = w[:, i] if b.conv.groups == 1 else w; assert w.shape == s.conv.weight.shape, (w.shape, s.conv.weight.shape)
        s.conv.weight.data.copy_(w)
        for k in ("weight", "bias", "running_mean", "running_var"): getattr(s.bn, k).data.copy_(getattr(b.bn, k).data[o])
        pairs.append((b.conv, s.conv, o, b.conv.groups == 1)); return o

    def knee(b, s, i):          # Bottleneck: what goes in is added to what comes out, so both keep the same channels
        conv(b.cv2, s.cv2, conv(b.cv1, s.cv1, i), i); return i

    def split(b, s, i, inner):  # the first layer's channels are two halves; the second goes through the inner blocks
        c = b.c; size = g(b.cv1); first, second = half(size[:c]), half(size[c:] + inner(b)); conv(b.cv1, s.cv1, i, torch.cat([first, second + c])); return first, second

    def c3k(b, s, i):
        a = half(g(b.cv1) + sum(g(x.cv2) for x in b.m)); conv(b.cv1, s.cv1, i, a)
        for x, y in zip(b.m, s.m): knee(x, y, a)
        z = conv(b.cv2, s.cv2, i); return conv(b.cv3, s.cv3, torch.cat([a, z + len(g(b.cv1))]))

    def psa(b, s, i):           # attention: whole heads
        A, B = b.attn, s.attn; h, q = A.head_dim, 2 * A.key_dim + A.head_dim; size = g(A.qkv).view(A.num_heads, q).sum(1); heads = half(size).tolist()
        assert (B.num_heads, B.head_dim, B.key_dim) == (len(heads), h, A.key_dim)
        conv(A.qkv, B.qkv, i, torch.cat([torch.arange(q) + q * j for j in heads])); v = torch.cat([torch.arange(h) + h * j for j in heads])
        conv(A.pe, B.pe, None, v); conv(A.proj, B.proj, v, i); conv(b.ffn[1], s.ffn[1], conv(b.ffn[0], s.ffn[0], i), i)

    kept, wide, i, c = {}, {}, torch.arange(3), 3
    for n, (b, s) in enumerate(zip(big.model, small.model)):
        name, f = type(b).__name__, b.f; back = lambda j: n - 1 if j == -1 else j
        if name == "Conv": i = conv(b, s, i); c = len(g(b))
        elif name == "C3k2":
            thick = type(b.m[0]).__name__ == "C3k"; one, two = split(b, s, i, (lambda b: 0) if thick else (lambda b: g(b.m[0].cv2))); out = [one, two + b.c]
            for j, (x, y) in enumerate(zip(b.m, s.m)): two = (c3k if thick else knee)(x, y, two); out.append(two + (2 + j) * b.c)
            i = conv(b.cv2, s.cv2, torch.cat(out)); c = len(g(b.cv2))
        elif name == "SPPF": a = conv(b.cv1, s.cv1, i); k = len(g(b.cv1)); i = conv(b.cv2, s.cv2, torch.cat([a + k * j for j in range(b.n + 1)])); c = len(g(b.cv2))
        elif name == "C2PSA":
            one, two = split(b, s, i, lambda b: sum(g(x.attn.proj) + g(x.ffn[1]) for x in b.m))
            for x, y in zip(b.m, s.m): psa(x, y, two)
            i = conv(b.cv2, s.cv2, torch.cat([one, two + b.c])); c = len(g(b.cv2))
        elif name == "Concat": i = torch.cat([kept[back(j)] + sum(wide[back(l)] for l in f[:p]) for p, j in enumerate(f)]); c = sum(wide[back(j)] for j in f)
        elif name == "Detect":
            for l, j in enumerate(f):
                k = kept[j]; a, z = b.cv2[l], s.cv2[l]; every = torch.arange(len(g(a[0]))); conv(a[0], z[0], k, every); conv(a[1], z[1], every, every); z[2].load_state_dict(a[2].state_dict()); pairs.append((a[2], z[2], torch.arange(a[2].out_channels), True))
                a, z = b.cv3[l], s.cv3[l]; conv(a[0][0], z[0][0], None, k); k = conv(a[0][1], z[0][1], k); conv(a[1][0], z[1][0], None, k); conv(a[1][1], z[1][1], k)      # the last layer (one class) starts new in both
        kept[n], wide[n] = i, c
    return pairs


def learning_pictures(n, size=640, seed=0):
    """Plain training pictures as one array."""
    files = sorted(set((DATA / "train.txt").read_text().split("\n")) - {""}); return np.concatenate([runtime.letterbox(cv2.imread(f)[..., ::-1], size, True)[0] for f in random.Random(seed).sample(files, n)])


def refit(big, small, pairs, x, places=160, dev="cpu"):
    """Goes through the halved network layer by layer and corrects each layer's weights by least squares, so that it says the same as the kept channels of the big one although half of its input is gone. Without this the errors add up and nothing of the big network is left at the end."""
    import torch
    import torch.nn.functional as F
    class Enough(Exception): pass
    big, small = big.to(dev).eval(), small.to(dev).eval(); at = [0]; spots = {}; before, after = [], []; norm = {id(m.conv): m.bn for m in small.modules() if hasattr(m, "bn")}

    def spot(h, w):         # the same random places in both networks
        k = at[0], h, w
        if k not in spots: spots[k] = torch.from_numpy(np.random.default_rng(k).integers(0, h * w, places)).to(dev)
        return spots[k]

    def look(net, hooks):
        for k in range(0, len(x), 8):
            at[0] = k
            try: net.predict(torch.from_numpy(x[k:k + 8]).to(dev).float() / 255)
            except Enough: pass
        for h in hooks: h.remove()

    said = [[] for _ in pairs]
    def listen(n, keep): return lambda m, i, o: said[n].append(o[:, keep].flatten(2)[..., spot(*o.shape[2:])].permute(0, 2, 1).flatten(0, 1).half().cpu())
    def inputs(m, i, o):
        h, w = o.shape[2:]; s = spot(h, w); k, st, p = m.kernel_size[0], m.stride[0], m.padding[0]; i = F.pad(i[0], (p, p, p, p)); r, c = s // w * st, s % w * st
        got.append(torch.stack([i[:, :, r + a, c + b] for a in range(k) for b in range(k)], 2).permute(0, 3, 1, 2).flatten(0, 1).flatten(1).cpu())
        raise Enough
    def outputs(m, i, o): got.append(o.flatten(2)[..., spot(*o.shape[2:])].permute(0, 2, 1).flatten(0, 1).cpu()); raise Enough

    def rest_of(p, q):      # what is left unexplained of each channel; its size does not matter, the batch norm repairs that
        p, q = p - p.mean(0), q - q.mean(0); r = (p * q).sum(0) / (p.norm(dim=0) * q.norm(dim=0) + 1e-9); return 1 - r.clamp(min=0).pow(2).mean().item()

    with torch.no_grad():
        look(big, [b.register_forward_hook(listen(n, keep.to(dev))) for n, (b, _, keep, _) in enumerate(pairs)])
        for n, (b, s, keep, whole) in enumerate(pairs):
            bn = norm.get(id(s)); y = torch.cat(said[n]).double(); said[n] = None
            if not whole:   # one weight per channel: only the batch norm has to follow
                got = []; look(small, [s.register_forward_hook(outputs)]); z = torch.cat(got); bn.running_mean.copy_(z.mean(0)); bn.running_var.copy_(z.var(0).clamp(min=1e-6)); continue
            got = []; look(small, [s.register_forward_hook(inputs)]); z = torch.cat(got).double(); w = s.weight.data.cpu().double(); my, mz = y.mean(0), z.mean(0); y, z = y - my, z - mz; f = w.flatten(1).T; cut = len(z) * 4 // 5
            a, c = z[:cut].T @ z[:cut], z[:cut].T @ y[:cut]; size = (a.diagonal().mean() + 1e-9) * torch.eye(len(a), dtype=a.dtype); test = lambda g: rest_of(z[cut:] @ g, y[cut:]); tries = [(test(f), f)]
            for hold in (.003, .03, .3, 3., 30.):       # how strongly the new weights are held, and whether near the old ones or near 0, is decided on pictures that were not used
                for old in (f, 0 * f): g = old + torch.linalg.solve(a + hold * size, c - a @ old); tries.append((test(g), g))
            rest, f = min(tries, key=lambda t: t[0]); before.append(tries[0][0]); after.append(rest); w = f.T.reshape(w.shape); now = z @ f; s.weight.data.copy_(w.float())
            if bn is not None: bn.running_mean.copy_((w.flatten(1) @ mz).float()); bn.running_var.copy_(now.var(0).float().clamp(min=1e-6))
            else: s.bias.data.copy_((my - w.flatten(1) @ mz).float())
            if n % 10 == 0: say(f"  layer {n + 1}/{len(pairs)}: unexplained {before[-1]:.2f} before, {after[-1]:.2f} after")
    say(f"  middle of all layers: unexplained {sorted(before)[len(before) // 2]:.2f} before, {sorted(after)[len(after) // 2]:.2f} after"); return small


def fresh_norms(m, x, dev, batch=16):
    """Measures the batch-norm statistics again on plain pictures (as recalibrate.py)."""
    import torch
    m = m.to(dev).eval(); norms = [b for b in m.modules() if isinstance(b, torch.nn.BatchNorm2d)]; old = [b.momentum for b in norms]
    for b in norms: b.reset_running_stats(); b.momentum = None; b.train()
    with torch.no_grad():
        for k in range(0, len(x), batch): m.predict(torch.from_numpy(x[k:k + batch]).to(dev).float() / 255)
    for b, o in zip(norms, old): b.momentum = o
    return m.eval()


def likeness(big, small, pairs, x, dev="cpu"):
    """How well the three feature maps of the halved network follow the kept channels of the big one (correlation)."""
    import torch
    keep = [next(o for b, s, o, _ in pairs if b is big.model[f].cv2.conv).to(dev) for f in big.model[-1].f]; out = [[], [], []]
    with torch.no_grad():
        for k in range(0, len(x), 8):
            t = torch.from_numpy(x[k:k + 8]).to(dev).float() / 255
            for l, (a, b) in enumerate(zip(raw(big, t)["feats"], raw(small, t)["feats"])): a, b = a[:, keep[l]].transpose(0, 1).flatten(1), b.transpose(0, 1).flatten(1); a, b = a - a.mean(1, keepdim=True), b - b.mean(1, keepdim=True); out[l].append(((a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1) + 1e-6)).mean().item())
    return [round(float(np.mean(o)), 3) for o in out]


def start(a):
    """start_s.pt: YOLO11s with one class, knows only COCO. start_n.pt: made out of start_s.pt."""
    import torch
    if (HERE / "start_n.pt").exists() and not a.fresh: say(f"{HERE}/start_n.pt is there already (--fresh makes it again)"); return
    torch.manual_seed(0); HERE.mkdir(parents=True, exist_ok=True)
    big = empty("s"); big.load(load(ROOT / "yolo11s.pt")); store(big, HERE / "start_s.pt")
    small = empty("n"); store(small, HERE / "random_n.pt"); pairs = halve(big, small); test = learning_pictures(16, a.size, 1)
    fresh_norms(big, learning_pictures(a.pictures, a.size, 3), a.dev)       # both networks are compared as they behave on our pictures, not on COCO
    say("correlation of the three feature maps with those of the YOLO11s: after cutting", likeness(big, fresh_norms(copy.deepcopy(small), learning_pictures(32, a.size, 3), a.dev), pairs, test, a.dev))
    t = time.time(); refit(big, small, pairs, learning_pictures(a.pictures, a.size, 2), dev=a.dev); fresh_norms(small, learning_pictures(a.pictures, a.size, 3), a.dev)
    say("after refitting", likeness(big, small, pairs, test, a.dev), f"{(time.time() - t) / 60:.1f} min"); store(small, HERE / "start_n.pt")


# ---------------------------------------------------------------- teaching

def settings():
    """The settings of the teacher's own training (scripts/train.py)."""
    from ultralytics.cfg import get_cfg
    return get_cfg(overrides=dict(task="detect", imgsz=640, degrees=10, hsv_h=.02, mixup=.1))


class Lessons:
    """Training batches from number `first` on. The order depends only on the seed, so a resumed run goes on where the old one stopped."""
    def __init__(self, first, last, batch, workers=4, mosaic=1., seed=0, pictures=None, wear=0.):
        """mosaic: this part of the pictures is put together out of four. pictures: the name of a list of `weigh`. wear: this part gets bad quality or bad light on top, each time in another way."""
        import torch
        from ultralytics.data import build_yolo_dataset
        h = settings(); h.mosaic = float(mosaic); weight = json.load(open(HERE / "lists" / f"{pictures}.json")) if pictures else None; d = build_yolo_dataset(h, sorted(weight) if weight else str(DATA / "train.txt"), batch, dict(names={0: "naiwa"}, nc=1, channels=3), mode="train")
        if not mosaic: d.close_mosaic(h)
        order = []; e = 0
        while len(order) < last * batch:
            rng = random.Random(seed + e); k = [i for i, f in enumerate(d.im_files) for _ in range(int(weight[f] + rng.random()))] if weight else list(range(len(d))); rng.shuffle(k); order += k; e += 1       # weight 1.3: always once, in 3 of 10 rounds twice
        if wear: d = Worn(d, wear)
        g = torch.Generator(); g.manual_seed(seed + first)
        self.loader = torch.utils.data.DataLoader(d, batch_sampler=[order[i * batch:(i + 1) * batch] for i in range(first, last)], num_workers=workers, collate_fn=d.collate_fn, worker_init_fn=wake, generator=g, prefetch_factor=2 if workers else None)

    def __iter__(self): return iter(self.loader)


class Worn:
    """Makes a part of the finished training pictures look bad, with worn() and light() of student_detect_pictures.py. The boxes stay where they are."""
    def __init__(self, d, share): self.d, self.share, self.collate_fn = d, share, d.collate_fn

    def __len__(self): return len(self.d)

    def __getitem__(self, i):
        import torch
        import student_detect_pictures as made
        r = self.d[i]
        if random.random() < self.share: r["img"] = torch.from_numpy(np.ascontiguousarray((made.worn if random.random() < .6 else made.light)(random, r["img"].numpy().transpose(1, 2, 0)[..., ::-1].copy(), None, None)[0][..., ::-1].transpose(2, 0, 1)))
        return r


def wake(k):
    import torch
    s = torch.initial_seed() % 2 ** 32; random.seed(s); np.random.seed(s); cv2.setNumThreads(1); torch.set_num_threads(1)


def bridges(student, teacher, dev):
    """Turn the student's feature maps into the teacher's number of channels. Only used while training."""
    import torch
    size = lambda m: [m.model[f].cv2.conv.out_channels for f in m.model[-1].f]
    return torch.nn.ModuleList(torch.nn.Sequential(torch.nn.Conv2d(a, b, 1), torch.nn.SiLU(), torch.nn.Conv2d(b, b, 1)) for a, b in zip(size(student), size(teacher))).to(dev)


def teach(s, t, bridge, gains, top=100):
    """How far the student is from the teacher. s, t: what raw() returns.
    look: the feature maps, as in ultralytics' distill_model (places count as much as the teacher is sure of a 奶蛙 there), plus a little of everywhere else
    say:  the score at every place, also the half sure ones, which tell a lookalike from an empty wall. 0 when both agree
    box:  the 16 votes for each side and the finished box, at the places the teacher likes best"""
    import torch
    import torch.nn.functional as F
    from ultralytics.utils.metrics import bbox_iou
    p = t["scores"].float().sigmoid(); z = s["scores"].float(); sure = p.sum().clamp(min=len(p) / 2)
    answer = (F.binary_cross_entropy_with_logits(z, p, reduction="none") + torch.special.xlogy(p, p) + torch.special.xlogy(1 - p, 1 - p)).sum() / sure
    look = 0; k = 0
    for a, b, f in zip(s["feats"], t["feats"], bridge):
        n = b.shape[2] * b.shape[3]; w = p[:, 0, k:k + n]; k += n; e = (f(a.float()) - b.float()).pow(2).mean(1).flatten(1); look = look + (e * w).sum() / w.sum().clamp(min=1) + .25 * e.mean()
    w, i = p[:, 0].topk(top, 1); i = i[:, None].expand(-1, 64, -1); a, b = (x["boxes"].float().gather(2, i).unflatten(1, (4, 16)).permute(0, 3, 1, 2) for x in (s, t))      # picture, place, side, vote
    votes = (F.kl_div(a.log_softmax(-1), b.log_softmax(-1), log_target=True, reduction="none").sum(-1).mean(-1) * w).sum() / sure
    n = torch.arange(16., device=w.device); a, b = ((x.softmax(-1) * n).sum(-1) * torch.tensor([-1., -1, 1, 1], device=w.device) for x in (a, b)); boxes = ((1 - bbox_iou(a.flatten(0, 1), b.flatten(0, 1), xywh=False, CIoU=True).view_as(w)) * w).sum() / sure
    return dict(look=gains["look"] * look, say=gains["say"] * answer, votes=gains["votes"] * votes, fit=gains["fit"] * boxes)


class Pupil:
    """One student with everything it needs for training."""
    def __init__(self, kind, path, teacher, dev, lr, steps, gains, precise=False, bridge=None):
        import torch
        from ultralytics.utils import IterableSimpleNamespace
        from ultralytics.utils.loss import v8DetectionLoss
        self.kind, self.dev, self.lr, self.steps, self.gains, self.precise = kind, dev, lr, steps, gains, precise; self.net = load(path, dev)
        for k, p in self.net.named_parameters(): p.requires_grad = ".dfl" not in k
        self.net.args = IterableSimpleNamespace(**vars(settings())); self.labels = v8DetectionLoss(self.net); self.bridge = bridges(self.net, teacher, dev); self.bridge.load_state_dict(bridge or self.bridge.state_dict()); self.mean = copy.deepcopy(self.net).eval()
        for p in self.mean.parameters(): p.requires_grad = False
        new = {id(p) for q in self.net.model[-1].cv3 for p in q[-1].parameters()} | {id(p) for p in self.bridge.parameters()}; groups = [dict(params=[], weight_decay=w, k=k) for w, k in ((5e-4, 1), (0, 1), (5e-4, 3), (0, 3))]      # new layers learn three times as fast
        for p in [*self.net.parameters(), *self.bridge.parameters()]:
            if p.requires_grad: groups[2 * (id(p) in new) + (p.ndim < 2)]["params"].append(p)
        self.opt = torch.optim.AdamW(groups, lr=lr); self.sums = defaultdict(float); self.n = 0

    def state(self): return dict(net=self.net.state_dict(), mean=self.mean.state_dict(), bridge=self.bridge.state_dict(), opt=self.opt.state_dict())

    def restore(self, c): self.net.load_state_dict(c["net"]); self.mean.load_state_dict(c["mean"]); self.bridge.load_state_dict(c["bridge"]); self.opt.load_state_dict(c["opt"])

    def rate(self, step):
        warm = min(300, max(1, self.steps // 10)); return self.lr * (min(1, (step + 1) / warm) * (.02 + .98 * (1 + math.cos(math.pi * min(1, step / self.steps))) / 2))

    def step(self, step, batches, answers):
        """batches: the parts of one batch, small enough for the memory."""
        import torch
        self.net.train()
        for g in self.opt.param_groups: g["lr"] = self.rate(step) * g["k"]
        for b, t in zip(batches, answers):
            with torch.autocast(self.dev, torch.bfloat16, enabled=not self.precise): p = self.net.predict(b["x"])
            p = dict(boxes=p["boxes"].float(), scores=p["scores"].float(), feats=p["feats"]); loss, parts = self.labels(p, b); parts = dict(parts); loss = loss.sum() / len(b["x"])
            if t is not None: more = teach(p, t, self.bridge, self.gains); loss = loss + sum(more.values()); parts.update({k: v.detach() for k, v in more.items()})
            (loss / len(batches)).backward()
            for k, v in parts.items(): self.sums[k] = self.sums[k] + v / len(batches)
        self.push = torch.nn.utils.clip_grad_norm_([p for g in self.opt.param_groups for p in g["params"]], 10.); self.opt.step(); self.opt.zero_grad(); self.n += 1; keep = min(.9995, (step + 1) / (step + 20))
        with torch.no_grad():
            pairs = [(a, b) for a, b in zip(self.mean.state_dict().values(), self.net.state_dict().values()) if a.is_floating_point()]; torch._foreach_lerp_([a for a, _ in pairs], [b for _, b in pairs], 1 - keep)

    def report(self):
        """Mean losses since the last report. Reading them waits for the GPU, so not every step."""
        out = {k: float(v) / max(self.n, 1) for k, v in self.sums.items()}; self.sums.clear(); self.n = 0
        if not all(map(math.isfinite, out.values())): sys.exit(f"The loss of student {self.kind} is not a number: {out}. Nothing was saved since the last checkpoint; start the command again, or start again with --fresh and a smaller --lr.")
        return out


def parts(b, size, dev, pixels=640):
    """A batch as small parts on the GPU, made smaller if wanted (the boxes are fractions of the picture)."""
    import torch
    out = []; fit = lambda x: x if x.shape[-1] == pixels else torch.nn.functional.interpolate(x, (pixels, pixels), mode="bilinear", align_corners=False)
    for i in range(0, len(b["img"]), size):
        k = (b["batch_idx"] >= i) & (b["batch_idx"] < i + size); out.append(dict(x=fit(b["img"][i:i + size].to(dev).float() / 255), batch_idx=(b["batch_idx"][k] - i).to(dev), cls=b["cls"][k].to(dev), bboxes=b["bboxes"][k].to(dev)))
    return out


def ask(teacher, batches, dev, precise=False):
    """The teacher's answers. On the GPU float16 is as fast as bfloat16 here and rounds its scores 8 times less."""
    import torch
    with torch.no_grad(), torch.autocast(dev, torch.float16 if dev == MAC else torch.bfloat16, enabled=not precise): return [raw(teacher, b["x"]) for b in batches]


def before(run, kind):
    """Where a second round starts: the weights of an earlier run, and its bridges, so that the first steps are not spent on learning them again."""
    import torch
    last = HERE / run / "last.pt"; old = torch.load(last, map_location="cpu", weights_only=False)["pupils"][kind]["bridge"] if last.exists() else None; return HERE / run / f"{kind}_last.pt", old


def train(a):
    """All students learn from the same pictures and the same answers of the teacher, so the teacher works only once. Goes on at the last checkpoint."""
    import torch
    out = HERE / a.name; out.mkdir(parents=True, exist_ok=True); last = out / "last.pt"; dev = a.dev; torch.manual_seed(a.seed); kinds = a.students.split(","); sizes = [int(x) for x in a.sizes.split(",")]; gains = dict(look=a.look, say=a.say, votes=a.votes, fit=a.fit); asked = [a.steps, a.batch, a.seed, a.plain, a.lr, a.lr_n, gains, kinds]; extra = dict(start=a.start, pictures=a.list and [a.list, hashlib.md5((HERE / "lists" / f"{a.list}.json").read_bytes()).hexdigest()[:8]], sizes=a.sizes, mosaic=a.mosaic, wear=a.wear); asked += [extra] if extra != dict(start=None, pictures=None, sizes="640", mosaic=1., wear=0.) else []; t0 = time.time()       # the list with its checksum: another list would change the order of the pictures in the middle of a run
    old = torch.load(last, map_location="cpu", weights_only=False) if last.exists() and not a.fresh else None; begin, best, spent = (old["step"], old["best"], old["minutes"]) if old else (0, {}, 0.)
    if old and old["asked"] != asked: sys.exit(f"{last} belongs to a run with other settings ({old['asked']} instead of {asked}): use the same ones, another --name, or --fresh to start again")
    if begin >= a.steps: say(f"all {a.steps} steps are done, best mean on val: {best}"); return
    teacher = load(TEACHER, dev, True)
    for p in teacher.parameters(): p.requires_grad = False
    begins = {k: before(a.start, k) if a.start else (HERE / f"start_{k}.pt", None) for k in kinds}; pupils = [Pupil(k, begins[k][0], teacher, dev, a.lr * (a.lr_n if k == "n" else 1), a.steps, gains, a.precise, begins[k][1]) for k in kinds]
    if old:
        for p in pupils: p.restore(old["pupils"][p.kind])
        del old; say(f"going on at step {begin}")
    exam = Exam(a.exam_size); close = int(a.steps * (1 - a.plain)); step = begin; f = open(out / "log.jsonl", "a" if begin else "w")
    if not begin: say(f"teacher on val, {a.exam_size} pixels:", exam.words(exam.take([teacher], dev)[0]))
    if not begin and a.start: say("the students at the start:", *[exam.words(r) for r in exam.take([p.mean for p in pupils], dev)])
    minutes = lambda: spent + (time.time() - t0) / 60

    def keep(): save(dict(step=step, asked=asked, best=best, minutes=minutes(), pupils={p.kind: p.state() for p in pupils}), last)

    while step < a.steps:
        end = close if step < close else a.steps; said = saved = time.time(); n0 = step
        for b in Lessons(step, end, a.batch, a.workers, a.mosaic if step < close else 0., a.seed, a.list, a.wear):
            batches = parts(b, a.part, dev, random.Random(f"{a.seed} {step}").choice(sizes)); answers = ask(teacher, batches, dev, a.precise)
            for p in pupils: p.step(step, batches, answers)
            step += 1
            look = step % a.show == 0 or step == a.steps
            if look:        # stops when a loss is not a number; so what is saved below is always sound
                for p in pupils:
                    r = p.report(); say(f"{p.kind} step {step}/{a.steps}  {minutes():.1f} min  {(time.time() - said) / (step - n0):.2f} s per step  {torch.mps.driver_allocated_memory() / 1e9 if dev == MAC else 0:.1f} GB  lr {p.rate(step):.1e}  push {float(p.push):.1f}  " + "  ".join(f"{k.replace('_loss', '')} {v:.3f}" for k, v in r.items())); f.write(json.dumps(dict(student=p.kind, step=step, minutes=round(minutes(), 1), **{k: round(v, 4) for k, v in r.items()})) + "\n")
                f.flush(); said = time.time(); n0 = step
            if look and (step % a.exam == 0 or step == a.steps):
                for p, r in zip(pupils, exam.take([p.mean for p in pupils], dev)):
                    say(f"{p.kind} step {step} on val:", exam.words(r)); f.write(json.dumps(dict(student=p.kind, step=step, val=r)) + "\n"); store(p.mean, out / f"{p.kind}_last.pt")
                    if r["mean"] > best.get(p.kind, 0): best[p.kind] = r["mean"]; store(p.mean, out / f"{p.kind}_best.pt")
                f.flush(); said = time.time(); n0 = step
            late = look and a.minutes and time.time() - t0 > 60 * a.minutes and step < a.steps
            if late or look and (step % a.exam == 0 or step == a.steps or time.time() - saved > 400): keep(); saved = time.time()
            if late: say(f"stopped at step {step} of {a.steps} after {(time.time() - t0) / 60:.0f} minutes; the same command goes on"); sys.exit(MORE)
            if dev == MAC and step % 100 == 0: torch.mps.empty_cache()
    for p in pupils: say(f"{p.kind}: best mean on val {best[p.kind]:.4f} ({out}/{p.kind}_best.pt); the end is in {p.kind}_last.pt")
    say(f"done after {minutes():.0f} minutes")


def wrong(found, labels):
    """How wrong the answer for a picture is, 0 to 1: the surest box where there is nothing, or the 奶蛙 that is found with the least confidence."""
    return max([c for c, b in found if all(overlap(b, g) < .5 for g in labels)] + [1 - max([c for c, b in found if overlap(b, g) >= .5], default=0.) for g in labels], default=0.)


def weigh(a):
    """Shows every training picture once to the trained student and to the teacher, and writes how often each is to be shown in the next round: up to 4 times as often where the student is wrong and the teacher is not, half as often where the teacher is wrong. Goes on where it stopped; pictures made later are added when it is started again. Training pictures that are nearly the same as a val or test picture, and what was made from them, are not shown at all."""
    import torch
    import student_detect_pictures as made
    for k in ("images", "labels"):      # the old pictures under a second address, because ultralytics writes its .cache file next to the labels of the first picture, and dataset_v15 stays as it is
        link = HERE / "old" / k / "train"; link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink(): link.symlink_to(DATA / k / "train")
    old = Counter(str(HERE / "old" / "images" / "train" / Path(f).name) for f in (DATA / "train.txt").read_text().split() if Path(f).name not in made.left_out()); new = sorted(str(HERE / "pictures" / "images" / "train" / n) for n, r in made.book().items() if made.clean(r, made.left_out())); files = sorted(old) + new; meta = json.load(open(DATA / "meta.json")); assert all(meta[Path(f).name]["split"] == "train" for f in old)
    keep = HERE / "lists" / f"{a.name}.jsonl"; keep.parent.mkdir(parents=True, exist_ok=True); known = {} if a.fresh or not keep.exists() else {x["file"]: x for x in map(json.loads, [r for r in keep.read_text().splitlines() if r.endswith("}")])}; left = [f for f in files if f not in known]; clock = Clock(a.minutes); t0 = time.time()
    teacher, student = load(TEACHER, a.dev, True), load(before(a.start, "s")[0], a.dev, True); read = lambda f: cv2.imread(f)[..., ::-1]; truth = lambda f, w, h: [((x - p / 2) * w, (y - q / 2) * h, (x + p / 2) * w, (y + q / 2) * h) for x, y, p, q in ([*map(float, r.split())][1:] for r in Path(f.replace("/images/", "/labels/")).with_suffix(".txt").read_text().splitlines())]
    with open(keep, "a" if known else "w") as book, torch.no_grad(), torch.autocast(a.dev, torch.float16, enabled=a.dev == MAC), ThreadPoolExecutor(4) as pool:
        book.write("\n")        # if the last line was cut off
        for k in range(0, len(left), a.batch):
            some = left[k:k + a.batch]; ims = [runtime.letterbox(im, a.size, True) for im in pool.map(read, some)]; x = np.concatenate([i[0] for i in ims]); x = torch.from_numpy(np.pad(x, ((0, a.batch - len(some)), (0, 0), (0, 0), (0, 0)))).to(a.dev).float() / 255; both = []
            for m in (student, teacher): r = raw(m, x); e, z = r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy(); both.append([(lambda b, s: [(float(s[j]), b[j].tolist()) for j in runtime.suppress(b, s, .6)])(*runtime.decode(e[i], z[i, 0], a.size, a.size, .02)) for i in range(len(some))])
            for i, f in enumerate(some): _, (w, h), at = ims[i]; gt = [(p + at[0], q + at[1], r + at[0], s + at[1]) for p, q, r, s in truth(f, w, h)]; known[f] = dict(file=f, yes=bool(gt), student=round(wrong(both[0][i], gt), 3), teacher=round(wrong(both[1][i], gt), 3)); book.write(json.dumps(known[f], ensure_ascii=False) + "\n")
            book.flush()
            if k // a.batch % 50 == 0: say(f"{len(known)}/{len(files)} pictures, {time.time() - t0:.0f} s")
            if k + a.batch < len(left): clock.check()
    out = {}
    for f in files: x = known[f]; s, t = x["student"], x["teacher"]; out[f] = round((old[f] ** .5 if f in old else a.new) * (.5 if t > .7 else 1 + 3 * max(0, s - t)), 2)       # train.txt shows some pictures up to 4 times: half of that is enough now
    save_text = lambda name, text: (keep.parent / name).write_text(text); save_text(f"{a.name}.json", json.dumps(out)); save_text(f"{a.name}_disputed.txt", "\n".join(Path(f).name for f in files if known[f]["teacher"] > .7))
    for title, part in (("old pictures", sorted(old)), ("new pictures", new), ("all", files)):
        for y in (True, False): r = [f for f in part if known[f]["yes"] == y]; say(f"{title:<13}{'with 奶蛙' if y else 'without':<10}{len(r):>6}   shown {sum(out[f] for f in r):>6.0f} times a round   student wrong {sum(known[f]['student'] > .5 for f in r):>5}   teacher wrong {sum(known[f]['teacher'] > .5 for f in r):>5}   both {sum(min(known[f]['student'], known[f]['teacher']) > .5 for f in r):>5}")
    say(f"wrote {keep.parent}/{a.name}.json; the pictures where the teacher says something else than the label are in {a.name}_disputed.txt")


# ---------------------------------------------------------------- scores

def overlap(p, q):
    w = min(p[2], q[2]) - max(p[0], q[0]); h = min(p[3], q[3]) - max(p[1], q[1]); i = max(w, 0) * max(h, 0); return i / ((p[2] - p[0]) * (p[3] - p[1]) + (q[2] - q[0]) * (q[3] - q[1]) - i)


def count(conf, rows):
    """As evaluate.py: each box takes the free label it overlaps most, and is right from half on. rows: (name, labels, [(confidence, box)...] surest first)"""
    per = {}
    for name, labels, found in rows:
        left, t, x = list(labels), 0, 0
        for c, b in found:
            if c < conf: break
            best = max(left, key=lambda g: overlap(g, b), default=None)
            if best is not None and overlap(best, b) >= .5: left.remove(best); t += 1
            else: x += 1
        per[name] = t, x, len(left)
    tp, fp, fn = (sum(v[k] for v in per.values()) for k in range(3)); return 2 * tp / max(2 * tp + fp + fn, 1), tp, fp, fn, per


def yes_no(rows, t):
    """As gallery_score.py. rows: (is it a 奶蛙 picture, highest confidence)"""
    tp, fp, fn = sum(y and c >= t for y, c in rows), sum(not y and c >= t for y, c in rows), sum(y and c < t for y, c in rows); return 2 * tp / max(2 * tp + fp + fn, 1), tp, fp, fn


def ranked(rows):
    """Every box found, right or wrong, whatever its confidence; and how many there are to find."""
    out = []
    for _, labels, found in rows:
        left = list(labels)
        for c, b in found:
            best = max(left, key=lambda g: overlap(g, b), default=None); hit = best is not None and overlap(best, b) >= .5; out.append((c, hit))
            if hit: left.remove(best)
    return out, sum(len(r[1]) for r in rows)


def precision(found, total):
    """Average precision: 1 if everything right has a higher confidence than everything wrong."""
    tp, out = 0, 0.
    for k, (_, hit) in enumerate(sorted(found, key=lambda x: -x[0]), 1):
        if hit: tp += 1; out += tp / k
    return out / max(total, 1)


def best_limit(value, grid=range(5, 95)): return max((c / 100 for c in grid), key=lambda c: (value(c), -abs(c - .5)))


def labels(root, split, f, w, h):
    out = []
    for line in (root / "labels" / split / f.name).with_suffix(".txt").read_text().splitlines(): _, x, y, bw, bh = map(float, line.split()); out.append(((x - bw / 2) * w, (y - bh / 2) * h, (x + bw / 2) * w, (y + bh / 2) * h))
    return out


def listing(name, split):
    """The pictures of one set: file, what is known about it, does it show 奶蛙."""
    root = SETS[name]; meta = json.load(open(root / "meta.json"))
    for f in sorted((root / "images" / split).glob("*.jpg")): m = meta.get(f.name, {}); yield f, m, m["has"] == "naiwa" if "has" in m else bool((root / "labels" / split / f.name).with_suffix(".txt").read_text().strip())


class Exam:
    """A quick look at val between the training steps, on the GPU and with squares. The real numbers come from `score`."""
    def __init__(self, size=640):
        self.rows, self.size = [], size
        for n in SETS:
            for f, m, yes in listing(n, "val"):
                w, h = Image.open(f).size; _, (nw, nh), at = runtime.letterbox(np.zeros((h, w, 3), np.uint8), size, True); self.rows.append((n, f, m.get("kind"), yes, [(x0 + at[0], y0 + at[1], x1 + at[0], y1 + at[1]) for x0, y0, x1, y1 in (labels(SETS[n], "val", f, nw, nh) if n != "gallery" else [])]))      # some pictures of that set have no boxes, only yes or no

    def take(self, nets, dev, batch=16):
        """One result for each network, all from the same look at the pictures."""
        import torch
        found = [[] for _ in nets]; read = lambda r: runtime.letterbox(cv2.imread(r[1])[..., ::-1], self.size, True)[0]
        for m in nets: m.eval()
        with torch.no_grad(), torch.autocast(dev, torch.float16, enabled=dev == MAC), ThreadPoolExecutor(4) as pool:
            for k in range(0, len(self.rows), batch):
                x = np.concatenate(list(pool.map(read, self.rows[k:k + batch]))); many = len(x); x = torch.from_numpy(np.pad(x, ((0, batch - many), (0, 0), (0, 0), (0, 0)))).to(dev).float() / 255      # always the same shape: a new one costs the GPU a minute
                for m, out in zip(nets, found):
                    r = raw(m, x); e, z = r["boxes"].float().cpu().numpy(), r["scores"].float().cpu().numpy()
                    for i in range(many): b, s = runtime.decode(e[i], z[i, 0], self.size, self.size, .05); q = runtime.suppress(b, s, .6); out.append([(float(s[j]), b[j].tolist()) for j in q])
        return [self.marks(f) for f in found]

    def marks(self, found):
        data = {n: [(r[1].name, r[4], q) for r, q in zip(self.rows, found) if r[0] == n] for n in SETS}; box = best_limit(lambda c: count(c, data["normal"])[0]); out = {n: count(box, data[n])[0] for n in ("normal", "hard", "animals")}
        top = [(r[3], q[0][0] if q else 0.) for r, q in zip(self.rows, found) if r[0] != "hard" and (r[0] != "animals" or r[2] == "animal_only")]; t = best_limit(lambda c: yes_no(top, c)[0], range(5, 96)); out["yes_no"] = yes_no(top, t)[0]
        order = lambda v: precision([(c, y) for y, c in v], sum(y for y, _ in v)); hits = [ranked(data[n]) for n in ("normal", "hard", "animals")]        # without a limit: moves less by chance, so it shows small differences between two runs better
        return dict(out, mean=sum(out.values()) / 4, box=box, limit=t, order=(sum(precision(*h) for h in hits) / 3 + order(top)) / 2)

    @staticmethod
    def words(r): return f"mean {r['mean']:.4f} | boxes: normal {r['normal']:.3f}  hard {r['hard']:.3f}  animals {r['animals']:.3f} (from {r['box']:.2f}) | yes/no {r['yes_no']:.3f} (from {r['limit']:.2f}) | order {r['order']:.4f}"


def boxes_report(name, split, data, conf, kinds, out):
    """The lines of evaluate.py for one set."""
    F, tp, fp, fn, per = count(conf, data); P, R = tp / max(tp + fp, 1), tp / max(tp + fn, 1); groups = defaultdict(list); rng = random.Random(0)
    for r in data: groups[kinds[r[0]].get("group", r[0])].append((r[0], *per[r[0]]))
    ks = list(groups); boot = []
    for _ in range(1000): t, x, m = (sum(c) for c in zip(*[v[1:] for k in rng.choices(ks, k=len(ks)) for v in groups[k]])); boot.append(2 * t / max(2 * t + x + m, 1))
    boot.sort(); img = [(bool(g), any(c >= conf for c, _ in q)) for _, g, q in data]; itp = sum(g and q for g, q in img); iw = sum(g != q for g, q in img)
    say(f"{split}: images={len(data)} gt={tp + fn} conf={conf:.2f} P={P:.4f} R={R:.4f} F1={F:.4f} 95%CI=[{boot[25]:.4f},{boot[975]:.4f}] tp={tp} fp={fp} fn={fn} imageF1={2 * itp / max(2 * itp + iw, 1):.4f}")
    of = lambda n: kinds[n].get("kind", "all pictures")
    for kind in sorted({of(n) for n in per}):
        rows = [per[n] for n in per if of(n) == kind]; t, x, m = (sum(c) for c in zip(*rows)); say(f"  {kind}: F1={f'{2 * t / (2 * t + x + m):.3f}' if t + m else 'n/a'} tp={t} fp={x} images={len(rows)} images_with_fp={sum(x > 0 for _, x, _ in rows)} fn={sum(m for *_, m in rows)}")
    dragons = [(n, d) for n in per for d in kinds[n].get("nailong", [])]
    if dragons:
        found = {n: [b for c, b in q if c >= conf and not any(overlap(b, g) >= .5 for g in gt)] for n, gt, q in data}; hit = sum(any(overlap(b, d) >= .5 for b in found[n]) for n, d in dragons); say(f"  奶龙 called 奶蛙: {hit} of {len(dragons)}"); out["dragons"] = [hit, len(dragons)]
    animals = defaultdict(lambda: [0, 0])
    for n in per:
        if "animal" in kinds[n]: animals[kinds[n]["animal"]][0] += per[n][1] > 0; animals[kinds[n]["animal"]][1] += 1
    if animals: say("  images with a false box:", ", ".join(f"{k} {x}/{t}" for k, (x, t) in sorted(animals.items(), key=lambda i: -i[1][0]) if x))
    out[name] = dict(F1=round(F, 4), P=round(P, 4), R=round(R, 4), tp=tp, fp=fp, fn=fn, low=round(boot[25], 4), high=round(boot[975], 4), images=len(data))


def band(rows, low, high):
    """Handed to a person, wrongly accepted, wrongly refused, rightly accepted, 奶蛙 pictures among those handed over."""
    ask = [y for y, s in rows if low <= s < high]; return len(ask), sum(not y and s >= high for y, s in rows), sum(y and s < low for y, s in rows), sum(y and s >= high for y, s in rows), sum(ask)


def choose_band(rows, hard, share):
    """The two limits: fewest mistakes on val while no larger share than the teacher's goes to a person; then fewest on the hard set; then the most caution."""
    rank = {}
    for l in range(1, 50):
        for h in range(max(l + 1, 30), 96): n, fp, fn, *_ = band(rows, l / 100, h / 100); rank[l / 100, h / 100] = (fp + fn, sum(band(hard, l / 100, h / 100)[1:3]), -n) if n <= share * len(rows) else (1e9,)
    good = min(rank.values()); same = [k for k, v in rank.items() if v == good]; return same[len(same) // 2]


SHARE = 52 / 601        # of all val pictures the teacher hands this part to a person (model/gallery.json on val)


class Clock:
    """Ends the program with exit code 75 when --minutes are over. Finished parts are on the disk by then."""
    def __init__(self, minutes): self.end = time.time() + 60 * minutes if minutes else None

    def check(self):
        if self.end and time.time() > self.end: say("time is over; the same command goes on"); sys.exit(MORE)


def seen(c, name, n, split, clock):
    """What the runtime finds in each picture of one set: file name, milliseconds, boxes for evaluate.py (surest first), score for the yes/no answer. Kept on the disk, also a set that is only half done when the time is over."""
    keep = HERE / "scores" / "seen" / f"{name}_{split}_{n}.json"; half = keep.with_suffix(".half"); fresh = lambda f: f.exists() and f.stat().st_mtime > Path(c.file).stat().st_mtime
    if fresh(keep): return json.loads(keep.read_text())
    def write(f): f.parent.mkdir(parents=True, exist_ok=True); Path(str(f) + ".new").write_text(json.dumps(out)); os.replace(str(f) + ".new", f)
    out, t0, files = json.loads(half.read_text()) if fresh(half) else [], time.time(), [f for f, *_ in listing(n, split)]; assert [x[0] for x in out] == [f.name for f in files[:len(out)]], half
    for f in files[len(out):]:
        im = np.ascontiguousarray(cv2.imread(f)[..., ::-1]); t = time.perf_counter(); q = sorted(((float(b[4]), list(map(float, b[:4]))) for b in c.find(im, .01, .6)), reverse=True); t = time.perf_counter() - t      # as evaluate.py: opened by OpenCV, overlap up to .6
        out.append((f.name, 1000 * t, q, (round(q[0][0], 4) if q else 0.) if np.array_equal(np.asarray(runtime.open_picture(f)), im) else c.check(f)["score"]))      # as gallery_check.py: opened by Pillow, nearly always the same pixels
        if clock.end and time.time() > clock.end: write(half); clock.check()
    write(keep); half.unlink(missing_ok=True); say(f"[{n}: {len(out)} pictures, {time.time() - t0:.0f} s]"); clock.check(); return json.loads(keep.read_text())


def score(file, split, size=640, given=None, square=False, flip=False, share=SHARE, minutes=0):
    """The numbers of evaluate.py, gallery_score.py and band_score.py for a model in the runtime. `given`: the settings; None = choose them on val."""
    if split == "test" and given is None: sys.exit("test needs settings chosen on val: --set")
    clock = minutes if isinstance(minutes, Clock) else Clock(minutes); file = Path(file).resolve(); name = f"{file.stem}_{size}{'_square' if square else ''}{'_flip' if flip else ''}"; c = runtime.Checker(dict(file=str(file), size=size, square=square, flip=flip, low=0., high=1.)); keep = HERE / "scores" / f"{name}_{split}{'' if given is None or split == 'test' else '_given'}.json"; raws, tops, ways, times = {}, [], [], []
    for n in SETS:
        rows, kinds = [], {}
        for (f, m, yes), (known, ms, q, way) in zip(listing(n, split), seen(c, name, n, split, clock), strict=True):
            assert known == f.name; w, h = Image.open(f).size; times.append(ms); kinds[f.name] = m
            if n != "gallery": rows.append((f.name, labels(SETS[n], split, f, w, h), q))
            if n == "animals" and m.get("kind") != "animal_only": continue
            if n != "hard": tops.append((n, "animal photo" if n == "animals" else m.get("kind"), m.get("has", ""), yes, q[0][0] if q else 0., f.name))
            ways.append((n, yes, way, f.name))
        raws[n] = rows, kinds
    g = given or {}; box = g.get("box") or best_limit(lambda c: count(c, raws["normal"][0])[0]); out = dict(file=str(file), size=size, square=square, flip=flip, split=split, ms=round(float(np.median(times))))
    for n, title in (("normal", "v11 boxes"), ("hard", "hard boxes"), ("animals", "animals boxes")): say("==", title); boxes_report(n, split, raws[n][0], box, raws[n][1], out)
    say("== yes/no"); of = lambda rows: [(r[3], r[4]) for r in rows]; t = g.get("yes") or best_limit(lambda c: yes_no(of(tops), c)[0], range(5, 96)); F = yes_no(of(tops), t); out["yes_no"] = dict(F1=round(F[0], 4), tp=F[1], fp=F[2], fn=F[3], images=len(tops))
    say(f"{split} yes/no: images={len(tops)} threshold={t:.2f} F1={F[0]:.4f} tp={F[1]} fp={F[2]} fn={F[3]}")
    def show(k, rs): F, tp, fp, fn = yes_no(of(rs), t); say(f"  {k}: F1={f'{F:.3f}' if tp + fn else 'n/a'} found {tp}/{tp + fn} wrongly accepted {fp}/{sum(not r[3] for r in rs)}")
    up = [r for r in tops if r[0] == "gallery"]
    for k, n in (("normal", "normal"), ("upload-like", "gallery"), ("animals", "animals")): show(k, [r for r in tops if r[0] == n])
    for k in sorted({r[1] for r in up}): show("  " + k, [r for r in up if r[1] == k])
    show("  upload-like 奶龙 pictures", [r for r in up if r[2] == "nailong"])
    near = HERE / "near_copies.json"; near = {x for v in json.load(open(near)).values() for x in v} if near.exists() else set(); again = lambda n: {n, n.replace("_mix", ""), raws["gallery"][1].get(n, {}).get("src")} & near       # a few pictures of dataset_v15 have nearly the same one in train, for the teacher too
    part = [count(box, [r for r in raws[n][0] if not again(r[0])])[0] for n in ("normal", "hard", "animals")] + [yes_no(of([r for r in tops if not again(r[5])]), t)[0]]; out["unseen"] = round(sum(part) / 4, 4)
    say(f"without the {sum(bool(again(f)) for n in SETS for f in raws[n][1])} pictures that are nearly the same as a training picture: boxes normal {part[0]:.4f}, hard {part[1]:.4f}, animals {part[2]:.4f}, yes/no {part[3]:.4f}, mean {out['unseen']:.4f}")
    pick = lambda *n: [(y, -1. if s is None else s) for k, y, s, _ in ways if k in n]; soft, hard = pick("normal", "gallery", "animals"), pick("hard"); low, high = (g["low"], g["high"]) if "low" in g else choose_band(soft, hard, share)
    say("== yes/no/unsure"); say(split, "limits", low, high); f1 = lambda a, b, c: f"{2 * a / (2 * a + b + c):.3f}" if a + b + c else "n/a"; out["band"] = {}
    for k, *n in (("all but hard", "normal", "gallery", "animals"), ("  normal", "normal"), ("  upload-like", "gallery"), ("  animals", "animals"), ("  hard", "hard")):
        r = pick(*n); u, fp, fn, tp, a = band(r, low, high); say(f"{k}: {len(r)} pictures ({sum(y for y, _ in r)} with 奶蛙) | to a person {u} ({u / len(r):.1%}) | wrongly accepted {fp} | wrongly refused {fn} | F1 of automatic answers {f1(tp, fp, fn)} | F1 if the person is always right {f1(tp + a, fp, fn)}"); out["band"][k.strip()] = dict(images=len(r), person=u, accepted=fp, refused=fn, F1=f1(tp, fp, fn))
    out["mean"] = round((sum(out[n]["F1"] for n in ("normal", "hard", "animals")) + out["yes_no"]["F1"]) / 4, 4); out["settings"] = dict(box=box, yes=t, low=low, high=high); say(f"mean of the four F1 {out['mean']:.4f}, {out['ms']} ms per picture on this computer")
    keep.parent.mkdir(parents=True, exist_ok=True); json.dump(dict(out, pictures=[[n, name, yes, s] for n, yes, s, name in ways]), open(keep, "w"), ensure_ascii=False); say("saved", keep); return out


# ---------------------------------------------------------------- files for the runtime

def export(path, out, bits=16):
    """16 bits per stored weight: with 8 bits the scores moved by up to .05 and one box in seven by more than 3 pixels, with 16 by .002 and a third of a pixel."""
    import torch
    import student_export
    from ultralytics.nn.modules import SPPF
    class Plain(torch.nn.Module):
        def __init__(self, m): super().__init__(); self.m = m
        def forward(self, x): r = raw(self.m, x.float() / 255); return r["boxes"], r["scores"]
    m = load(path); m.fuse(verbose=False); free = {0: "n", 2: "h", 3: "w"}; x = torch.from_numpy(learning_pictures(1, 640)[:, :, :, :480].copy())
    return student_export.export(Plain(m), (x,), out, ("picture",), ("sides", "scores"), dict(picture=free, sides={0: "n", 2: "p"}, scores={0: "n", 2: "p"}), bits)


def same(path, out, n=40, size=640):
    """Compares the runtime with ultralytics' predict on the same weights."""
    from ultralytics import YOLO
    m = YOLO(path); c = runtime.Checker(dict(file=str(out), size=size, low=.08, high=.75)); files = [f for k in SETS for f, *_ in random.Random(0).sample(list(listing(k, "val")), n // 4)]; far = off = lost = total = 0
    for f in files:
        im = runtime.open_picture(f); r = m.predict(im, conf=.01, imgsz=size, verbose=False, device="cpu")[0].boxes; a = np.concatenate([r.xyxy.numpy(), r.conf.numpy()[:, None]], 1); b = c.find(np.asarray(im)); top = [x[0, 4] if len(x) else 0 for x in (a, b)]; off = max(off, abs(top[0] - top[1]))
        for p, q in ((a, b), (b, a)):
            for x in p[p[:, 4] >= .05]:
                total += 1; d = np.abs(q[:, :4] - x[:4]).max(1) if len(q) else np.array([9e9]); j = d.argmin()
                if d[j] > 3: lost += 1
                else: far = max(far, float(d[j])); off = max(off, abs(float(q[j, 4] - x[4])))
    say(f"{Path(out).name}, {size} pixels: {len(files)} pictures, {total // 2} boxes from .05 on, {lost} without a partner, largest distance {far:.3f} pixels, largest difference of a score {off:.4f}")


def finish(a):
    """Exports and scores on val what `train` left behind, shows it next to the teacher and installs the cheapest one that is as good as the best."""
    import shutil
    rows = []; teacher = HERE / "teacher.onnx"; clock = Clock(a.minutes)
    if not teacher.exists(): export(TEACHER, teacher, 32)
    files = [p for r in a.runs.split(",") for k in a.students.split(",") for p in ((HERE / r / f"{k}_best.pt"), (HERE / r / f"{k}_last.pt")) if p.exists()]
    for file in [teacher, *files]:
        if file.stem.endswith("_last") and alike(file, file.with_name(file.name.replace("last", "best"))): continue
        out = file if file == teacher else file.with_name(f"{file.parent.name}_{file.stem}.onnx")
        if file != teacher and (not out.exists() or out.stat().st_mtime < file.stat().st_mtime): export(file, out)
        for way in ["640"] if file == teacher else a.sizes.split(","):
            size, flip, square = int(way.split("+")[0]), "+flip" in way, "+square" in way; done = HERE / "scores" / f"{out.stem}_{size}{'_square' if square else ''}{'_flip' if flip else ''}_val.json"
            if done.exists() and done.stat().st_mtime > out.stat().st_mtime: r = json.load(open(done))
            else: say(f"\n#### {out.stem} at {way} pixels"); r = score(out, "val", size, square=square, flip=flip, minutes=clock)
            kind = "m" if file == teacher else file.stem[0]; rows.append((r, dict(m=68.2, s=21.5, n=6.5)[kind] * (size / 640) ** 2 * (1 + flip) * (1.25 if square else 1), out, f"{out.stem} {way}"))
    say(f"\n{'val':<28}{'work':>6}{'normal':>8}{'hard':>7}{'animals':>9}{'yes/no':>8}{'mean':>8}   to a person / wrongly accepted / wrongly refused (hard set)")
    for r, work, _, name in rows: b, h = r["band"]["all but hard"], r["band"]["hard"]; say(f"{name:<28}{work:>6.1f}{r['normal']['F1']:>8.3f}{r['hard']['F1']:>7.3f}{r['animals']['F1']:>9.3f}{r['yes_no']['F1']:>8.3f}{r['mean']:>8.4f}   {b['person']} / {b['accepted']} / {b['refused']} ({h['person']} / {h['accepted']} / {h['refused']})")
    ours = rows[1:]; wrong = lambda x: sum(x[0]["band"]["all but hard"][k] for k in ("accepted", "refused"))
    if not ours: sys.exit("nothing trained yet")
    best = [x for x in ours if x[0]["mean"] >= max(y[0]["mean"] for y in ours) - a.slack]; best = [x for x in best if wrong(x) <= min(map(wrong, best)) + 1]
    if a.pick and a.pick not in [x[3] for x in ours]: sys.exit(f"--pick must be one of: {', '.join(x[3] for x in ours)}")
    r, _, out, name = next(x for x in ours if x[3] == a.pick) if a.pick else min(best, key=lambda x: (x[1], -x[0]["mean"]))
    MODELS.mkdir(parents=True, exist_ok=True); shutil.copy(out, MODELS / "detect.onnx"); json.dump(dict(file="detect", size=r["size"], square=r["square"], flip=r["flip"], **r["settings"]), open(MODELS / "detect.json", "w"))
    say(f"installed {name} as {MODELS / 'detect.onnx'}{'' if a.pick else f': the cheapest within {a.slack} of the best mean and with at most one mistake more'}. Another one: --pick \"NAME\", with a name of this table")


def alike(a, b):
    """The same weights in both files?"""
    import torch
    return b.exists() and all(torch.equal(x, y) for x, y in zip(load(a).state_dict().values(), load(b).state_dict().values()))


def compare(a):
    """The halved YOLO11n against random weights: the same few steps on the same pictures."""
    import torch
    teacher = load(TEACHER, a.dev); show = {}
    for name in ("start_n", "random_n"):
        torch.manual_seed(0); p = Pupil("n", HERE / f"{name}.pt", teacher, a.dev, a.lr * a.lr_n, 10 ** 6, dict(look=a.look, say=a.say, votes=a.votes, fit=a.fit), a.precise); p.rate = lambda step, p=p: p.lr * min(1, (step + 1) / 10)
        for k, b in enumerate(Lessons(0, a.steps, a.batch, a.workers)):       # the same pictures both times
            q = parts(b, a.part, a.dev); p.step(k, q, ask(teacher, q, a.dev, a.precise))
            if (k + 1) % max(1, a.steps // 4) == 0: r = p.report(); show[name, k + 1] = r; say(f"{name} until step {k + 1}: all {sum(r.values()):.3f}   " + "  ".join(f"{x.replace('_loss', '')} {v:.3f}" for x, v in r.items()))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); q = p.add_subparsers(dest="do", required=True); s = {k: q.add_parser(k) for k in ("start", "compare", "train", "weigh", "export", "same", "score", "finish")}
    for k in ("start", "compare", "train", "weigh"): s[k].add_argument("--dev", default=MAC)
    s["start"].add_argument("--pictures", type=int, default=160); s["start"].add_argument("--size", type=int, default=640); s["start"].add_argument("--fresh", action="store_true")
    for k in ("compare", "train"):
        for n, v in (("batch", 16), ("part", 8), ("workers", 2), ("steps", 6000 if k == "train" else 60)): s[k].add_argument("--" + n, type=int, default=v)       # each worker takes 300 MB and is nearly always waiting
        for n, v in (("lr", 4e-4), ("lr-n", 2.), ("look", 1.), ("say", 1.), ("votes", 1.), ("fit", 2.)): s[k].add_argument("--" + n, type=float, default=v)
        s[k].add_argument("--precise", action="store_true", help="no half precision")
    t = s["train"]; t.add_argument("--students", default="s,n"); t.add_argument("--name", default="train"); t.add_argument("--fresh", action="store_true", help="forget the checkpoint"); t.add_argument("--resume", action="store_true", help="not needed: it always goes on"); t.add_argument("--minutes", type=float, default=0, help="save and stop after so many minutes, with exit code 75"); t.add_argument("--seed", type=int, default=0); t.add_argument("--show", type=int, default=50); t.add_argument("--exam", type=int, default=750); t.add_argument("--plain", type=float, default=.25, help="last part of the training without mosaics")
    t.add_argument("--start", help="go on from an earlier run (its --name) instead of from COCO"); t.add_argument("--list", help="the training pictures: a list of `weigh` instead of dataset_v15/train.txt"); t.add_argument("--sizes", default="640", help="picture sizes; every step takes one of them, one that is named twice comes twice as often"); t.add_argument("--exam-size", type=int, default=640)
    t.add_argument("--mosaic", type=float, default=1., help="this part of the pictures is put together out of four"); t.add_argument("--wear", type=float, default=0., help="this part of the pictures gets bad quality or bad light, another one each time")
    w = s["weigh"]; w.add_argument("name"); w.add_argument("--start", default="train"); w.add_argument("--size", type=int, default=512); w.add_argument("--batch", type=int, default=16); w.add_argument("--new", type=float, default=.7, help="how often a picture of student_detect_pictures.py is shown compared with an old one"); w.add_argument("--fresh", action="store_true")
    s["export"].add_argument("file"); s["export"].add_argument("out"); s["export"].add_argument("--bits", type=int, default=16)
    s["same"].add_argument("file"); s["same"].add_argument("out"); s["same"].add_argument("--size", type=int, default=640)
    s["score"].add_argument("file", help="an .onnx file, or: teacher"); s["score"].add_argument("split", choices=("val", "test")); s["score"].add_argument("--size", type=int, default=640); s["score"].add_argument("--square", action="store_true"); s["score"].add_argument("--flip", action="store_true", help="look at the mirrored picture too"); s["score"].add_argument("--set", help="settings chosen on val: model/student/detect.json, or the word teacher")
    s["finish"].add_argument("--runs", default="train"); s["finish"].add_argument("--students", default="s,n"); s["finish"].add_argument("--sizes", default="640,512,480,640+flip", help="picture sizes; +flip looks at the mirrored picture too, +square fills every picture up to a square, as in the training (about a quarter more work)"); s["finish"].add_argument("--slack", type=float, default=.003); s["finish"].add_argument("--pick")
    for k in ("weigh", "score", "finish"): s[k].add_argument("--minutes", type=float, default=0, help="stop after so many minutes, with exit code 75; the same command goes on")
    a = p.parse_args(argv)
    if a.do == "train" and a.exam % a.show: p.error("--exam must be a multiple of --show")
    if a.do == "export": export(a.file, a.out, a.bits)
    elif a.do == "same": same(a.file, a.out, size=a.size)
    elif a.do == "score":
        given = dict(box=.58, yes=.5, low=.08, high=.75) if a.set == "teacher" else json.load(open(a.set)) if a.set else None      # the teacher's: model/test_results.txt and model/gallery.json
        if a.file == "teacher" and not (HERE / "teacher.onnx").exists(): export(TEACHER, HERE / "teacher.onnx", 32)
        way = dict(size=a.size, square=a.square, flip=a.flip); way.update({k: given[k] for k in way if k in (given or {})})        # the settings also say how large the picture is
        score(HERE / "teacher.onnx" if a.file == "teacher" else Path(a.file), a.split, given=given, minutes=a.minutes, **way)
    else: dict(start=start, compare=compare, train=train, weigh=weigh, finish=finish)[a.do](a)


if __name__ == "__main__": main()
