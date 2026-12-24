"""Cut characters out of flat-background pictures and warp them for pasting."""
import cv2, numpy as np


def cutout(img, box):
    """Remove a flat background by flood fill from the edges; None if the result looks unreliable."""
    h, w = img.shape[:2]
    if min(h, w) < 100:
        return None
    edge = np.concatenate([img[0], img[-1], img[:, 0], img[:, -1]]).astype(int)
    bg = np.median(edge, 0)
    if (np.abs(edge - bg).max(1) < 16).mean() < 0.6:
        return None
    near = (np.abs(img.astype(int) - bg).max(2) < 16).astype(np.uint8)
    n, lab = cv2.connectedComponents(near, connectivity=4)
    rim = set(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist()) - {0}
    fg = (~np.isin(lab, list(rim))).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3))))
    if n < 2:
        return None
    k = 1 + int(st[1:, 4].argmax()); x, y, bw, bh, area = st[k]
    if not 0.35 < area / (bw * bh) < 0.95 or area < 0.05 * h * w:
        return None
    if box is not None:
        ix = max(0, min(x + bw, box[2]) - max(x, box[0])) * max(0, min(y + bh, box[3]) - max(y, box[1]))
        if ix / (bw * bh + (box[2] - box[0]) * (box[3] - box[1]) - ix) < 0.88:
            return None
    m = cv2.erode((lab == k).astype(np.uint8), np.ones((3, 3)))
    return img[y:y + bh, x:x + bw], m[y:y + bh, x:x + bw]


def warp_full(c, size, rng, angle=None):
    """Resize so the longer side is `size`, flip at random and rotate (by a random angle unless given)."""
    img, m = c; h, w = m.shape; s = size / max(h, w)
    mirrored = rng.random() < .5
    if mirrored: img, m = img[:, ::-1], m[:, ::-1]
    a = angle if angle is not None else rng.uniform(-100, 100) if rng.random() < .25 else rng.uniform(-15, 15)
    M = cv2.getRotationMatrix2D((w / 2, h / 2), a, s)
    W = int(h * abs(M[0, 1]) + w * abs(M[0, 0])) + 2; H = int(h * abs(M[0, 0]) + w * abs(M[0, 1])) + 2
    M[0, 2] += W / 2 - w / 2; M[1, 2] += H / 2 - h / 2
    fl = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(np.ascontiguousarray(img), M, (W, H), flags=fl), cv2.warpAffine(np.ascontiguousarray(m) * 255, M, (W, H)), s, M, mirrored


def warp(c, size, rng, angle=None):
    """warp_full without the transform: (picture, mask)."""
    return warp_full(c, size, rng, angle)[:2]


# Cutouts whose head is not at the top (lying, upside down, fish) or not there at all: only the 35% rule applies to them.
HEAD_NOT_ON_TOP = set("aag_0069 aag_0070 aag_0188 aag_0283 aag_0497 aag_0173 aag_0474 aag_0401 george_0239 zy_0090 whx_0037 whx_0078".split())


def head_warp(c, stem, warped):
    """Mask of the head (top 40% of the figure) after the same warp; None when the head is elsewhere."""
    if stem is None or stem in HEAD_NOT_ON_TOP: return None
    m = c[1].copy(); m[int(m.shape[0] * .4):] = 0
    if warped[4]: m = m[:, ::-1]
    return cv2.warpAffine(np.ascontiguousarray(m) * 255, warped[3], warped[1].shape[::-1])


def visible_box(owner, j, area, head, min_head=12):
    """Box of figure j's visible part, or None if too hidden. `head` is the full head mask in canvas coordinates.

    Labelled when more than 35% of the figure shows, or more than half of its head: a face peeking out is still 奶蛙.
    """
    mine = owner == j; ys, xs = np.where(mine)
    if len(xs) > .35 * area: return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    if head is None or (mine & head[0]).sum() <= .5 * head[1]: return None
    n, lab = cv2.connectedComponents(mine.astype(np.uint8)); k = np.bincount(lab[mine & head[0]], minlength=n).argmax()
    ys, xs = np.where(lab == k); b = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    return b if min(b[2] - b[0], b[3] - b[1]) >= min_head else None


def head_on_canvas(head, shape, x, y):
    """(boolean canvas mask, full head area) for a head mask pasted with its corner at x, y."""
    if head is None: return None
    out = np.zeros(shape, bool); h, w = head.shape; x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, shape[1]), min(y + h, shape[0])
    if x1 > x0 and y1 > y0: out[y0:y1, x0:x1] = head[y0 - y:y1 - y, x0 - x:x1 - x] > 127
    return out, max(1, (head > 127).sum())
