"""Drawing that departs from the photograph on purpose: long necks and heads, large eyes, a leaning head, wavering
outlines, facets, flat areas. All of it is one map from the painting to the photograph, so that the depth map and the
places of the eyes go along."""
import cv2
import numpy as np

# name: (least, most)
LIMITS = {
    "tall": (0, 0.5),          # the whole figure is stretched upwards by this share
    "neck": (0, 1.5),          # the neck is longer by this share of the height of the face, times 0.35
    "narrow": (-0.3, 0.4),     # the head is narrower
    "head": (-0.2, 0.4),       # and larger
    "eyes_larger": (0, 0.6),
    "lean": (-0.35, 0.35),     # rad, the head to its left or right
    "waver": (0, 0.2),         # outlines swing by this share of the width of the face
    "facets": (0, 40),         # number of facets along the height, 0: none
    "facet_shift": (0, 0.3),   # by how much neighbouring facets disagree, in facets
    "facet_flat": (0, 1),      # how far a facet has one colour
    "flatten": (0, 1),         # areas of nearly one colour become one
}


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def pink(shape, scale, rng):
    """Pink noise, the same strength in each octave, the largest waves `scale` points long; variance 1."""
    h, w = shape
    n = np.zeros(shape, np.float32)
    while scale > 0.02 * max(h, w):
        n += cv2.resize(rng.normal(0, 1, (int(h / scale) + 3, int(w / scale) + 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) * (scale / max(h, w))
        scale /= 2
    return n / (n.std() + 1e-9)


def cells(shape, count, rng):
    """Facets: number of the cell at each point, and the middles of the cells. A power diagram on a slanted grid: the
    edges are straight, and the cells differ in size."""
    h, w = shape
    size = h / count
    c, s = np.cos(0.6), np.sin(0.6)  # cells are longer along this direction
    slant = np.array([[0.80 * c, 0.80 * s], [-1.25 * s, 1.25 * c]], np.float32) / size
    ys, xs = np.mgrid[0:int(h / size) + 2, 0:int(w / size) + 2].astype(np.float32)
    middle = np.stack([xs.ravel(), ys.ravel()], -1) * size + rng.uniform(-0.48, 0.48, (xs.size, 2)).astype(np.float32) * size
    weight = rng.uniform(0, 0.55, len(middle))
    best, label = np.full(shape, np.inf, np.float32), np.zeros(shape, np.int32)
    r = int(2.4 * size) + 2
    for i, (mx, my) in enumerate(middle):
        x0, x1, y0, y1 = max(0, int(mx) - r), min(w, int(mx) + r), max(0, int(my) - r), min(h, int(my) + r)
        if x0 >= x1 or y0 >= y1:
            continue
        dx, dy = np.arange(x0, x1, dtype=np.float32)[None] - mx, np.arange(y0, y1, dtype=np.float32)[:, None] - my
        d = (slant[0, 0] * dx + slant[0, 1] * dy) ** 2 + (slant[1, 0] * dx + slant[1, 1] * dy) ** 2 - weight[i]
        won = d < best[y0:y1, x0:x1]
        best[y0:y1, x0:x1][won] = d[won]
        label[y0:y1, x0:x1][won] = i
    return label, middle


def source_map(shape, face, want, seed):
    """For each point of the painting its place in the photograph (x, y), without the facets."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rng = np.random.Generator(np.random.PCG64([seed, 0xd157]))
    get = lambda k: want.get(k, 0)
    if face is None:
        x, y, fw, fh = 0.32 * w, 0.22 * h, 0.36 * w, 0.42 * h
        eyes = []
    else:
        (x, y, fw, fh), eyes = face[0], face[1][:2]
    cx, cy = x + fw / 2, y + fh / 2
    if get("waver") > 0:
        a = get("waver") * fw * (1 if face is None else 1 - 0.4 * np.exp(-(((xx - cx) / (0.5 * fw)) ** 2 + ((yy - cy * (1 + get("tall"))) / (0.5 * fh)) ** 2)))
        du, dv = a * pink(shape, 0.9 * fh, rng), 0.5 * a * pink(shape, 0.9 * fh, rng)
        for _ in range(12):  # a drawing may swing, but not fold over itself: then the swing is made smaller
            area = (1 + np.gradient(du, axis=1)) * (1 + np.gradient(dv, axis=0)) - np.gradient(du, axis=0) * np.gradient(dv, axis=1)
            if area.min() > 0.25:
                break
            du, dv = 0.85 * du, 0.85 * dv
        xx, yy = xx + du, yy + dv
    if get("lean"):  # about the chin, less and less towards the shoulders
        px, py = cx, (y + fh) * (1 + get("tall"))
        turn = get("lean") * smooth(py + 0.75 * fh, py - 0.15 * fh, yy) * smooth(2.4 * fw, 0.9 * fw, np.abs(xx - px))
        dx, dy = xx - px, yy - py
        xx, yy = px + np.cos(turn) * dx + np.sin(turn) * dy, py + np.cos(turn) * dy - np.sin(turn) * dx
    yy = yy / (1 + get("tall"))
    if get("neck") > 0:  # the rows between the chin and the shoulders are spread out
        top, more, long = y + 0.95 * fh, 0.35 * fh * get("neck"), 0.30 * fh
        yy = np.where(yy < top, yy, np.where(yy < top + long + more, top + (yy - top) * long / (long + more), yy - more))
    if get("head"):
        r = np.hypot((xx - cx) / (1.25 * fw), (yy - cy) / (1.15 * fh))
        k = 1 / (1 + get("head") * smooth(1.35, 0.45, r))
        xx, yy = cx + (xx - cx) * k, (y + fh) + (yy - y - fh) * k
    if get("narrow"):
        k = 1 + get("narrow") * smooth(1.9 * fw, 0.45 * fw, np.abs(xx - cx)) * smooth(y + 1.7 * fh, y + 0.9 * fh, yy)
        xx = cx + (xx - cx) * k
    for ex, ey in eyes:
        r = np.hypot((xx - ex) / (0.30 * fw), (yy - ey) / (0.20 * fh))
        k = 1 / (1 + get("eyes_larger") * smooth(1, 0.35, r))
        xx, yy = ex + (xx - ex) * k, ey + (yy - ey) * k
    return xx.astype(np.float32), yy.astype(np.float32)


def carry(points, mx, my):
    """Where points of the photograph come to lie in the painting."""
    out = []
    for px, py in np.asarray(points, np.float32).reshape(-1, 2):
        d = (mx - px) ** 2 + (my - py) ** 2
        i = int(np.argmin(d))
        out.append([i % mx.shape[1], i // mx.shape[1]])
    return np.float32(out)


def distort(bgr, near, face, want, importance, seed):
    """The photograph as it shall be drawn. Returns it, the depth map, the face, and a function that carries points along.
    importance(shape, face): 0..1, where facets and flat areas spare the drawing."""
    keep = lambda p: np.asarray(p, np.float32).reshape(-1, 2)
    for k, v in want.items():
        if k not in LIMITS or not LIMITS[k][0] <= v <= LIMITS[k][1]:
            raise ValueError(f"no such distortion: {k} = {v}")
    if not any(want.values()):
        return bgr, near, face, keep
    h, w = bgr.shape[:2]
    mx, my = source_map((h, w), face, want, seed)
    if face is not None:
        x, y, fw, fh = face[0]
        ring = carry([[x, y + fh / 2], [x + fw, y + fh / 2], [x + fw / 2, y], [x + fw / 2, y + fh]], mx, my)
        points = carry(face[1], mx, my)
        box = np.array([ring[0, 0], ring[2, 1], max(8, ring[1, 0] - ring[0, 0]), max(8, ring[3, 1] - ring[2, 1])], float)
        new = box, points.astype(face[1].dtype)
    else:
        new = None
    moved = lambda p: carry(p, mx, my)
    take = lambda im: cv2.remap(im, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    out, depth = take(bgr), None if near is None else take(near).clip(0, 1)
    weight = importance((h, w), new)
    if want.get("flatten", 0) > 0:  # areas like cut paper; the eyes and the mouth keep their drawing
        s = 500 / max(h, w)
        small = cv2.resize(out, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        flat = cv2.medianBlur(cv2.pyrMeanShiftFiltering(small, 10, 26), 5)
        flat = cv2.resize(flat, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        t = (want["flatten"] * (1 - 0.75 * smooth(0.60, 0.95, weight)))[..., None]
        out = np.clip(out + (flat - out) * t, 0, 255).astype(np.uint8)
    if want.get("facets", 0) >= 2:
        rng = np.random.Generator(np.random.PCG64([seed, 0xface]))
        label, middle = cells((h, w), want["facets"], rng)
        size, n = h / want["facets"], len(middle)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        spare = 1 - 0.75 * smooth(0.60, 0.95, weight)
        shift = rng.normal(0, want.get("facet_shift", 0) * size, (n, 2)).astype(np.float32)
        turn = rng.normal(0, 0.8 * want.get("facet_shift", 0), n).astype(np.float32)[label] * spare
        dx, dy = xx - middle[label, 0], yy - middle[label, 1]
        fx = middle[label, 0] + np.cos(turn) * dx - np.sin(turn) * dy + shift[label, 0] * spare
        fy = middle[label, 1] + np.sin(turn) * dx + np.cos(turn) * dy + shift[label, 1] * spare
        out = cv2.remap(out, fx.astype(np.float32), fy.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        count = np.maximum(1, np.bincount(label.ravel(), minlength=n))
        mean = np.stack([np.bincount(label.ravel(), out[..., c].ravel(), minlength=n) / count for c in range(3)], -1).astype(np.float32)
        # Each plane goes from light to dark on its own: that makes it lean.
        way = rng.uniform(0, 2 * np.pi, n).astype(np.float32)[label]
        lean = np.clip((np.cos(way) * dx + np.sin(way) * dy) / size, -1, 1)[..., None]
        flat = mean[label] * (1 + 0.42 * lean)
        out = np.clip(out + (flat - out) * (want.get("facet_flat", 0) * spare)[..., None], 0, 255).astype(np.uint8)
    return out, depth, new, moved
