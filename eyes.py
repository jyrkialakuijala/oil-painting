"""The eyes: where the irises are, which colour they have, and the touches that make them live.

A photograph often leaves an iris nearly black. The painter decides whether it is blue, green or brown, gives it somewhat
more colour than the camera saw, lets the light go through it (in at the side of the lamp, out as a bright crescent
opposite), keeps the shadow of the upper lid, and sets the catchlight last."""
import cv2
import numpy as np

from outline import oklab

KINDS = {"blue": (0.55, -0.050, -0.060), "green": (0.52, -0.060, 0.040), "brown": (0.42, 0.040, 0.075)}  # Oklab


def to_bgr(lab):
    lms = (lab @ np.linalg.inv(np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])).T) ** 3
    rgb = lms @ np.linalg.inv(np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]])).T
    rgb = np.clip(rgb, 0, 1)
    return (np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * np.maximum(rgb, 1e-9) ** (1 / 2.4) - 0.055) * 255)[..., ::-1]


def find_iris(light, at, r0):
    """The likeliest places of the iris near `at`: rows of (how clearly it stands out in Oklab lightness, x, y, radius). Its rim is looked for at
    the sides and below, where no lid covers it: lashes, a brow or a spectacle rim are dark too, but not round there."""
    h, w = light.shape
    look = lambda x, y: light[np.clip(np.round(y).astype(int), 0, h - 1), np.clip(np.round(x).astype(int), 0, w - 1)]
    arcs = [np.radians(np.linspace(a, b, 7)) for a, b in ((-15, 35), (35, 90), (90, 145), (145, 195))]
    t = np.concatenate(arcs)
    cy, cx = np.meshgrid(np.arange(-0.9, 1.25, 0.1) * r0 + at[1], np.arange(-1.7, 1.75, 0.1) * r0 + at[0], indexing="ij")
    found = []
    for r in r0 * np.array([0.84, 0.90, 0.96, 1.02, 1.08]):
        ring = lambda q: look(cx[..., None] + q * r * np.cos(t), cy[..., None] + q * r * np.sin(t))
        step = np.minimum(ring(1.14), ring(1.28)) - np.maximum(ring(0.86), ring(0.72))
        parts = np.sort(np.stack([step[..., 7 * i:7 * i + 7].mean(-1) for i in range(4)], -1).clip(-1, 0.25), -1)
        inside = np.stack([ring(q)[..., 7:21] for q in (0.3, 0.55)], -1).mean((-1, -2))
        beyond = np.stack([ring(q) for q in (1.2, 1.5)], -1).mean((-1, -2))
        pupil = np.clip(inside - np.minimum(look(cx, cy), look(cx, cy + 0.15 * r)), -0.05, 0.15)
        score = 0.45 * pupil + 0.5 * parts[..., 1] + 0.3 * parts.mean(-1) + 0.2 * parts[..., 0] + 0.35 * (beyond - inside) - 0.03 * np.hypot(cx - at[0], cy - at[1]) / r0
        found.append(np.stack([score, cx, cy, np.full_like(cx, r)], -1).reshape(-1, 4))
    found = np.concatenate(found)
    return found[np.argsort(-found[:, 0])[:400]]


def find_pair(light, points, r0):
    """Both eyes look the same way and are of one size: the best pair, not the best of each."""
    one, two = [find_iris(light, p, r0) for p in points]
    move = lambda f, p: (f[:, 1:3] - p) / r0
    apart = np.linalg.norm(move(one, points[0])[:, None] - move(two, points[1])[None], axis=-1)
    total = one[:, None, 0] + two[None, :, 0] - 0.08 * np.maximum(0, apart - 0.45) - 0.15 * np.abs(one[:, None, 3] - two[None, :, 3]) / r0
    i, j = np.unravel_index(total.argmax(), total.shape)
    return [tuple(map(float, one[i])), tuple(map(float, two[j]))]


def colour_of(lab, irises):
    """blue, green or brown: the hue of the irises against a grey in the same light."""
    seen = []
    for _, x, y, r in irises:
        yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
        d = np.hypot(xx - x, yy - y) / r
        ring, around = lab[(d > 0.4) & (d < 0.85) & (yy > y - 0.2 * r)], lab[(d > 1.15) & (d < 1.9) & (np.abs(yy - y) < 0.5 * r)]
        # The white of the eye: the lightest and least coloured points beside the iris.
        white = around[np.argsort(-around[:, 0] + 1.5 * np.hypot(around[:, 1], around[:, 2]))[:max(4, len(around) // 8)]].mean(0)
        ring = ring[np.argsort(ring[:, 0])[len(ring) // 10:len(ring) * 6 // 10]]  # neither lid nor reflections
        seen.append(np.median(ring, 0) - np.array([0, 0.6 * white[1], 0.6 * white[2]]))
    _, a, b = np.mean(seen, 0)
    if b < 0.004 and a < 0.012:
        return "green" if a < -0.010 and b > -0.004 else "blue"
    return "green" if a < 0.002 else "brown"


def light_already(lab, irises):
    """0..1: how far the photograph has light in the irises already, by nature, by the lamp or by retouching. Dark ones, which
    the camera left at Oklab lightness 0.2 to 0.4, need the painter's help; those near 0.6 were often made lighter before."""
    yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]]
    rings = [(np.hypot(xx - x, yy - y) > 0.45 * r) & (np.hypot(xx - x, yy - y) < 0.9 * r) & (yy > y) for _, x, y, r in irises]
    return float(np.clip((np.mean([np.median(lab[ring][:, 0]) for ring in rings]) - 0.40) / 0.18, 0, 1))


def paint_eyes(bgr, points, side=1, strength=0.75, kind=None, at=None):
    """Returns the photograph with the eyes as the painter wants them, the strokes for them, and a word on what was found.
    side: +1 the lamp is at the right, -1 at the left. `at`: the middles of the
    irises, where the search fails. Strokes: (tool, width, thickness, medium, shift, path)."""
    apart = float(np.hypot(*(points[1] - points[0])))
    r0 = 0.093 * apart  # an iris is 0.0117 m wide and the eyes are 0.063 m apart, in nearly everybody
    if r0 < 3 or strength <= 0:
        return bgr, [], "eyes: too small to work on" if strength > 0 else "eyes: left as they are"
    x0, x1 = int(max(0, points[:2, 0].min() - 6 * r0)), int(points[:2, 0].max() + 6 * r0)
    y0, y1 = int(max(0, points[:2, 1].min() - 5 * r0)), int(points[:2, 1].max() + 5 * r0)
    part = bgr[y0:y1, x0:x1]
    lab = oklab(part)
    light = cv2.GaussianBlur(lab[..., 0], (0, 0), 0.10 * r0 + 0.3)
    # Lids and lashes are reddish, irises are not, or much darker: colour helps to tell them apart.
    plain = cv2.GaussianBlur(lab[..., 0] + 1.6 * lab[..., 1] + 0.8 * lab[..., 2], (0, 0), 0.10 * r0 + 0.3)
    irises = find_pair(plain, points[:2] - [x0, y0], r0)
    if at is not None:
        irises = [(1.0, float(p[0]) - x0, float(p[1]) - y0, r0) for p in at]
    clear = [i for i in irises if i[0] > 0.05]
    if not clear:
        return bgr, [], "eyes: no iris is clear enough, they stay as they are"
    kind = kind or colour_of(lab, clear)
    already = light_already(lab, clear)
    play = 1 - 0.8 * already  # what was made light and lively before is not made so a second time
    yy, xx = np.mgrid[0:lab.shape[0], 0:lab.shape[1]].astype(np.float32)
    new, strokes = lab.astype(np.float32).copy(), []
    for _, x, y, r in clear:
        dx, dy = (xx - x) / r, (yy - y) / r
        d = np.hypot(dx, dy)
        ring = (d > 0.45) & (d < 0.9) & (dy > 0)
        middle = np.median(lab[ring], 0)
        below = np.median(light[(d > 1.4) & (d < 2.2) & (dy > 0.5)])
        # Of the disc only the iris: neither the lid, which is lighter, nor its shadow and the lashes at the top.
        lid = np.clip((light - middle[0]) / (0.5 * (below - middle[0]) + 0.02) - 1.0, 0, 1) * np.clip((d - 0.55) / 0.2, 0, 1)
        lid = cv2.GaussianBlur(lid.astype(np.float32), (0, 0), 0.06 * r + 0.3)
        disc = np.clip((1.0 - d) * r / 1.6 + 0.5, 0, 1) * (1 - lid)
        open_ = np.clip((dy + 0.72) / 0.6, 0, 1)
        open_ = open_ * open_ * (3 - 2 * open_)
        # The eye that is there stays: its middle tone is lifted if the camera left it dark, its own colour is strengthened.
        lift = np.clip(0.40 + 0.12 * (KINDS[kind][0] - 0.5) - middle[0], 0, 0.12) * min(1.0, below / 0.55)
        ab = 0.9 * middle[1:] + 0.42 * np.array(KINDS[kind][1:])
        ab = middle[1:] + play * (ab - middle[1:])
        ab = ab * min(1.0, max(0.054, 1.08 * np.hypot(*middle[1:])) / (np.hypot(*ab) + 1e-6))
        crescent = np.exp(-0.5 * ((d - 0.66) / 0.17) ** 2) * np.clip(-side * dx * 0.7 + dy * 0.7 + 0.05, 0, 1)
        spokes = np.cos(15 * np.arctan2(dy, dx) + 2 * np.sin(4 * np.arctan2(dy, dx)))
        pupil = np.clip((0.33 - d) * r / 1.4 + 0.5, 0, 1)
        rim = np.clip((d - 0.78) / 0.16, 0, 1)
        L = lab[..., 0] + open_ * (lift * (1 - 0.7 * rim) + 0.085 * play * crescent + 0.010 * play * spokes * (d > 0.4)) - 0.035 * play * rim * open_
        # The spark of the lamp: the one that is there, or a new one at the side of the lamp.
        spot = np.where((d < 0.75) & (dy > -0.42), cv2.GaussianBlur(lab[..., 0], (0, 0), 0.05 * r + 0.3) - cv2.GaussianBlur(lab[..., 0], (0, 0), 0.35 * r), 0)  # small and lighter than all around it, as no lid is
        sy, sx = np.unravel_index(spot.argmax(), spot.shape)
        there = spot[sy, sx] > 0.09
        cx, cy = (float(sx), float(sy)) if there else (x + 0.33 * side * r, y - 0.27 * r)
        glare = np.clip((lab[..., 0] - middle[0] - 0.10) / 0.10, 0, 1)
        L = L * (1 - pupil * (1 - glare)) + np.minimum(L, 0.17) * pupil * (1 - glare)
        chroma = (0.25 + 0.75 * open_) * (1 + 0.35 * play * crescent) * (1 - 0.9 * pupil) * (1 - glare)
        iris = np.stack([L, ab[0] * chroma, ab[1] * chroma], -1)
        a = (strength * disc * open_)[..., None]
        new = new * (1 - a) + iris * a
        # The white of the eye: a little more light on it at the side of the lamp.
        white = np.clip(1 - np.abs(d - 1.35) / 0.35, 0, 1) * (np.abs(dy) < 0.5) * np.clip((lab[..., 0] - middle[0]) / 0.12, 0, 1) * (np.hypot(lab[..., 1], lab[..., 2]) < 0.05)
        new[..., 0] += 0.03 * strength * play * white * (0.4 + 0.6 * (side * dx > 0))
        size = 0.12 * r
        spark = np.clip((size + 0.4 - np.hypot(xx - cx, yy - cy)) / 0.9 + 0.4, 0, 1)[..., None] * strength * 0.9 * (play if there else 1.0)
        new = new * (1 - spark) + np.array([min(0.96, below + 0.32), -0.002, 0.004]) * spark
        seen = disc * open_
        # The touches, from dark to light: the iris in arcs, its rim, the pupil, the crescent, the catchlight.
        ok = lambda p: 0 <= int(p[1]) < seen.shape[0] and 0 <= int(p[0]) < seen.shape[1] and seen[int(p[1]), int(p[0])] > 0.55
        def arc(q, a, b, width, tool=2, thick=4e-5, shift=0.0, medium=0.32):
            line, runs = [], []
            for t in np.linspace(a, b, max(5, int(abs(b - a) * q * r))):
                p = (x + q * r * np.cos(t), y + q * r * np.sin(t))
                if ok(p):
                    line.append(p)
                elif line:
                    runs.append(line)
                    line = []
            for run in runs + [line]:
                if len(run) > 2:
                    strokes.append((tool, max(1.7, width), thick, medium, shift, np.float32(run) + [x0, y0]))
        turn = np.linspace(0, 2 * np.pi, 9)
        for q in (0.50, 0.72):
            for a, b in zip(turn[:-1], turn[1:]):
                arc(q, a - 0.08, b + 0.08, 0.30 * r)
        arc(0.95, -np.pi, np.pi, 0.15 * r, 5)
        dot = lambda px, py, q: np.float32([(px + q * np.cos(t), py + q * np.sin(t)) for t in np.linspace(0, 5.5, 12)]) + [x0, y0]
        strokes.append((2, max(2.0, 0.42 * r), 5e-5, 0.30, 0.0, dot(x, y, 0.16 * r)))
        out = np.arctan2(0.65, -0.75 * side)
        arc(0.68, out - 0.65, out + 0.65, 0.16 * r, 5, 5e-5, 0.02 * strength * play)
        strokes.append((2, max(2.0, 0.24 * r), 1.0e-4, 0.16, 0.0, dot(cx, cy, 0.05 * r)))
    out = bgr.astype(np.float32).copy()
    changed = np.abs(new - lab).max(-1, keepdims=True) > 1e-5
    out[y0:y1, x0:x1] = np.where(changed, to_bgr(new), part)
    return out, strokes, f"eyes: {kind}, {len(clear)} of 2 irises found, radius {np.mean([i[3] for i in clear]):.1f} points, {100 * already:.0f} % of the light is in the photograph already"
