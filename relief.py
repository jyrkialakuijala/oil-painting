"""How high the paint shall stand, on purpose: the form in stiff paste under the colour (nose, brow, cheeks, jaw, folds), and
details raised in their own colour (spectacle rims, lips, lids, creases of cloth). And where the linen may stay in view.

Heights are in metres on the canvas. A painter cannot dig, so only what stands out is raised, and what lies deep stays thin."""
import cv2
import numpy as np

from outline import oklab


def soft(v, s):
    return cv2.GaussianBlur(v, (0, 0), max(0.3, float(s)))


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def spectacles(light, points):
    """0..1: rims and bridge of spectacles: thin lines that differ from both sides, long, and joined across the nose."""
    h, w = light.shape
    apart = float(np.hypot(*(points[1] - points[0])))
    middle = points[:2].mean(0)
    k = 120 / apart  # worked out with the eyes 120 points apart
    x0, x1 = (int(np.clip(middle[0] + t * 1.25 * apart, 0, w)) for t in (-1, 1))
    y0, y1 = int(np.clip(middle[1] - 0.50 * apart, 0, h)), int(np.clip(middle[1] + 0.62 * apart, 0, h))
    out = np.zeros((h, w), np.float32)
    if apart < 30 or x1 - x0 < 20 or y1 - y0 < 20:
        return out
    part = cv2.resize(light[y0:y1, x0:x1], None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    eyes = (points[:2] - [x0, y0]) * k
    plain = cv2.medianBlur((np.clip(part, 0, 1) * 255).astype(np.uint8), 21).astype(np.float32) / 255
    line = np.abs(part - plain) > 0.09
    n, label, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(line.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3))), connectivity=8)
    # The bridge: a component that crosses the middle between the eyes and goes on far to both sides. Brows do not meet so.
    keep = np.zeros_like(line)
    cx, cy = eyes.mean(0)
    for i in range(1, n):
        x, y, ww, hh, area = stats[i]
        crosses = x < cx - 22 and x + ww > cx + 22 and y < cy + 25 and y + hh > cy - 45
        if crosses and ww > 75 and area < 0.45 * ww * hh + 400:
            keep |= label == i
    if not keep.any():
        return out
    # Neither the lashes behind the glass nor the hair at the temples.
    yy, xx = np.mgrid[0:part.shape[0], 0:part.shape[1]]
    for e in eyes:
        keep &= ((xx - e[0]) / 32) ** 2 + ((yy - e[1]) / 17) ** 2 > 1
    keep &= np.abs(xx - cx) < 128
    out[y0:y1, x0:x1] = cv2.resize(soft(keep.astype(np.float32), 0.8), (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return out


def lips(lab, points):
    """0..1: the red of the lips, without the dark line between them."""
    left, right = points[3], points[4]
    wide = float(np.hypot(*(right - left)))
    h, w = lab.shape[:2]
    if wide < 12:
        return np.zeros((h, w), np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    along = (right - left) / wide
    u = ((xx - left[0]) * along[0] + (yy - left[1]) * along[1]) / wide - 0.5
    v = ((yy - left[1]) * along[0] - (xx - left[0]) * along[1]) / wide
    room = step(0.60, 0.48, np.abs(u)) * step(0.36, 0.22, np.abs(v - 0.02))
    ring = (np.abs(u) < 0.8) & (np.abs(v) < 0.75) & (room < 0.05)
    a = soft(lab[..., 1], 0.02 * wide)
    skin, spread = np.median(a[ring]), a[ring].std() + 0.004
    red = step(0.6, 1.8, (a - skin) / spread)
    light = soft(lab[..., 0], 0.015 * wide)
    slit = step(0.03, 0.10, soft(light, 0.10 * wide) - light)
    return (soft(red * room, 0.02 * wide) * (1 - slit)).astype(np.float32)


def heights(bgr, near, subject, face, strength=1.0):
    """(form, detail): both in metres, for a face of the size it has on the canvas; a canvas 0.4 m high is assumed for the
    details, as brushes go with the format too."""
    h, w = subject.shape
    lab = oklab(bgr)
    light = lab[..., 0].astype(np.float32)
    inside = (subject > 0.5).astype(np.float32)
    inner = soft(cv2.erode(inside, np.ones((3, 3)), iterations=max(1, h // 400)), 0.004 * h) * inside  # down to nothing at the contour
    size = float(face[0][2]) if face is not None else 0.25 * w
    pixel = 0.4 / h

    def within(v, s):
        return soft(v * inside, s) / (soft(inside, s) + 1e-3)

    form = np.zeros((h, w), np.float32)
    if near is not None:
        k = min(1.0, 700 / h)
        z = cv2.resize(near, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        z = cv2.resize(cv2.medianBlur((z * 65535).astype(np.uint16), 5).astype(np.float32) / 65535, (w, h), interpolation=cv2.INTER_CUBIC)
        fine = within(z, 0.018 * size)
        # A bas-relief: what stands before its neighbourhood, at the scale of the nose and at that of the jaw and the head.
        for scale, share in ((0.13, 0.55), (0.38, 0.45)):
            d = fine - within(z, scale * size)
            if face is not None:
                x, y, fw, fh = face[0]
                yy, xx = np.mgrid[0:h, 0:w]
                on = (((xx - x - fw / 2) / fw) ** 2 + ((yy - y - fh / 2) / fh) ** 2 < 0.25) & (inside > 0)
            else:
                on = inside > 0
            most = np.percentile(d[on], 97) + 1e-6 if on.any() else 1.0
            v = np.clip((d / most + 0.25) / 1.25, 0, None)
            form += share * 1.2 * v / np.cbrt(1 + v ** 3)  # what stands out more than anything on the face is held back
        form *= min(0.014 * size * pixel, 1.3e-3) * strength * inner  # a nose stands out by about 1/70 of the width of the face; more than about 1.5e-3 m would crack
        if face is not None:
            x, y, fw, fh = face[0]
            form *= 1 - 0.45 * step(1.0, 1.35, (np.mgrid[0:h, 0:w][0].astype(np.float32) - y) / fh)  # the coat less than the head
    # Creases of cloth, locks, wrinkles: light and dark at small scales, for what lies deep gets less light.
    detail = np.zeros((h, w), np.float32)
    for scale in (0.012, 0.03):
        d = within(light, scale * size) - within(light, 3.0 * scale * size)
        detail += 0.5 * step(0.004, 0.07, d)
    weight = np.full((h, w), 1.8e-4, np.float32)
    if face is not None:
        x, y, fw, fh = face[0]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        on_face = step(1.25, 0.95, np.sqrt(((xx - x - fw / 2) / (0.55 * fw)) ** 2 + ((yy - y - 0.5 * fh) / (0.58 * fh)) ** 2))
        weight *= 1 - 0.65 * on_face  # skin is finished smoother than cloth
    detail = detail * weight * inner
    if face is not None:
        detail = np.maximum(detail, 1.6e-4 * lips(lab, face[1]) * inner)
        detail = np.maximum(detail, 3.0e-4 * spectacles(light, face[1]) * inside)
    return form.astype(np.float32), (detail * strength).astype(np.float32)


def bare_corner(importance, subject, seed, always=False):
    """0..1: a corner that is left thin, so that the weave of the cloth stays in view. Not in every painting: in two of
    three, by the seed. It is the corner that matters least, a lower one rather than an upper one."""
    h, w = subject.shape
    rng = np.random.Generator(np.random.PCG64([seed, 0x11e7]))
    if not always and rng.random() > 2 / 3:
        return np.zeros((h, w), np.float32), ""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    side = min(h, w)
    noise = np.zeros((h, w), np.float32)
    for n in (3, 6, 12, 24, 48):  # pink: the same strength in each octave
        noise += cv2.resize(rng.normal(0, 1, (n, n)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    noise /= noise.std()
    best = None
    for name, cx, cy, handicap in (("upper left", 0, 0, 0.03), ("upper right", w, 0, 0.03), ("lower left", 0, h, 0), ("lower right", w, h, 0)):
        d = np.hypot((xx - cx) / (0.40 * side), (yy - cy) / (0.34 * side))
        cost = float((importance + 0.10 * subject)[d < 1].mean()) + handicap + 0.03 * rng.random()
        if best is None or cost < best[0]:
            best = cost, name, d
    _, name, d = best
    return step(1.0, 0.55, d + 0.10 * noise).astype(np.float32), name
