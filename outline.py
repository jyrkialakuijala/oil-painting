"""The outline of the sitter, and the thin things that leave it: single hairs, spectacle frames, earrings, glints on lenses.

A mask is too coarse for them. The background is estimated as it would be without the sitter; how far a point is from that,
against how far the sitter's own colour is, tells how much of the point is covered. What is dense belongs to the sitter;
what is thin is taken out as a layer of its own, with its own colour freed from the background that shines through."""
import cv2
import numpy as np

from strands import WaysToTheHead, lay, line_strength, on_the_head, rooted, strands


def oklab(bgr):
    x = bgr[..., ::-1].astype(np.float32) / 255
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)
    lms = np.cbrt(x @ np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]], np.float32).T)
    return lms @ np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]], np.float32).T


def wide_blur(x, s):
    f = int(s / 6)
    if f < 2:
        return cv2.GaussianBlur(x, (0, 0), s)
    h, w = x.shape[:2]
    small = cv2.resize(x, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(small, (0, 0), s / f), (w, h), interpolation=cv2.INTER_LINEAR)


def spread(values, weight, sigmas):
    """Mean of the values where the weight is, carried on outwards: the narrowest blur that finds any decides."""
    out, have = None, None
    for s in sigmas:
        k, v = wide_blur(weight, s), wide_blur(values * (weight[..., None] if values.ndim == 3 else weight), s)
        v = v / (k[..., None] if values.ndim == 3 else k).clip(1e-6)
        t = np.clip(k / 0.05, 0, 1)
        if out is None:
            out, have = v * (t[..., None] if values.ndim == 3 else t), t
        else:
            t = np.minimum(t, 1 - have)
            out, have = out + v * (t[..., None] if values.ndim == 3 else t), have + t
    return out / (have[..., None] if values.ndim == 3 else have).clip(1e-6)


def medians(lab, r):
    k = 2 * int(r) + 1
    return np.stack([cv2.medianBlur(np.round((lab[..., i] + o) * g).clip(0, 255).astype(np.uint8), k).astype(np.float32) / g - o
                     for i, (o, g) in enumerate(((0, 255), (0.25, 510), (0.25, 510)))], -1)


def medians_bgr(bgr, r):
    return cv2.medianBlur(bgr, 2 * int(r) + 1).astype(np.float32) / 255


def ellipse(r):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1, 2 * int(r) + 1))


def outline(bgr, subject, face=None, hairs=None):
    """Returns the mask of what is dense, the cover (0..1) of the thin things outside it, and their colours (b, g, r).
    `hairs`, a dictionary, gets what is to be drawn hair by hair: "loose", "head", and "rest", the cover without them."""
    h, w = subject.shape
    none = subject, np.zeros((h, w), np.float32), bgr
    u = 0.001 * h
    inside = (subject > 0.5).astype(np.uint8)
    if not 0.01 < inside.mean() < 0.99:
        return none
    lab = oklab(cv2.GaussianBlur(bgr, (0, 0), 0.5))
    sky = 1 - cv2.dilate(inside, ellipse(16 * u))
    core = cv2.erode(inside, ellipse(30 * u), borderValue=1)
    if sky.mean() < 0.02 or core.mean() < 0.005:
        return none
    # A median first: what is thin out there must not count as background.
    calm = medians(lab, 8 * u)
    k = int(8 * u) * 2 + 1
    behind = spread(calm, sky.astype(np.float32), [8 * u, 20 * u, 60 * u, 200 * u])
    away = np.linalg.norm(lab - behind, axis=-1)
    noise = np.sqrt(spread(away ** 2, sky.astype(np.float32), [30 * u, 100 * u, 300 * u]).clip(0)) + 0.008
    # How much detail the background has: single lines in it hardly count.
    restless = spread(np.linalg.norm(lab - calm, axis=-1).clip(0, 0.1), sky.astype(np.float32), [30 * u, 100 * u, 300 * u])
    own = spread(lab, core.astype(np.float32), [15 * u, 40 * u, 120 * u])
    contrast = np.linalg.norm(own - behind, axis=-1)
    cover = np.clip((away - 2 * noise) / (0.7 * contrast - 2 * noise).clip(0.03), 0, 1)
    # The mask is cut back only where the background itself is seen, not where the sitter is merely like it.
    band = (sky == 0) & (core == 0)
    seen = (np.linalg.norm(lab - behind, axis=-1) < 0.006 + 1.5 * noise) & (contrast > 0.06 + 6 * noise)
    seen = cv2.GaussianBlur(seen.astype(np.float32), (0, 0), 3 * u)
    solid = np.where(core > 0, 1, np.where(band, (subject > 0.5) & (seen < 0.4), 0)).astype(np.uint8)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, ellipse(4 * u))
    n, label = cv2.connectedComponents(solid)
    keep = np.unique(label[core > 0])
    solid = np.isin(label, keep[keep > 0]).astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(1 - solid, connectivity=4)
    for i in range(1, n):  # holes
        if stats[i, cv2.CC_STAT_AREA] < 0.002 * h * w and not (sky > 0)[label == i].any():
            solid[label == i] = 1
    chin = int(face[0][1] + 0.65 * face[0][3]) if face is not None else h
    # Thin things: joined to the sitter, or small glints close to it; what runs on into the background belongs there.
    reach = cv2.distanceTransform(1 - solid, cv2.DIST_L2, 5)
    limit = 110 * u
    # Thin is what a median takes away; the sitter is filled with background first, so that it does not count as such.
    filled = np.where(cv2.dilate(solid, ellipse(3 * u))[..., None] > 0, behind, lab)
    broad = medians(filled, 13 * u)
    apart = np.linalg.norm(lab - broad, axis=-1)
    grain = np.sqrt(spread(apart ** 2, (sky * (reach > limit)).astype(np.float32), [30 * u, 100 * u, 300 * u]).clip(0)) + 0.006
    cover = np.minimum(cover, np.clip((apart - 2 * grain) / (0.6 * contrast - 2 * grain).clip(0.05), 0, 1))
    # A glint is measured from the background up to white, however dark the sitter is. It is brighter than all of the
    # background around it: a gap between hairs, or a bit of sky beside a hill, is not.
    out_there, around = cv2.dilate(solid, ellipse(3 * u)) == 0, np.ones((2 * int(45 * u) + 1,) * 2, np.uint8)
    highest = np.stack([cv2.dilate(np.where(out_there, calm[..., i], -9).astype(np.float32), around) for i in range(3)], -1)
    lowest = np.stack([cv2.erode(np.where(out_there, calm[..., i], 9).astype(np.float32), around) for i in range(3)], -1)
    foreign = ((lab > highest + 0.02) | (lab < lowest - 0.02)).any(-1)  # a colour that the background near it does not have
    bright = np.maximum(highest[..., 0], 0)
    glint = np.clip((lab[..., 0] - bright - 2 * grain - 0.01) / (0.6 * (1 - bright) - 2 * grain).clip(0.05), 0, 1)
    cover = np.maximum(cover, glint)
    thin = cover * (solid == 0) * (reach < limit)
    # Each thing by itself: the rim of the sitter, where the photograph mixes both, would join them all.
    rim = reach < 2.5 * u
    seeds, weak = thin > 0.5, ((thin > 0.15) & ~rim).astype(np.uint8)
    n, label, stats, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
    strong = np.bincount(label.ravel(), seeds.ravel(), n)
    nearest = np.full(n, 1e9)
    farthest = np.zeros(n)
    np.minimum.at(nearest, label.ravel(), reach.ravel())
    np.maximum.at(farthest, label.ravel(), reach.ravel())
    lin = lambda b: np.where(b <= 0.04045, b / 12.92, ((b + 0.055) / 1.055) ** 2.4).astype(np.float32)
    code = lambda x: np.where(x <= 0.0031308, 12.92 * x, 1.055 * x.clip(1e-9) ** (1 / 2.4) - 0.055)
    photo = lin(bgr.astype(np.float32) / 255)
    back = spread(lin(cv2.medianBlur(bgr, k).astype(np.float32) / 255), sky.astype(np.float32), [8 * u, 20 * u, 60 * u, 200 * u])
    # What belongs to the sitter is like the sitter beside it: in linear light its points lie between that colour and the
    # background's. Jewellery and glints may differ, if they are small, sharp and beside the face; anything else of
    # another colour is a part of the background.
    root = cv2.erode(solid, ellipse(4 * u)).astype(np.float32)
    beside = spread(photo, root, [6 * u, 15 * u, 40 * u])
    line = beside - back
    share = np.sum((photo - back) * line, -1) / (np.sum(line ** 2, -1) + 1e-4)
    off = np.linalg.norm(photo - back - share[..., None] * line, axis=-1) / (np.linalg.norm(photo - back, axis=-1) + 0.01)
    unlike = np.where((share > 0) & (share < 1.4), off, 1)  # a dark frame lies far beyond the skin
    blurred = np.linalg.norm(lab - np.stack([cv2.GaussianBlur(lab[..., i], (0, 0), 3 * u) for i in range(3)], -1), axis=-1)
    total = np.bincount(label.ravel(), thin.ravel(), n) + 1e-6
    unlike = np.bincount(label.ravel(), (unlike * thin).ravel(), n) / total
    sharp = np.bincount(label.ravel(), (blurred * thin).ravel(), n) / (np.bincount(label.ravel(), (away * thin).ravel(), n) + 1e-6)
    size = stats[:, cv2.CC_STAT_AREA]
    beside_face = np.zeros(n, bool)
    if face is not None:
        x, y, fw, fh = face[0]
        cx, cy = stats[:, 0] + stats[:, 2] / 2, stats[:, 1] + stats[:, 3] / 2
        beside_face = (np.abs(cx - x - fw / 2) < 0.85 * fw) & (np.abs(cy - y - 0.55 * fh) < 0.45 * fh)
    alike = unlike < 0.3
    unrest = np.bincount(label.ravel(), (restless * thin).ravel(), n) / total
    strange = np.bincount(label.ravel(), (foreign * thin).ravel(), n) / total
    good = (strong > 3 * u * u) & (farthest < limit - 2) & (unrest < 0.022)  # houses and leaves glitter too
    good &= (alike & (nearest < 5 * u) & (sharp > 0.18)) | ((nearest < 14 * u) & (size < 250 * u * u) & beside_face & (sharp > 0.45) & (strange > 0.5))
    # A long level bar is a shelf, a blind or the water: hair falls or curls.
    good &= ~(alike & (stats[:, 2] > 40 * u) & (stats[:, 2] > 6 * stats[:, 3]))
    good[0] = False
    chosen = good[label]
    chosen |= rim & (cv2.dilate(chosen.astype(np.uint8), ellipse(3 * u)) > 0)  # and its root
    thin = np.where(chosen, thin, 0).astype(np.float32)
    # A hair, narrower than a point of the photograph, has the colour of the hair beside it. Anything else has the colour that
    # is seen along its own middle, where it differs most from the background.
    alike = cv2.dilate((alike[label] & (label > 0)).astype(np.uint8), ellipse(3 * u)) > 0
    middle = away / (cv2.dilate(away * (thin > 0), ellipse(3 * u)) + 1e-3)
    own_colour = spread(photo, (thin * middle ** 6).astype(np.float32), [1.2 * u, 3 * u, 8 * u])
    colour = np.where(alike[..., None], beside, own_colour)
    thin = np.where(thin > 0, np.where(alike, np.clip(share, 0.6 * thin, 1), np.maximum(thin, middle.clip(0, 1) ** 1.5)), 0).astype(np.float32)
    # The colour of the hair: the upper part of the sitter's rim, down to the eyes.
    depth = cv2.distanceTransform(solid, cv2.DIST_L2, 5)
    top = np.nonzero(solid.any(1))[0][0]
    eyes = int(face[1][:2, 1].mean()) if face is not None else top + (h - top) // 4
    rim_hair = photo[:max(eyes, top + 1)][((depth > 4 * u) & (depth < 22 * u))[:max(eyes, top + 1)]]
    hair = np.median(rim_hair, 0) if len(rim_hair) else np.median(photo[solid > 0], 0)
    # Hair by hair, each from the head to its tip.
    light, rest = lab[..., 0], thin
    both = line_strength(light, u)
    smooth_lab = cv2.GaussianBlur(lab, (0, 0), 4 * u)
    hair_lab = np.median(smooth_lab[:max(eyes, top + 1)][((depth > 4 * u) & (depth < 22 * u))[:max(eyes, top + 1)]], 0)
    if face is not None:
        (x, y, fw, fh), nose = face[0], face[1][2]
        skin = np.median(smooth_lab[int(max(0, nose[1] - 0.08 * fh)):int(nose[1] + 0.08 * fh) + 1, int(max(0, nose[0] - 0.25 * fw)):int(nose[0] + 0.25 * fw) + 1].reshape(-1, 3), 0)
        haired = np.linalg.norm(smooth_lab - hair_lab, axis=-1) < np.linalg.norm(smooth_lab - skin, axis=-1)
    else:
        haired = np.ones((h, w), bool)
    haired &= solid > 0
    haired[chin:] = False
    roots = haired & (depth < 14 * u)
    found = strands(light, both, solid, reach, restless, chin, u)
    lines = rooted(found, WaysToTheHead(both, roots, solid, reach, eyes, u), solid, u, np.random.Generator(np.random.PCG64(1))) if found and roots.any() else []
    loose, traced = lay(lines, photo, lin(medians_bgr(bgr, 13 * u)), light, hair, u)
    if lines:
        # Of what the cover has found, the hairs that have a line now are left to it.
        drawn = cv2.dilate((traced > 0.2).astype(np.uint8), ellipse(4 * u)) > 0
        rest = np.where(drawn & alike, 0, thin).astype(np.float32)
        outside = traced * (solid == 0)
        colour = np.where((rest < outside)[..., None], hair, colour)
        thin = np.maximum(rest, outside)
    if hairs is not None:
        inner = haired & (depth > 2 * u)
        if face is not None:  # not on the face: brows, wrinkles and spectacles are drawn otherwise
            yy, xx = np.mgrid[0:h, 0:w]
            inner &= ((xx - x - fw / 2) / (0.47 * fw)) ** 2 + ((yy - y - 0.52 * fh) / (0.50 * fh)) ** 2 > 1
        code8 = lambda c: code(np.asarray(c)).clip(0, 1)
        hairs.update(loose=[(p, code8(c), a, g and (g[0], code8(g[1]))) for p, c, a, g in loose], head=on_the_head(light, both, inner, u), rest=rest)
    mask = cv2.GaussianBlur(solid.astype(np.float32), (0, 0), 0.9 * u)
    return mask, thin, np.round(code(colour).clip(0, 1) * 255).astype(np.uint8)
