"""Single hairs before a restless background, traced one by one.

Each is one line from its root on the head to its tip: where the photograph loses it, the cheapest smooth way back is taken.
The background behind a head is mostly out of focus and the hair is not: a hair is a long, narrow, smoothly bending line
with the background on both sides of it, darker or lighter than both. An edge is not (one side only), a blurred bar is too wide."""
import cv2
import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import dijkstra

ANGLES = 24


def shifted(x, dx, dy):
    return cv2.warpAffine(x, np.float32([[1, 0, dx], [0, 1, dy]]), (x.shape[1], x.shape[0]), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def line_strength(light, u):
    """For each direction how far a point is above (first) or below (second) both of its sides, averaged along the line."""
    half = max(1.0, 0.6 * u)
    fine = cv2.GaussianBlur(light, (0, 0), 0.6 * half)
    r = int(np.ceil(12 * u))
    y, x = np.mgrid[-r:r + 1, -r:r + 1].astype(np.float32)
    above, below = [], []
    for k in range(ANGLES):
        t = np.pi * k / ANGLES
        along, across = x * np.cos(t) + y * np.sin(t), -x * np.sin(t) + y * np.cos(t)
        kernel = np.exp(-0.5 * (along / (5 * u)) ** 2 - 0.5 * (across / 0.5) ** 2)
        mean = cv2.filter2D(fine, -1, kernel / kernel.sum(), borderType=cv2.BORDER_REPLICATE)
        near, far = [(shifted(mean, -np.sin(t) * off, np.cos(t) * off), shifted(mean, np.sin(t) * off, -np.cos(t) * off)) for off in (3 * half, 7 * half)]
        for out, sign in ((above, 1), (below, -1)):
            close, wide = [np.minimum(sign * (mean - a), sign * (mean - b)) for a, b in (near, far)]
            # What gains much further out is a wide, blurred thing of the background.
            out.append(np.where(close > 0.6 * wide, close, 0))
    return np.stack(above), np.stack(below)


def trace(strength, allowed, low, high, u):
    """Follows the lines from their strongest points both ways; returns paths of (x, y), and their mean strength."""
    n, h, w = strength.shape
    best, which = strength.max(0), strength.argmax(0)
    top = (best > high) & allowed & (best >= cv2.dilate(best, np.ones((3, 3), np.uint8)))
    ys, xs = np.nonzero(top)
    order = np.argsort(-best[ys, xs])
    used = np.zeros((h, w), np.uint8)
    step, patience = max(1.5, 1.2 * u), 5 * u
    turns = np.array([-1, 0, 1])
    lateral = np.array([-0.8, 0, 0.8])
    paths = []
    for i in order:
        x0, y0 = int(xs[i]), int(ys[i])
        if used[y0, x0]:
            continue
        halves, values = [], []
        for sign in (1, -1):
            x, y, k, bend = float(x0), float(y0), int(which[y0, x0]), sign
            points, seen, faint = [], [], 0.0
            for _ in range(int(600 * u / step)):
                ks = k + turns
                t = np.pi * ks / ANGLES
                px = x + bend * np.cos(t)[:, None] * step - np.sin(t)[:, None] * lateral
                py = y + bend * np.sin(t)[:, None] * step + np.cos(t)[:, None] * lateral
                ix, iy = np.rint(px).astype(int), np.rint(py).astype(int)
                ok = (ix >= 0) & (iy >= 0) & (ix < w) & (iy < h)
                if not ok.all():
                    break
                v = strength[(ks % n)[:, None], iy, ix] * np.array([[0.9], [1], [0.9]])
                a, b = np.unravel_index(int(v.argmax()), v.shape)
                x, y, k = px[a, b], py[a, b], int(ks[a])
                here = float(v[a, b])
                if used[iy[a, b], ix[a, b]] or not allowed[iy[a, b], ix[a, b]]:
                    break
                points.append((x, y)), seen.append(here)
                faint = faint + step if here < low else 0.0
                if faint > patience:
                    del points[-int(patience / step):], seen[-int(patience / step):]
                    break
            halves.append(points), values.append(seen)
        path = halves[1][::-1] + [(float(x0), float(y0))] + halves[0]
        if len(path) * step < 12 * u:
            continue
        path = np.float32(path)
        cv2.polylines(used, [np.round(path).astype(np.int32)], False, 1, max(2, int(2.5 * u)))
        paths.append((path, float(np.mean(values[0] + values[1])), step * len(path)))
    return paths


def smooth(path):
    k = np.float32([1, 4, 6, 4, 1]) / 16
    ends = np.pad(path, ((2, 2), (0, 0)), mode="edge")
    out = np.stack([np.convolve(ends[:, i], k, "valid") for i in (0, 1)], 1)
    out[0], out[-1] = path[0], path[-1]
    return out.astype(np.float32)


def quiet_rows(both, solid, reach, u):
    """The rows where the background has no sharp lines of its own: a far shore or a wall of books is full of them.
    In each row the side with more room decides, by the part of it that is farthest from the sitter."""
    fine = np.maximum(both[0].max(0), both[1].max(0))
    middle = int(np.mean(np.nonzero(solid)[1]))
    room = np.stack([reach[:, :middle].max(1), reach[:, middle:].max(1)], 1)
    left = room[:, 0] > room[:, 1]
    outer = (reach > 0.6 * room.max(1)[:, None]) & (reach > 10 * u) & ((np.arange(solid.shape[1]) < middle)[None] == left[:, None])
    count = lambda x: cv2.GaussianBlur(np.repeat(x.sum(1, dtype=np.float32)[:, None], 3, 1), (0, 0), 25 * u)[:, 1]
    return count((fine > 0.012) & outer) / (count(outer) + 1) < 0.04


def leaving(path, last, u):
    """The place of one end of a line, and the direction in which the line leaves there."""
    far = min(len(path) - 1, max(3, int(6 * u)))
    a, b = (path[-1 - far], path[-1]) if last else (path[far], path[0])
    return b, (b - a) / (np.hypot(*(b - a)) + 1e-6)


def joint(one, two, u, reach, straight):
    """The best way to go on from one line to the other across a gap: (cost, end of one, end of two), or None."""
    best = None
    for a in (0, 1):
        for b in (0, 1):
            (p, dp), (q, dq) = leaving(one, a, u), leaving(two, b, u)
            gap = q - p
            d = float(np.hypot(*gap))
            if not 1e-3 < d <= reach * u:
                continue
            along, back = float(dp @ gap) / d, float(-dq @ gap) / d
            if min(along, back, float(-dp @ dq)) > straight and (best is None or d * (4 - along - back) < best[0]):
                best = d * (4 - along - back), a, b
    return best


def strands(light, both, solid, reach, restless, chin, u, limit=260):
    """Hairs outside the dense part of the sitter: a list of (path, sign, strength), sign > 0 where lighter than the background.
    Short ones count only before a restless background; before a calm one the cover finds them better."""
    allowed = (solid == 0) & (reach < limit * u) & (reach > 1.5 * u)
    beyond = reach > min(limit * u, 0.5 * reach.max())
    calm = cv2.medianBlur(np.round(light * 255).clip(0, 255).astype(np.uint8), 2 * int(13 * u) + 1).astype(np.float32) / 255
    allowed &= quiet_rows(both, solid, reach, u)[:, None]
    brightest = cv2.dilate(calm, np.ones((2 * int(14 * u) + 1,) * 2, np.uint8))
    lines = []
    for sign, s in zip((1, -1), both):
        high = max(0.012, 3 * float(np.percentile(s.max(0)[beyond], 75)))
        for path, mean, length in trace(s, allowed, 0.4 * high, high, u):
            at = tuple(np.round(path).astype(int).T[::-1])
            if length > (18 if reach[at].min() < 30 * u and restless[at].mean() > 0.022 else 35) * u:
                path = smooth(path)
                x, y = np.round(path).astype(int).T
                chord = path[-1] - path[0]
                bow = np.abs((path - path[0]) @ np.float32([-chord[1], chord[0]])).max() / (np.linalg.norm(chord) + 1e-6)
                ruled = length > 90 * u and bow < 0.012 * length  # made by people, unless it goes on where a hair ends
                if abs(chord[0]) > 4 * abs(chord[1]) and bow < 0.04 * length:
                    continue  # level: water, a shelf, a blind; hair falls or curls
                stands_out = float(np.mean(sign * (light[y, x] - calm[y, x])))
                if sign > 0 and (restless[y, x].mean() < 0.022 or np.mean(light[y, x] > brightest[y, x]) < 0.5):
                    continue  # the background, seen between hairs
                if stands_out > 0:
                    lines.append((ruled, -stands_out * length, path, sign, mean))
    # A gap between two dark hairs looks like a light one: of lines side by side the one that stands out more is the hair.
    lines.sort(key=lambda l: l[:2])
    taken, kept = np.zeros(solid.shape, np.uint8), []
    for ruled, _, path, sign, mean in lines:
        x, y = np.round(path).astype(int).T
        if taken[y, x].mean() < 0.4:
            cv2.polylines(taken, [np.round(path).astype(np.int32)], False, 1, max(3, int(4 * u)))
            kept.append((path, sign, mean, ruled))
    # A hair grows from the head, runs beside one that does, or goes on where one ends.
    found, joined = [], (reach < 25 * u).astype(np.uint8)
    joined[chin:] = 0
    while True:
        new = [l for l in kept if (not l[3] and joined[tuple(np.round(l[0]).astype(int).T[::-1])].any())
               or any(l[1] == f[1] and joint(l[0], f[0], u, 75, 0.96) for f in found)]
        if not new:
            return [l[:3] for l in found]
        found += new
        kept = [l for l in kept if not any(l is m for m in new)]
        for path, *_ in new:
            cv2.polylines(joined, [np.round(path).astype(np.int32)], False, 1, int(50 * u))


def even(path, step=1.0):
    """The same line with points at even distances."""
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(path, axis=0).T))])
    keep = np.concatenate([[True], np.diff(d) > 1e-6])
    t = np.arange(0, d[-1], step)
    return np.stack([np.interp(t, d[keep], path[keep, i]) for i in (0, 1)], 1).astype(np.float32)


def bend(path, sigma):
    """A hair has no corners: smoothed along its length, the ends stay."""
    if len(path) < 5:
        return path
    sigma = min(sigma, len(path) / 6)
    r = int(3 * sigma) + 1
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    # Continued beyond the ends by point reflection, so that these stay where they are.
    r = min(r, len(path) - 1)
    k = k[len(k) // 2 - r:len(k) // 2 + r + 1] / k[len(k) // 2 - r:len(k) // 2 + r + 1].sum()
    ends = np.concatenate([2 * path[:1] - path[r:0:-1], path, 2 * path[-1:] - path[-2:-r - 2:-1]])
    return np.stack([np.convolve(ends[:, i], k, "valid") for i in (0, 1)], 1).astype(np.float32)


def joined_up(found, u, reach=75):
    """Pieces of one hair: where one ends another goes on in the same direction. They become one line, across the gap."""
    pieces = [[path, sign, strength * len(path), len(path)] for path, sign, strength in found]
    pairs = []
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            best = joint(pieces[i][0], pieces[j][0], u, reach, 0.86)
            if best is not None:
                pairs.append((best[0], i, best[1], j, best[2]))
    # The best joints first; each end is used once, and no line bites its own tail.
    pairs.sort()
    tied, group = {}, list(range(len(pieces)))
    def root(i):
        while group[i] != i:
            i = group[i]
        return i
    for _, i, a, j, b in pairs:
        if (i, a) in tied or (j, b) in tied or root(i) == root(j):
            continue
        tied[i, a], tied[j, b] = (j, b), (i, a)
        group[root(i)] = root(j)
    out, done = [], set()
    for i in range(len(pieces)):
        if i in done or ((i, 0) in tied and (i, 1) in tied):
            continue  # begin at a free end
        at, into, parts, weight, points, signs = i, 1 if (i, 0) in tied else 0, [], 0.0, 0, 0.0
        while True:
            done.add(at)
            path, sign, w, n = pieces[at]
            parts.append(path if into == 0 else path[::-1])
            weight, points, signs = weight + w, points + n, signs + sign * n
            if (at, 1 - into) not in tied:
                break
            at, into = tied[at, 1 - into]
        out.append((np.concatenate(parts), 1 if signs > 0 else -1, weight / points))
    return out


class WaysToTheHead:
    """The cheapest way from the hair on the head to every point around it: along what is seen of hairs, and downwards
    rather than upwards, for hair falls. Roots below the eyes are the last resort."""

    def __init__(self, both, head_hair, solid, reach, eyes, u, limit=260):
        self.q = q = max(1.0, 1.25 * u)
        h, w = solid.shape
        gh, gw = int(h / q), int(w / q)
        pool = lambda x: cv2.resize(cv2.dilate(x, np.ones((max(1, int(q)),) * 2, np.uint8)), (gw, gh), interpolation=cv2.INTER_LINEAR)
        small = lambda m: cv2.resize(m.astype(np.uint8), (gw, gh), interpolation=cv2.INTER_NEAREST) > 0
        strength = np.stack([pool(np.maximum(a, b)) for a, b in zip(*both)])
        roots = small(head_hair)
        free = (small(solid == 0) & small(reach < limit * u)) | roots
        self.number = np.full((gh, gw), -1, np.int32)
        self.number[free] = np.arange(free.sum())
        self.ys, self.xs = np.nonzero(free)
        rows, cols, costs = [], [], []
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1), (2, 1), (1, 2), (2, -1), (1, -2)):
            for sign in (1, -1):
                ddx, ddy = sign * dx, sign * dy
                x, y = self.xs + ddx, self.ys + ddy
                ok = (x >= 0) & (y >= 0) & (x < gw) & (y < gh)
                ok[ok] = self.number[y[ok], x[ok]] >= 0
                k = int(round(np.arctan2(dy, dx) / np.pi * ANGLES)) % ANGLES
                along = np.clip(strength[k][y[ok], x[ok]] / 0.03, 0, 1)
                length = np.hypot(dx, dy)
                up = max(0.0, -ddy / length)
                rows.append(np.nonzero(ok)[0]), cols.append(self.number[y[ok], x[ok]])
                costs.append(length / (0.08 + along) * (1 + 2.5 * up ** 2))
        n = len(self.xs)
        start = self.number[roots & free]
        if len(start) == 0:
            self.cost, self.before = np.full(n, np.inf), np.full(n, -1)
            return
        # One more node, from which all roots are reached.
        rows.append(np.full(len(start), n)), cols.append(start)
        costs.append(1.0 + 2.5 * np.maximum(0, self.ys[start] - eyes / q) * q / u)
        graph = sparse.csr_matrix((np.concatenate(costs), (np.concatenate(rows), np.concatenate(cols))), (n + 1, n + 1))
        cost, before = dijkstra(graph, indices=n, return_predecessors=True)
        self.cost, self.before = cost[:n], np.where(before[:n] == n, -1, before[:n])

    def at(self, x, y):
        return self.number[min(int(y / self.q), self.number.shape[0] - 1), min(int(x / self.q), self.number.shape[1] - 1)]

    def way(self, x, y):
        """Points from the head to (x, y), or None."""
        i, points = self.at(x, y), []
        if i < 0 or not np.isfinite(self.cost[i]):
            return None
        while i >= 0:
            points.append(((self.xs[i] + 0.5) * self.q, (self.ys[i] + 0.5) * self.q))
            i = self.before[i]
        return np.float32(points[::-1])


def rooted(found, ways, solid, u, rng):
    """One line for each hair, from inside the hair on the head to the tip. What another hair has shown already is not
    painted twice; where two hairs come together they go on side by side."""
    lines, h, w = [], *solid.shape
    whole = []
    for path, sign, strength in joined_up(found, u):
        ends = [ways.cost[i] if (i := ways.at(*p)) >= 0 else np.inf for p in (path[0], path[-1])]
        if not np.isfinite(min(ends)):
            continue
        path = path if ends[0] <= ends[1] else path[::-1]
        whole.append((max(ends), path, sign, strength))
    whole.sort(key=lambda t: -t[0])  # the farthest tips first: their lines explain most of the pieces nearer to the head
    shown = np.zeros((h, w), np.uint8)
    for _, path, sign, strength in whole:
        x, y = np.round(path).astype(int).T
        if shown[y.clip(0, h - 1), x.clip(0, w - 1)].mean() > 0.5:
            continue
        way = ways.way(*path[0])
        if way is None:
            continue
        gap = float(np.hypot(*np.diff(way, axis=0).T).sum()) if len(way) > 1 else 0.0
        if gap > 120 * u and gap > 2.5 * len(path) * 1.5:  # a scrap far out: no hair can be made of it
            continue
        line = bend(even(np.concatenate([way, path]) if len(way) > 1 else path), 7 * u)
        # The root lies in the hair of the head, in the direction the hair comes from.
        d = line[min(len(line) - 1, int(10 * u))] - line[0]
        d = d / (np.hypot(*d) + 1e-6)
        root = line[0] - d * np.arange(int(9 * u), 0, -1)[:, None]
        line = np.concatenate([root, line]).astype(np.float32)
        # Beside its neighbour where it would run on top of it.
        x, y = np.round(line).astype(int).T
        same = shown[y.clip(0, h - 1), x.clip(0, w - 1)].astype(np.float32)
        if same.any():
            t = np.gradient(line, axis=0)
            t /= np.hypot(*t.T)[:, None] + 1e-6
            side = (1 if rng.random() < 0.5 else -1) * rng.uniform(1.5, 5) * u
            beside = cv2.GaussianBlur(same[None], (0, 0), max(1.0, 12 * u), borderType=cv2.BORDER_REPLICATE)[0]
            line = line + np.stack([-t[:, 1], t[:, 0]], 1) * (side * beside)[:, None]
            line = bend(line.astype(np.float32), 4 * u)
        cv2.polylines(shown, [np.round(line).astype(np.int32)], False, 1, max(3, int(4 * u)))
        lines.append((line, sign, strength))
    return lines


def glow(line, light, brightest, u):
    """The longest stretch of a hair that shines: brighter than all of the background beside it."""
    h, w = light.shape
    x, y = np.round(line).astype(int).T
    x, y = x.clip(0, w - 1), y.clip(0, h - 1)
    over = cv2.GaussianBlur((light[y, x] - brightest[y, x])[None].astype(np.float32), (0, 0), max(1.0, 3 * u), borderType=cv2.BORDER_REPLICATE)[0] > 0.01
    best, start = (0, 0), None
    for i, v in enumerate(np.append(over, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            best, start = max(best, (i - start, start)), None
    return line[best[1]:best[1] + best[0]] if best[0] > 14 * u else None


def lay(lines, photo, back, light, hair, u):
    """What to paint of each hair: (path, colour in linear light, cover, glow or None), and the cover of all of them. A hair
    narrower than a point is mixed with what is behind it, and lenses fringe it with false colours: what is darker than the
    background gets the colour of the hair on the head, and as much cover as explains what is seen."""
    h, w = light.shape
    calm = cv2.medianBlur(np.round(light * 255).clip(0, 255).astype(np.uint8), 2 * int(13 * u) + 1).astype(np.float32) / 255
    brightest = cv2.dilate(calm, np.ones((2 * int(14 * u) + 1,) * 2, np.uint8))
    made, cover = [], np.zeros((h, w), np.float32)
    for path, sign, strength in lines:
        x, y = np.round(path).astype(int).T
        x, y = x.clip(0, w - 1), y.clip(0, h - 1)
        seen, behind = np.median(photo[y, x], 0), np.median(back[y, x], 0)
        if sign > 0:
            own, amount = 0.6 * seen + 0.4 * hair, 0.85
        else:
            own = np.minimum(hair, seen)
            amount = np.clip(1.2 * (behind - seen).sum() / max(0.05, (behind - own).sum()), 0.55, 0.95)
        shines = glow(path, light, brightest, u)
        bright = None
        if shines is not None:
            gx, gy = np.round(shines).astype(int).T
            bright = shines, np.percentile(photo[gy.clip(0, h - 1), gx.clip(0, w - 1)], 75, axis=0)
        made.append((path, own, float(amount), bright))
        line = np.zeros((h, w), np.uint8)
        cv2.polylines(line, [np.round(path * 16).astype(np.int32)], False, 255, max(1, int(round(1.2 * u))), cv2.LINE_AA, 4)
        cover = np.maximum(cover, float(amount) * line / 255)
    return made, cover


def on_the_head(light, both, hair_here, u, most=450):
    """Long lines through the hair on the head, light and dark: (path, how much lighter than beside it)."""
    beside = cv2.GaussianBlur(light, (0, 0), 5 * u)
    found = []
    for sign, s in zip((1, -1), both):
        for path, mean, length in trace(s, hair_here, 0.003, 0.008, u):
            if length > 28 * u:
                x, y = np.round(path).astype(int).T
                differs = float(np.clip(np.median(light[y, x] - beside[y, x]) * sign, 0.01, 0.045))
                found.append((length * mean, bend(even(path), 5 * u), sign * differs))
    found.sort(key=lambda f: -f[0])
    return [(p, sign) for _, p, sign in found[:most]]
