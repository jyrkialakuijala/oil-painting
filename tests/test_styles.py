#!/usr/bin/env python3
"""Tests of the styles and of the distortions, without the painter: every style can be read, uses tubes that exist and ends in a
look that differs from all others; the drawing goes where it shall and takes the face along."""
import csv, os, subprocess, sys, tempfile
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import styles
from distortion import LIMITS, cells, distort, source_map
from paint import importance_map

failed = 0


def check(ok, what, value=0):
    global failed
    failed += not ok
    print("ok   " if ok else "FAIL ", what, f"({value:.3g})")


tubes = {r[0] for r in csv.reader(open(os.path.join(HERE, "..", "data", "pigments.csv"))) if r and r[0][:1] != "#"}
own = [s for s in styles.names() if s not in styles.KNOWN]
check(len(own) == 24 and len(set(styles.names())) == 30, "24 styles besides the six", len(own))
looks, good = {}, True
for s in own:
    base, work, drawing, look = styles.load(s)
    looks[s] = {**{f"look {p.split('=')[0]}": p.split("=")[1] for p in look.split(";")}, **{k: str(v) for k, v in {**work, **drawing}.items()}, "from": base}
    names = [n.strip() for n in work.get("palette", "").split(",")]
    if len(names) > 1 and not (set(names) <= tubes and len(names) <= 15 and any("White" in n for n in names)):
        good = False
        print("     ", s, set(names) - tubes)
    good &= bool(styles.about(s)) and all(LIMITS[k][0] <= v <= LIMITS[k][1] for k, v in drawing.items())
check(good, "each has a description, at most 15 tubes that exist, a white, and distortions within their limits")
least = min((sum(looks[a].get(k) != looks[b].get(k) for k in {*looks[a], *looks[b]}), a, b) for a in own for b in own if a < b)
check(least[0] >= 15, f"the two that are most alike ({least[1]}, {least[2]}) differ in so many properties", least[0])

shape = (500, 400)
face = np.array([140, 120, 120, 150], float), np.float32([[176, 180], [224, 180], [200, 210], [182, 240], [218, 240]])
rng = np.random.Generator(np.random.PCG64(1))
photo = cv2.GaussianBlur(rng.integers(0, 255, (*shape, 3)).astype(np.uint8), (0, 0), 3)
flat_importance = lambda s, f: importance_map(s, f, np.ones(s, np.float32))
same = distort(photo, None, face, {"tall": 0.0}, flat_importance, 1)
check(same[0] is photo and same[2] is face, "no distortion leaves the photograph as it is")
for name in own:  # nothing folds over itself
    d = {k: v for k, v in styles.load(name)[2].items() if v and not k.startswith("fac") and k != "flatten"}
    if not d:
        continue
    least = 1
    for seed in range(8 if "waver" in d else 1):
        mx, my = source_map(shape, face, d, seed)
        least = min(least, (np.gradient(mx, axis=1) * np.gradient(my, axis=0) - np.gradient(mx, axis=0) * np.gradient(my, axis=1)).min())
    check(least > 0.05, f"{name}: the drawing does not fold, least area", least)
_, _, new, moved = distort(photo, None, face, {"neck": 1.0}, flat_importance, 1)
check(abs(new[1][:, 1] - face[1][:, 1]).max() < 2 and moved([[200, 400]])[0][1] > 440, "a longer neck leaves the face and lowers the shoulders", moved([[200, 400]])[0][1])
out, _, new, _ = distort(photo, None, face, {"tall": 0.2, "narrow": 0.2, "lean": 0.1}, flat_importance, 1)
eyes = np.array([out[int(p[1]), int(p[0])].astype(float) - photo[int(q[1]), int(q[0])] for p, q in zip(new[1], face[1])])
check(np.abs(eyes).mean() < 12, "the places of the eyes, nose and mouth go along, levels", np.abs(eyes).mean())
check(new[0][3] > 1.1 * face[0][3] and new[0][2] < 0.97 * face[0][2], "a tall narrow head", new[0][3] / new[0][2])
label, middle = cells(shape, 10, rng)
used = np.unique(label).size
check(0.6 * len(middle) < used, "facets fill the picture", used)
a = distort(photo, None, face, styles.load("cubist")[2], flat_importance, 3)[0]
check(np.array_equal(a, distort(photo, None, face, styles.load("cubist")[2], flat_importance, 3)[0]), "the same seed gives the same facets")
try:
    distort(photo, None, face, {"tall": 9}, flat_importance, 1)
    check(False, "a wrong value is refused")
except ValueError:
    check(True, "a wrong value is refused")
# The painter itself takes every look, and each one makes another goal of the same photograph.
painter = os.path.join(HERE, "..", "build", "oilpaint")
with tempfile.TemporaryDirectory() as d:
    h, w = 200, 160
    yy, xx = np.mgrid[0:h, 0:w]
    inside = np.hypot((xx - 80) / 45, (yy - 95) / 60) < 1
    im = np.where(inside[..., None], np.array([120, 160, 215]) * (0.5 + 0.5 * xx / w)[..., None], np.array([120, 110, 70])).astype(np.uint8)
    cv2.imwrite(f"{d}/photo.png", im)
    cv2.imwrite(f"{d}/masks.png", np.where(inside[..., None], [1, 255, 160], [0, 0, 15]).astype(np.uint8))
    goals, taken = {}, 0
    for s in own:
        base, work, _, look = styles.load(s)
        r = subprocess.run([painter, "--photo", f"{d}/photo.png", "--masks", f"{d}/masks.png", "--out", d, "--data", os.path.join(HERE, "..", "data", "pigments.csv"), "--goal", "1",
                            "--style", base, "--look", look, "--support", work.get("support", "linen"), "--palette", work.get("palette", "auto"), "--knife", work.get("knife", "background")], capture_output=True, text=True)
        taken += r.returncode == 0
        if r.returncode:
            print("     ", s, r.stderr.strip())
        else:
            goals[s] = cv2.cvtColor(cv2.imread(f"{d}/target.png"), cv2.COLOR_BGR2LAB).astype(float)
    check(taken == 24, "the painter takes the look of every style", taken)
    near = min((np.sqrt(((goals[a] - goals[b]) ** 2).sum(-1).mean()), a, b) for a in goals for b in goals if a < b)
    check(near[0] > 3, f"the goals that are most alike ({near[1]}, {near[2]}), rms distance in Lab of 8 bits", near[0])
    for look in ("nonsense=1", "body=99", "body=thick", "tool=spoon", "body"):
        r = subprocess.run([painter, "--photo", f"{d}/photo.png", "--masks", f"{d}/masks.png", "--out", d, "--data", os.path.join(HERE, "..", "data", "pigments.csv"), "--goal", "1", "--look", look], capture_output=True, text=True)
        check(r.returncode == 1 and ("style" in r.stderr or "look" in r.stderr), f"refused: {look}")
print(f"{failed} FAILED" if failed else "all passed")
sys.exit(failed != 0)
