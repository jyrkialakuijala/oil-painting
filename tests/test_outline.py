#!/usr/bin/env python3
"""Tests of outline.py on a drawn head: what is thin and belongs to the sitter is found, the background's own things are not."""
import os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from outline import outline

failed = 0


def check(ok, what, value):
    global failed
    failed += not ok
    print("ok   " if ok else "FAIL ", what, f"({value:.3g})")


h, w, k = 1000, 800, 4  # drawn k times larger, so that thin lines cover parts of points
SKIN, HAIR, SKY, FRAME, GOLD = (120, 150, 200), (40, 50, 60), (215, 195, 180), (25, 25, 30), (40, 170, 230)
c = lambda *p: tuple(int(v * k) for v in p)
clear = np.zeros((h * k, w * k, 3), np.uint8)
clear[:] = SKY
clear[780 * k:] = (150, 130, 110)  # a horizon
cv2.line(clear, c(690, 0), c(690, 1000), (60, 80, 70), 3 * k)  # a pole
cv2.line(clear, c(560, 250), c(800, 215), (60, 80, 70), 2 * k)  # a wire that goes behind the head
cv2.fillPoly(clear, [np.int32([c(0, 560), c(150, 540), c(330, 600), c(330, 780), c(0, 780)])], (120, 120, 100))  # a hill: bright sky beside it is no glint
head = clear.copy()
solid = np.zeros((h * k, w * k), np.uint8)
for im, hair, skin in ((head, HAIR, SKIN), (solid, 255, 255)):
    cv2.ellipse(im, c(400, 400), c(190, 250), 0, 0, 360, hair, -1)
    cv2.ellipse(im, c(400, 440), c(160, 210), 0, 0, 360, skin, -1)
    cv2.rectangle(im, c(200, 720), c(600, 1000), hair, -1)
    cv2.rectangle(im, c(340, 600), c(460, 740), skin, -1)
things = {n: np.zeros((h * k, w * k), np.uint8) for n in ("hair", "frame", "earring", "glint")}
def draw(name, colour, f):
    f(head, colour), f(things[name], 255)
draw("hair", HAIR, lambda im, v: cv2.ellipse(im, c(215, 270), c(45, 70), 0, 150, 330, v, int(1.6 * k)))
draw("frame", FRAME, lambda im, v: cv2.ellipse(im, c(575, 400), c(38, 30), 0, -90, 90, v, 4 * k))
draw("earring", GOLD, lambda im, v: cv2.ellipse(im, c(216, 500), c(10, 14), 0, 0, 360, v, 3 * k))
draw("glint", (255, 255, 255), lambda im, v: cv2.line(im, c(596, 385), c(600, 402), v, 4 * k))
small = lambda im: cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
rng = np.random.Generator(np.random.PCG64(1))
photo = np.clip(small(head) + rng.normal(0, 2, (h, w, 3)), 0, 255).round().astype(np.uint8)
truth = {n: small(m) / 255.0 for n, m in things.items()}
sitter = small(solid) / 255.0
rough = cv2.GaussianBlur((sitter > 0.5).astype(np.float32), (0, 0), 4)  # a mask without them, as the depth map gives
face = np.array([240, 230, 320, 420], np.float32), np.zeros((5, 2), np.float32)
mask, cover, colour = outline(photo, rough, face)

outside = sitter < 0.01
def lab(b, g, r):
    return cv2.cvtColor(np.float32([[[b, g, r]]]) / 255, cv2.COLOR_BGR2Lab)[0, 0]
for name, share, want in (("hair", 0.8, HAIR), ("frame", 0.8, FRAME), ("earring", 0.7, GOLD), ("glint", 0.7, (255, 255, 255))):
    # the middle of the thing, clear of the sitter
    core = (truth[name] > 0.6) & outside & (cv2.GaussianBlur(sitter.astype(np.float32), (0, 0), 3) < 0.02)
    found = (cover[core] > 0.3).mean()
    check(found > share, f"{name}: found, share of its middle", found)
    mean = np.median(colour[core & (cover > 0.3)], 0)
    off = float(np.linalg.norm(lab(*mean) - lab(*want)))
    check(off < 25, f"{name}: its own colour, distance in CIELAB", off)
near = cv2.dilate(np.max(list(truth.values()), 0).astype(np.float32), np.ones((9, 9))) > 0.05
stray = (cover > 0.3) & ~near & outside
check(stray.sum() < 60, "nothing else is taken from the background (horizon, pole, wire), points", stray.sum())
check(((mask > 0.5) != (sitter > 0.5)).mean() < 0.006, "the outline of the sitter stays", ((mask > 0.5) != (sitter > 0.5)).mean())
flat = np.full((h, w, 3), 128, np.uint8)
check(outline(flat, rough, face)[1].max() == 0, "nothing is found where there is nothing", 0)
if len(sys.argv) > 1:
    cv2.imwrite(sys.argv[1], np.hstack([photo, np.repeat((cover * 255).astype(np.uint8)[..., None], 3, 2), colour]))
print(f"{failed} FAILED" if failed else "all passed")
sys.exit(failed != 0)
