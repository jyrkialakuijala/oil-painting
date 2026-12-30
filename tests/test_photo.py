#!/usr/bin/env python3
"""Tests of what is done to the photograph before the painter sees it: cleaning.py, eyes.py, and hairs as whole lines (strands.py)."""
import os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from cleaning import quiet, to_bytes
from eyes import find_pair, paint_eyes
from relief import bare_corner, heights
from outline import oklab, outline

failed = 0


def check(ok, what, value):
    global failed
    failed += not ok
    print("ok   " if ok else "FAIL ", what, f"({value:.3g})")


rng = np.random.Generator(np.random.PCG64(3))
h, w = 1000, 800
# A dark gradient in 8 bits, with steps between the levels, and noise of red against green.
ramp = np.repeat(np.linspace(18, 40, w, dtype=np.float32)[None], h, 0)
true = np.stack([ramp * 1.05, ramp, ramp * 0.98], -1)
steps = np.round(true / 3) * 3  # as after strong compression
noisy = steps.copy()
blotch = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), 3)
noisy[..., 2] += 4 * blotch / blotch.std()
noisy[..., 1] -= 2 * blotch / blotch.std()
noisy[400:600, 300:500] = (60, 70, 190)  # a real red thing stays
clean = quiet(np.clip(np.round(noisy), 0, 255).astype(np.uint8))
away = np.ones((h, w), bool)
away[340:660, 240:560] = False
colour = lambda x: np.abs((x[..., 2] - x[..., 1]) - (true[..., 2] - true[..., 1]))[away].mean()
check(colour(clean) < 0.35 * colour(noisy), "false red and green in the dark go away, part that is left", colour(clean) / colour(noisy))
grey = lambda x: np.abs(np.diff(x[20:300].mean(0)[:, 0]))
check(grey(clean).max() < 0.4 * grey(steps).max(), "the steps of a band become a gradient, height of a step against before", grey(clean).max() / grey(steps).max())
check(np.abs(clean[450:550, 350:450] - (60, 70, 190)).max() < 2, "a real colour stays", np.abs(clean[450:550, 350:450] - (60, 70, 190)).max())
edge = clean[500, 296:304, 2]
check(np.diff(edge).max() > 100, "and its edge is as sharp as before", np.diff(edge).max())
level = to_bytes(np.full((200, 200, 3), 20.4, np.float32))
check(abs(level.mean() - 20.4) < 0.02, "the dither keeps values between two levels", abs(level.mean() - 20.4))

# Eyes: a dark blue iris under a lid, a brown one; the discs are found where they are.
for name, iris, ab in (("blue", (92, 62, 40), "blue"), ("brown", (28, 48, 84), "brown")):
    face = np.zeros((600, 900, 3), np.uint8)
    face[:] = (125, 150, 200)
    middle = np.float32([[300, 300], [630, 300]])
    for x, y in middle.astype(int):
        cv2.ellipse(face, (x, y + 4), (75, 30), 0, 0, 360, (205, 212, 215), -1)
        eye = np.zeros((600, 900), np.uint8)
        cv2.ellipse(eye, (x, y + 4), (75, 30), 0, 0, 360, 255, -1)
        disc = np.zeros_like(eye)
        cv2.circle(disc, (x, y), 31, 255, -1)
        face[(disc > 0) & (eye > 0)] = iris
        cv2.ellipse(face, (x, y + 4), (75, 30), 0, 180, 360, (40, 50, 70), 5)
    face = np.clip(cv2.GaussianBlur(face, (0, 0), 1.2) + rng.normal(0, 1.5, face.shape), 0, 255).round().astype(np.uint8)
    points = np.concatenate([middle + [[8, -6], [-7, 5]], np.zeros((3, 2))]).astype(np.float32)
    done, strokes, word = paint_eyes(face, points, 1)
    pair = find_pair(cv2.GaussianBlur(oklab(face)[..., 0], (0, 0), 3), points[:2], 30.7)
    miss = max(np.hypot(p[1] - m[0], p[2] - m[1]) for p, m in zip(pair, middle))
    check(miss < 9, f"{name} eyes: the irises are found, points off", miss)
    check(ab in word, f"{name} eyes: {word}", len(strokes))
    ring = lambda im: oklab(im.astype(np.float32))[318, 312]
    more = np.hypot(*ring(done)[1:]) / np.hypot(*ring(face)[1:])
    check(more > 1.02, f"{name} eyes: more colour than the camera saw, times", more)
    check(np.array_equal(done[:200], face[:200]), "and nothing else of the face changes", 0)
# An iris that is light in the photograph already, by nature or by retouching, gets much less than the dark one.
def eye_pair(iris):
    im = np.full((600, 900, 3), (125, 150, 200), np.uint8)
    for x, y in middle.astype(int):
        cv2.ellipse(im, (x, y + 4), (75, 30), 0, 0, 360, (205, 212, 215), -1)
        cv2.circle(im, (x, y), 27, iris, -1)
        cv2.circle(im, (x, y), 9, (25, 22, 20), -1)
    return cv2.GaussianBlur(im, (0, 0), 1.2)


def change(iris):
    im = eye_pair(iris)
    d = np.abs(oklab(np.float32(paint_eyes(im, points, 1, at=middle)[0])) - oklab(np.float32(im)))
    return np.mean([d[int(y) + 14:int(y) + 22, int(x) - 14:int(x) + 14].mean() for x, y in middle])


dark, pale = change((62, 42, 28)), change((160, 150, 120))
check(pale < 0.4 * dark, "light irises are changed less than dark ones, ratio", pale / dark)
check(paint_eyes(face, points, 1, 0)[1] == [], "with strength 0 the eyes stay as they are", 0)

# Relief: what is near stands high, nothing outside the sitter, and a corner of bare cloth in some paintings only.
yy, xx = np.mgrid[0:600, 0:480].astype(np.float32)
sitter = (np.hypot((xx - 240) / 150, (yy - 320) / 220) < 1).astype(np.float32)
near = np.clip(0.2 + 0.4 * sitter + 0.3 * sitter * np.exp(-0.5 * (((xx - 240) / 22) ** 2 + ((yy - 330) / 45) ** 2)), 0, 1)
bust = np.full((600, 480, 3), (140, 160, 205), np.uint8)
box = (np.array([120, 130, 240, 360.]), np.float32([[185, 270], [295, 270], [240, 345], [200, 410], [280, 410]]))
cv2.ellipse(bust, (240, 410), (40, 13), 0, 0, 360, (90, 90, 190), -1)
form, detail = heights(bust, near, sitter, box)
check(form[330, 240] > 3 * form[330, 160] and form[330, 240] > 4e-4, "the nose stands out of the face, m", form[330, 240])
check(form[sitter == 0].max() == 0 and detail[sitter == 0].max() == 0, "nothing is built on the background", 0)
check(detail[405:415, 220:260].mean() > 3 * detail[300:320, 150:180].mean() + 3e-5, "the lips are raised, m", detail[405:415, 220:260].mean())
check(heights(bust, near, sitter, box, 0)[0].max() == 0, "with strength 0 nothing is built", 0)
bare = [bare_corner(0.1 + 0.8 * sitter, sitter, seed)[1] != "" for seed in range(300)]
check(0.55 < np.mean(bare) < 0.78, "cloth stays in view in about two of three paintings", np.mean(bare))

# One hair with a gap where the photograph loses it: still a single line, and it begins in the hair of the head.
im = np.full((h, w, 3), (235, 230, 225), np.uint8)
cv2.ellipse(im, (450, 400), (190, 250), 0, 0, 360, (40, 50, 60), -1)
cv2.ellipse(im, (450, 440), (160, 210), 0, 0, 360, (120, 150, 200), -1)
head = (im[..., 0] < 200).astype(np.uint8)
t = np.linspace(0, 1, 60)
line = np.stack([290 - 150 * t ** 1.3, 270 + 330 * t], 1)
cv2.polylines(im, [np.int32(line[:26] * 16)], False, (50, 60, 70), 2, cv2.LINE_AA, 4)
cv2.polylines(im, [np.int32(line[33:] * 16)], False, (50, 60, 70), 2, cv2.LINE_AA, 4)
im = np.clip(im + rng.normal(0, 1, im.shape), 0, 255).round().astype(np.uint8)
hairs = {}
face = np.array([290, 230, 320, 420], np.float32), np.float32([[370, 380], [530, 380], [450, 450], [390, 540], [510, 540]])
outline(im, cv2.GaussianBlur(head.astype(np.float32), (0, 0), 3), face, hairs)
long = [p for p, *_ in hairs["loose"] if np.linalg.norm(p - line[-3], axis=1).min() < 12]
check(len(long) == 1, "a hair with a gap is one line", len(long))
if long:
    p = long[0]
    check(head[int(p[0][1]), int(p[0][0])] == 1, "it begins on the head", 1)
    off = max(np.linalg.norm(p - q, axis=1).min() for q in line[3:-3] if head[int(q[1]), int(q[0])] == 0)  # where it can be seen
    check(off < 8, "and follows the hair all the way to its tip, points off", off)
    check(np.linalg.norm(np.diff(p, axis=0), axis=1).max() < 4, "without a jump", np.linalg.norm(np.diff(p, axis=0), axis=1).max())
print(f"{failed} FAILED" if failed else "all passed")
sys.exit(failed != 0)
