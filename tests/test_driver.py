#!/usr/bin/env python3
"""Tests of paint.py without the painter and without the networks: crops, masks and order also for awkward pictures, and tools/score.py."""
import os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), os.path.join(HERE, "..", "tools")]
from paint import crop_to, crown_of, importance_map, lamp_map, painting_order, refine_outline, sitter_mask
import score

failed = 0


def check(ok, what, value=0):
    global failed
    failed += not ok
    print("ok   " if ok else "FAIL ", what, f"({value:.3g})")


def sound(m, shape):
    return m.shape == shape and bool(np.isfinite(m).all()) and m.min() >= 0 and m.max() <= 1


rng = np.random.Generator(np.random.PCG64(1))
points = lambda x, y, fw, fh: np.float32([[x + 0.3 * fw, y + 0.4 * fh], [x + 0.7 * fw, y + 0.4 * fh], [x + 0.5 * fw, y + 0.6 * fh], [x + 0.35 * fw, y + 0.8 * fh], [x + 0.65 * fw, y + 0.8 * fh]])
def face_at(x, y, fw, fh):
    return np.array([x, y, fw, fh], float), points(x, y, fw, fh)


# Crops stay inside the photograph, wherever the face is.
photo = rng.integers(0, 255, (1000, 900, 3)).astype(np.uint8)
good = True
for x, y in ((0, 0), (780, 860), (400, 300), (-20, -30), (860, 10)):
    for kind in ("head", "bust"):
        c, (dx, dy) = crop_to(photo, face_at(x, y, 120, 150), kind)
        good &= c.size > 0 and dx >= 0 and dy >= 0 and np.array_equal(c, photo[dy:dy + c.shape[0], dx:dx + c.shape[1]])
check(good, "crops lie inside the photograph")
check(crop_to(photo, None, "bust")[0] is photo, "without a face there is no crop")

# A tall hat, near like the face, before a far background: the crop makes room for it. Without one nothing changes.
face = face_at(390, 420, 120, 150)
def nearness(top):
    near = np.full((1000, 900), 0.1, np.float32)
    near[top:, 370:530] = 0.8
    return near
plain = crop_to(photo, face, "bust")
hair, hat, wall = (crown_of(nearness(t), face) for t in (380, 215, 0))
check(hair == 380 and hat == 215 and wall is None, "the crown of the head is found by its nearness; a wall is not a hat", hat)
same = crop_to(photo, face, "bust", hair)
check(same[1] == plain[1] and same[0].shape == plain[0].shape, "ordinary hair leaves the crop as it was")
tall = crop_to(photo, face, "bust", hat)
check(tall[1][1] < 215 < plain[1][1] and tall[1][1] + tall[0].shape[0] == plain[1][1] + plain[0].shape[0], "a tall hat is not cut off, and the lower edge stays", tall[1][1])

# Pictures without a face, of one colour, or tiny.
for name, im in (("one colour", np.full((300, 240, 3), 127, np.uint8)), ("tiny", rng.integers(0, 255, (20, 20, 3)).astype(np.uint8))):
    shape = im.shape[:2]
    subject = sitter_mask(im, None)
    check(sound(subject, shape), f"{name}, no face: a sitter in the middle", subject.mean())
    check(sound(importance_map(shape, None, subject), shape), f"{name}, no face: importance from 0 to 1")
    order = painting_order(np.zeros(shape, np.float32), subject)
    check(set(np.unique(order)) <= {0, 1, 2, 3} and order.shape == shape, f"{name}: order of the things", order.max())
for value in (0, 1):
    whole = np.full((300, 240), value, np.float32)
    check(np.array_equal(refine_outline(np.full((300, 240, 3), 127, np.uint8), whole), whole), "a mask that is all one thing is left alone", value)

# The same with a face, without the depth model.
im = np.full((500, 400, 3), (90, 110, 100), np.uint8)
cv2.rectangle(im, (150, 60), (250, 160), (30, 30, 160), -1)  # a tall red hat
cv2.ellipse(im, (200, 210), (55, 75), 0, 0, 360, (130, 160, 210), -1)
cv2.rectangle(im, (90, 300), (310, 500), (60, 40, 40), -1)
im = np.clip(im + rng.normal(0, 3, im.shape), 0, 255).astype(np.uint8)
face = face_at(150, 140, 100, 130)
subject = sitter_mask(im, face)
check(sound(subject, (500, 400)) and subject[210, 200] > 0.9 and subject[250, 15] < 0.1, "colour alone finds the sitter", subject.mean())
check(subject[90, 200] > 0.9, "with a tall hat", subject[90, 200])
light = lamp_map(None, subject, face, im)
check(sound(light, (500, 400)), "light without a depth map")
depth = np.where(subject > 0.5, 0.6 + 0.3 * np.exp(-((np.mgrid[0:500, 0:400][1] - 200) / 60.0) ** 2), 0.1).astype(np.float32)
order = painting_order(depth, subject)
check(order[subject <= 0.5].max() == 0 and order[subject > 0.5].min() >= 1, "the background is 0, the sitter 1 and more", order.max())
check(sound(lamp_map(depth, subject, face, im), (500, 400)), "light with a depth map")

# The scores: nothing to pay for the same picture; structure forgives a change of tone but not of form; no seam at the borders.
a = cv2.GaussianBlur(rng.integers(0, 255, (160, 128, 3)).astype(np.uint8), (0, 0), 2)
one = np.ones((160, 128))
darker = (a * 0.7).astype(np.uint8)
check(score.gabor(a, a, one) < 1e-9 and abs(score.structure(a, a, one) - 1) < 1e-6, "a picture is like itself")
check(score.structure(a, darker, one) > 0.95 > 0.5 > score.structure(a, a[::-1], one), "structure: darker is the same, turned over is not", score.structure(a, darker, one))
grey, ramp = np.full((128, 128, 3), 128, np.uint8), np.repeat(np.repeat(np.linspace(100, 156, 128)[None, :, None], 128, 0), 3, 2).round().astype(np.uint8)
rim = np.zeros((128, 128)); rim[:, :6] = 1
mirrored, pad = score.gabor(grey, ramp, rim), np.pad
np.pad = lambda e, *a, **k: e  # as it would be without the mirror: the left border meets the right one
wrapped = score.gabor(grey, ramp, rim)
np.pad = pad
check(mirrored < 0.6 * wrapped, "opposite borders do not meet as an edge, response there against a plain transform", mirrored / wrapped)
print(f"{failed} FAILED" if failed else "all passed")
sys.exit(failed != 0)
