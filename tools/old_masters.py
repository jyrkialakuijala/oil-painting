#!/usr/bin/env python3
"""Statistics of painted portraits, for the goal of the painter: tools/old_masters.py PICTURE... [--csv FILE]

Lengths are in heights of the picture; lightness and colour are Oklab. Photographs of paintings differ in exposure, so
only medians and quartiles over many pictures mean something."""
import argparse, csv, os, sys
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from paint import find_face


def oklab(bgr):
    c = bgr[..., ::-1].astype(np.float32) / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    lms = np.cbrt(c @ np.array([[0.4122, 0.5363, 0.0514], [0.2119, 0.6807, 0.1074], [0.0883, 0.2817, 0.6300]]).T)
    return (lms @ np.array([[0.2105, 0.7936, -0.0041], [1.9780, -2.4286, 0.4506], [0.0259, 0.7828, -0.8087]]).T).astype(np.float32), c @ [0.2126, 0.7152, 0.0722]


def measure(bgr):
    h = 800
    bgr = cv2.resize(bgr, (round(bgr.shape[1] * h / bgr.shape[0]), h), interpolation=cv2.INTER_AREA)
    m = round(0.02 * h)
    bgr = bgr[m:-m, m:-m]
    lab, y = oklab(bgr)
    L = lab[..., 0]
    r = {f"L{p}": float(np.percentile(L, p)) for p in (1, 5, 25, 50, 75, 95, 99)}
    r["skew"] = float(((y - y.mean()) ** 3).mean() / y.std() ** 3)
    r["a"], r["b"] = float(lab[..., 1].mean()), float(lab[..., 2].mean())
    # Slope of the amplitude spectrum, 1/f^k, over 10 .. 200 cycles for the height, under a Hann window.
    n = min(L.shape)
    s = L[:n, (L.shape[1] - n) // 2:][:n, :n]
    f = np.abs(np.fft.fft2((s - s.mean()) * np.hanning(n)[:, None] * np.hanning(n)))
    k = np.hypot(*np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n))
    e = np.geomspace(10, 200, 13)
    amp = [f[(k >= p) & (k < q)].mean() for p, q in zip(e, e[1:])]
    r["slope"] = float(-np.polyfit(np.log(np.sqrt(e[1:] * e[:-1])), np.log(amp), 1)[0])
    face = find_face(bgr)
    if face is None:
        return r
    fx, fy, fw, fh = face[0]
    H, W = L.shape
    yy, xx = np.mgrid[0:H, 0:W]
    d = np.hypot((xx - fx - fw / 2) / fw, (yy - fy - fh * 0.42) / fh)
    skin = d < 0.42
    ground = (d > 1.25) & (yy < fy + 0.8 * fh)
    r["face"], r["face5"], r["face95"] = (float(np.percentile(L[skin], p)) for p in (50, 5, 95))
    soft = cv2.GaussianBlur(L, (0, 0), 0.12 * fw)
    left, right = (float(np.median(soft[skin & (side * (xx - fx - fw / 2) > 0.15 * fw)])) for side in (-1, 1))
    r["sides"], r["face_a"], r["face_b"] = abs(left - right), float(np.median(lab[skin][:, 1])), float(np.median(lab[skin][:, 2]))
    if ground.sum() > 0.03 * H * W:
        r["ground"], r["ground_a"], r["ground_b"] = (float(np.median(lab[ground][:, i])) for i in range(3))
        band = cv2.GaussianBlur(lab, (0, 0), 0.004 * h) - cv2.GaussianBlur(lab, (0, 0), 0.05 * h)
        w = ground & cv2.erode(ground.astype(np.uint8), np.ones((31, 31))).astype(bool)
        if w.sum() > 1000:  # of patches of 0.004 .. 0.05 heights: how restless the ground is
            r["ground_patch_L"], r["ground_patch_ab"] = float(band[w][:, 0].std()), float(np.hypot(band[w][:, 1].std(), band[w][:, 2].std()))
        r["ground_fall"] = float(np.percentile(cv2.GaussianBlur(L, (0, 0), 0.05 * h)[ground], 95) - np.percentile(cv2.GaussianBlur(L, (0, 0), 0.05 * h)[ground], 5))
    return r


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("pictures", nargs="+")
    a.add_argument("--each", action="store_true", help="a column for each picture, not quartiles")
    o = a.parse_args()
    cv2.setNumThreads(1)
    rows = [measure(cv2.imread(p)) for p in o.pictures]
    keys = max(rows, key=len)
    if o.each:
        print(f"{'':16s}" + " ".join(f"{os.path.basename(os.path.dirname(p) or p)[-9:]:>9s}" for p in o.pictures))
    for k in keys:
        v = [r.get(k, float("nan")) for r in rows]
        print(f"{k:16s}" + (" ".join(f"{x:9.3f}" for x in v) if o.each else " ".join(f"{x:8.3f}" for x in np.nanpercentile(v, [10, 25, 50, 75, 90])) + f"   n={np.isfinite(v).sum()}"))
