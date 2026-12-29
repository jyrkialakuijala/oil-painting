#!/usr/bin/env python3
"""Scores of a painting in even light (flat.png) against what the painter wanted (target.png): butteraugli 3-norm at a
viewing distance where one grid point is half a pixel, and a global log-polar Gabor 3-norm (all scales, whole and face; lightness only). They tell how well the painter reached its
own goal, not whether the goal is good. The environment variable BUTTERAUGLI names the program butteraugli_main."""
import os, subprocess, sys, tempfile
import cv2, numpy as np
BUTTERAUGLI = os.environ.get("BUTTERAUGLI", os.path.expanduser("~/avif-or-jxl/third_party/install/bin/butteraugli_main"))

def lightness(im):
    x = im[..., ::-1].astype(np.float64) / 255
    x = np.where(x <= .04045, x / 12.92, ((x + .055) / 1.055) ** 2.4)
    l = np.cbrt(x @ np.array([[.4122, .5363, .0514], [.2119, .6807, .1074], [.0883, .2817, .63]]).T)
    return l @ np.array([.2105, .7936, -.0041])

def gabor(a, b, weight):
    e = lightness(a) - lightness(b)
    m = 64  # mirrored over the borders, so that opposite borders do not meet as an edge
    d = np.fft.fft2(np.pad(e, m, mode="symmetric"))
    fy, fx = np.meshgrid(np.fft.fftfreq(d.shape[0]), np.fft.fftfreq(d.shape[1]), indexing="ij")
    r, t = np.hypot(fx, fy), np.arctan2(fy, fx)
    r[0, 0] = 1e-9
    total = 0
    for s in range(6):
        radial = np.exp(-.5 * (np.log(r / (.3 / 2 ** s)) / .45) ** 2)
        for k in range(6):
            q = np.abs(t - np.pi * k / 6) % np.pi
            q = np.minimum(q, np.pi - q)
            total = total + np.abs(np.fft.ifft2(d * radial * np.exp(-.5 * (q / .3) ** 2)).real)[m:-m, m:-m] ** 3
    return float((np.sum(total * weight) / np.sum(weight)) ** (1 / 3))

def score(d):
    t, f, m = (cv2.imread(f"{d}/{n}.png") for n in ("target", "flat", "masks"))
    half = [cv2.resize(i, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA) for i in (t, f)]
    w = cv2.resize(m[..., 2], (half[0].shape[1], half[0].shape[0])).astype(np.float64) / 255
    with tempfile.TemporaryDirectory() as tmp:
        for n, i in zip("tf", half):
            cv2.imwrite(f"{tmp}/{n}.png", i)
        out = subprocess.run([BUTTERAUGLI, f"{tmp}/t.png", f"{tmp}/f.png"], capture_output=True, text=True)
    b = [l for l in out.stdout.splitlines() if "3-norm" in l]
    if not b:
        print(f"score.py: butteraugli gave no score for {d} (code {out.returncode}): {out.stderr.strip()[:300]}", file=sys.stderr)
    return {"butteraugli_3norm": float(b[0].split(":")[1]) if b else float("nan"),
            "gabor": gabor(*half, np.ones_like(w)), "gabor_face": gabor(*half, w ** 4)}

if __name__ == "__main__":
    if not os.access(BUTTERAUGLI, os.X_OK):
        sys.exit(f"score.py: no program {BUTTERAUGLI}; set BUTTERAUGLI to butteraugli_main")
    for d in sys.argv[1:]:
        print(d, " ".join(f"{k} {v:.4f}" for k, v in score(d).items()), flush=True)
