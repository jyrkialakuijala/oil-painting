#!/usr/bin/env python3
"""viewer.html for a painted object: one file with the shader and the data (relief, oil, spectral reflectance).

usage: make_viewer.py OUTPUT_DIRECTORY [ROWS]
The 16-band reflectance goes into 8 principal components, 8 bits each; the largest error is printed."""
import base64, gzip, json, os, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
d, rows = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1500
raw = np.fromfile(f"{d}/object.bin", np.float32)
w, h, pixel, bands = int(raw[0]), int(raw[1]), float(raw[2]), int(raw[3])
n = w * h
height, oil = raw[4:4 + n].reshape(h, w), raw[4 + n:4 + 2 * n].reshape(h, w)
base = raw[4 + 2 * n:].reshape(h, w, bands)
if h > rows:
    size = (round(w * rows / h), rows)
    height, oil = (cv2.resize(i, size, interpolation=cv2.INTER_AREA) for i in (height, oil))
    base = np.stack([cv2.resize(base[..., i], size, interpolation=cv2.INTER_AREA) for i in range(bands)], -1)
    pixel *= h / rows
    w, h = size
flat = base.reshape(-1, bands).astype(np.float64)
mean = flat.mean(0)
_, vectors = np.linalg.eigh(np.cov((flat - mean)[:: max(1, len(flat) // 200000)].T))
basis = vectors[:, ::-1][:, :8].T
c = (flat - mean) @ basis.T
lo, hi = c.min(0), c.max(0)
q = np.round((c - lo) / (hi - lo + 1e-12) * 255).astype(np.uint8)
basis = basis * (hi - lo)[:, None]
mean = mean + (lo / (hi - lo + 1e-12)) @ basis
error = np.abs(mean + q / 255.0 @ basis - flat)
print(f"viewer: {w} x {h}, reflectance error of 8 components: mean {error.mean():.5f}, 99.9 % {np.quantile(error[::7], .999):.4f}")
median = float(np.median(height))
height = height - median
gy, gx = np.gradient(height / pixel)
surface = np.stack([height * 1000, oil, gx ** 2 + gy ** 2, np.zeros_like(oil)], -1).astype(np.float32)  # half floats: mm
q = q.reshape(h, w, 8).astype(np.float32)
blob, levels = [], []
while True:  # all mip levels are made here: averages of coefficients, heights and squared slopes
    hh, ww = q.shape[:2]
    blob += [np.round(q[..., :4]).astype(np.uint8).tobytes(), np.round(q[..., 4:]).astype(np.uint8).tobytes(), surface.astype(np.float16).tobytes()]
    levels.append([ww, hh])
    if min(ww, hh) <= 4:
        break
    size = (max(1, ww // 2), max(1, hh // 2))
    q = np.concatenate([cv2.resize(q[..., :4], size, interpolation=cv2.INTER_AREA), cv2.resize(q[..., 4:], size, interpolation=cv2.INTER_AREA)], -1)
    surface = cv2.resize(surface, size, interpolation=cv2.INTER_AREA)
meta = dict(levels=levels, pixel=pixel, mean=mean.tolist(), basis=basis.tolist(), median=median)
ok, still = cv2.imencode(".jpg", cv2.resize(cv2.imread(f"{d}/painting.png"), (round(900 * w / h), 900), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
page = open(os.path.join(HERE, "viewer_template.html")).read()
page = page.replace("/*META*/null", json.dumps(meta)).replace("STILL_BASE64", base64.b64encode(still).decode())
page = page.replace("DATA_BASE64", base64.b64encode(gzip.compress(b"".join(blob), 6)).decode())
def packed(path):
    return base64.b64encode(gzip.compress(open(path, "rb").read(), 6)).decode() if os.path.exists(path) else ""
engine, strokes = packed(os.path.join(HERE, "replay.wasm")), packed(f"{d}/strokes.bin")
page = page.replace("ENGINE_BASE64", engine if strokes else "").replace("STROKES_BASE64", strokes if engine else "")
page = page.replace("WORKER_SOURCE", open(os.path.join(HERE, "replay_worker.js")).read())
open(f"{d}/viewer.html", "w").write(page)
print(f"viewer: {d}/viewer.html, {len(page) / 1e6:.1f} MB")
