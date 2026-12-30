#!/usr/bin/env python3
"""viewer.html for a painted object: one file with the shader and the data (relief, oil, spectral reflectance).

With --palette it is the palette that is shown: palette.bin and palette.png make palette.html.
The 16-band reflectance goes into 8 principal components, 8 bits each; the largest error is printed."""
import argparse, base64, gzip, json, os, re, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
a = argparse.ArgumentParser(description=__doc__)
a.add_argument("directory")
a.add_argument("--rows", type=int, default=1500)
a.add_argument("--side", type=int, default=-1, help="the lamp at the start: -1 upper left, 1 upper right")
a.add_argument("--palette", action="store_true")
o = a.parse_args()
if o.rows < 8:
    a.error("--rows must be at least 8")
d, rows, palette = o.directory, o.rows, o.palette
object_file, picture, page_file = ("palette.bin", "palette.png", "palette.html") if palette else ("object.bin", "painting.png", "viewer.html")
raw = np.fromfile(f"{d}/{object_file}", np.float32)
w, h, pixel, bands = int(raw[0]), int(raw[1]), float(raw[2]), int(raw[3])
n = w * h
height, oil = raw[4:4 + n].reshape(h, w), raw[4 + n:4 + 2 * n].reshape(h, w)
base = raw[4 + 2 * n:].reshape(h, w, bands)
gy, gx = np.gradient(height / pixel)
steep = gx ** 2 + gy ** 2  # of the full relief: what the smaller one no longer shows makes the paint rougher
if h > rows:
    size = (round(w * rows / h), rows)
    height, oil, steep = (cv2.resize(i, size, interpolation=cv2.INTER_AREA) for i in (height, oil, steep))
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
surface = np.stack([height * 1000, oil, steep, np.zeros_like(oil)], -1).astype(np.float32)  # half floats: mm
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
magic = int(re.search(r"kRecordingMagic = (0x[0-9a-f]+)", open(os.path.join(HERE, "..", "src", "recording.h")).read())[1], 16)
meta = dict(magic=magic, levels=levels, pixel=pixel, mean=mean.tolist(), basis=basis.tolist(), median=median, top=max(0.0015, float(height.max())))
ok, still = cv2.imencode(".jpg", cv2.resize(cv2.imread(f"{d}/{picture}"), (round(900 * w / h), 900), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 88])
page = open(os.path.join(HERE, "viewer_template.html")).read()
page = page.replace('step="1" value="130"', f'step="1" value="{50 if o.side > 0 else 130}"')
page = page.replace("/*META*/null", json.dumps(meta)).replace("STILL_BASE64", base64.b64encode(still).decode())
page = page.replace("DATA_BASE64", base64.b64encode(gzip.compress(b"".join(blob), 6)).decode())
def packed(path):
    return base64.b64encode(gzip.compress(open(path, "rb").read(), 6)).decode() if os.path.exists(path) else ""
engine, strokes = packed(os.path.join(HERE, "replay.wasm")), "" if palette else packed(f"{d}/strokes.bin")
if not palette and not (engine and strokes):
    print("viewer: no timeline, for there is no " + ("strokes.bin" if engine else "tools/replay.wasm (make replay)"))
if strokes and np.fromfile(f"{d}/strokes.bin", np.uint32, 1)[0] != magic:
    strokes = ""
    print("viewer: no timeline, for strokes.bin was made by another version of the painter")
page = page.replace("ENGINE_BASE64", engine if strokes else "").replace("STROKES_BASE64", strokes if engine else "")
page = page.replace("WORKER_SOURCE", open(os.path.join(HERE, "replay_worker.js")).read())
open(f"{d}/{page_file}", "w").write(page)
print(f"viewer: {d}/{page_file}, {len(page) / 1e6:.1f} MB")
