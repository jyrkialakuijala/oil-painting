#!/usr/bin/env python3
"""Contact sheets of an output directory: sheet.png (target | painting) and faces.png (the face of both, enlarged)."""
import sys, cv2, numpy as np
d = sys.argv[1]
t, p, m = (cv2.imread(f"{d}/{n}.png") for n in ("target", "painting", "masks"))
t = cv2.resize(t, (p.shape[1], p.shape[0]), interpolation=cv2.INTER_AREA)
k = 1000 / p.shape[0]
cv2.imwrite(f"{d}/sheet.png", cv2.resize(np.hstack([t, p]), None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
r = cv2.resize(m[..., 2], (p.shape[1], p.shape[0])).astype(float) ** 4
yy, xx = np.mgrid[0:p.shape[0], 0:p.shape[1]]
cx, cy = int((xx * r).sum() / r.sum()), int((yy * r).sum() / r.sum())
s = min(int(0.21 * p.shape[0]), min(p.shape[:2]) // 2)
y, x = np.clip(cy - s, 0, p.shape[0] - 2 * s), np.clip(cx - s, 0, p.shape[1] - 2 * s)
cv2.imwrite(f"{d}/faces.png", cv2.resize(np.hstack([i[y:y + 2 * s, x:x + 2 * s] for i in (t, p)]), (2000, 1000), interpolation=cv2.INTER_AREA))
