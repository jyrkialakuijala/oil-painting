#!/usr/bin/env python3
"""Paint a photograph as an oil portrait.

    ./paint.py photos/collins_large.jpg --crop bust --out out/collins

Finds the face and the sitter, decides where the finish goes, and runs the C++ painter. Lengths are in metres."""
import argparse, os, subprocess, sys
import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def find_face(bgr):
    """The largest face as (box, five landmarks) in pixels, or None. Landmarks: eyes, nose tip, corners of the mouth."""
    h, w = bgr.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    model = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")
    detector = cv2.FaceDetectorYN.create(model, "", (small.shape[1], small.shape[0]), 0.6)
    faces = detector.detect(small)[1]
    if faces is None:
        return None
    f = max(faces, key=lambda r: r[2] * r[3]) / scale
    return f[:4], f[4:14].reshape(5, 2)


def crop_to(bgr, face, kind):
    h, w = bgr.shape[:2]
    if kind == "none" or face is None:
        return bgr, (0, 0)
    (x, y, fw, fh), _ = face
    height = min(h, {"head": 2.6, "bust": 4.2}[kind] * fh)
    width = min(w, 0.8 * height)
    # Classical placing: the eyes a little above two fifths of the height, more air above a bust than above a head.
    top = np.clip(y + 0.4 * fh - (0.42 if kind == "head" else 0.36) * height, 0, h - height)
    left = np.clip(x + fw / 2 - width / 2, 0, w - width)
    top, left, height, width = (int(round(v)) for v in (top, left, height, width))
    return bgr[top:top + height, left:left + width], (left, top)


def sitter_mask(bgr, face):
    """GrabCut, started from the face: head above, shoulders below."""
    h, w = bgr.shape[:2]
    s = 400 / max(h, w)
    small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    if face is None:
        yy, xx = np.mgrid[0:h, 0:w]
        r = ((xx - w / 2) / (0.42 * w)) ** 2 + ((yy - 0.55 * h) / (0.5 * h)) ** 2
        return np.clip(1.5 - r, 0, 1).astype(np.float32)
    x, y, fw, fh = face[0] * s
    cx = x + fw / 2
    m = np.full((sh, sw), cv2.GC_PR_BGD, np.uint8)
    body = np.array([[cx - 0.4 * fw, y + fh], [cx + 0.4 * fw, y + fh], [cx + 1.5 * fw, y + 2 * fh], [cx + 1.8 * fw, sh],
                     [cx - 1.8 * fw, sh], [cx - 1.5 * fw, y + 2 * fh]], np.int32)
    cv2.fillPoly(m, [body], cv2.GC_PR_FGD)
    cv2.ellipse(m, ((float(cx), float(y + 0.45 * fh)), (float(2.0 * fw), float(1.75 * fh)), 0), cv2.GC_PR_FGD, -1)
    cv2.ellipse(m, ((float(cx), float(y + 0.5 * fh)), (float(0.85 * fw), float(fh)), 0), cv2.GC_FGD, -1)
    core = np.array([[cx - 0.2 * fw, y + fh], [cx + 0.2 * fw, y + fh], [cx + 0.7 * fw, sh], [cx - 0.7 * fw, sh]], np.int32)
    cv2.fillPoly(m, [core], cv2.GC_FGD)
    edge = max(2, sw // 60)
    m[:max(1, int(y - 0.75 * fh))] = cv2.GC_BGD
    m[:int(y + fh), :edge] = cv2.GC_BGD
    m[:int(y + fh), sw - edge:] = cv2.GC_BGD
    cv2.setRNGSeed(1)
    cv2.grabCut(small, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 6, cv2.GC_INIT_WITH_MASK)
    fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, label = cv2.connectedComponents(fg)
    at = label[min(sh - 1, int(y + fh / 2)), min(sw - 1, int(cx))]
    if at:
        fg = (label == at).astype(np.uint8)
    holes, label, stats, _ = cv2.connectedComponentsWithStats(1 - fg)
    for i in range(1, holes):  # small gaps inside the sitter belong to the sitter
        if stats[i, cv2.CC_STAT_AREA] < 0.004 * sw * sh:
            fg[label == i] = 1
    big = cv2.resize(fg.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(cv2.GaussianBlur(big, (0, 0), 0.003 * max(h, w)), 0, 1)


def nearness(bgr):
    """Relative inverse depth, 0 far .. 1 near (Depth Anything V2, small), or None without the model."""
    model = os.path.join(HERE, "models", "depth_anything_v2_small.onnx")
    if not os.path.exists(model):
        print("no depth model (make models): the picture is divided into background and sitter only")
        return None
    h, w = bgr.shape[:2]
    s = 518 / min(h, w)
    size = (round(w * s / 14) * 14, round(h * s / 14) * 14)
    x = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)[..., ::-1] / 255.0
    x = ((x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]).transpose(2, 0, 1)[None].astype(np.float32)
    net = cv2.dnn.readNetFromONNX(model)
    net.setInput(x)
    d = net.forward().squeeze()
    lo, hi = np.percentile(d, [0.5, 99.5])
    return cv2.resize(np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def refine_outline(bgr, subject):
    """The outline of the depth map is coarse: inside a narrow band around it, colour decides (GrabCut)."""
    h, w = subject.shape
    s = 700 / max(h, w)
    small = cv2.resize(bgr, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    inside = (cv2.resize(subject, (small.shape[1], small.shape[0])) > 0.5).astype(np.uint8)
    if not 0.01 < inside.mean() < 0.99:
        return subject
    band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    m = np.where(inside, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    m[cv2.erode(inside, band, borderValue=1) > 0] = cv2.GC_FGD
    m[cv2.dilate(inside, band) == 0] = cv2.GC_BGD
    cv2.setRNGSeed(1)
    cv2.grabCut(small, m, None, np.zeros((1, 65)), np.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK)
    fg = ((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)).astype(np.float32)
    fg = cv2.GaussianBlur(fg, (0, 0), 1.6)  # and a hand does not follow single hairs
    return np.clip((cv2.resize(fg, (w, h), interpolation=cv2.INTER_CUBIC) - 0.5) * 2 + 0.5, 0, 1)


def painting_order(near, subject, things=3):
    """Number of the thing at each point, 0 the farthest: the background, then the sitter in `things` steps of nearness."""
    inside = subject > 0.5
    order = inside.astype(np.uint8)
    if near is None or inside.sum() < 1000:
        return order
    v = near[inside].astype(np.float32)[:, None]
    sample = v[:: max(1, len(v) // 40000)]
    cv2.setRNGSeed(1)
    centre = np.sort(cv2.kmeans(sample, things, None, (3, 50, 1e-4), 3, cv2.KMEANS_PP_CENTERS)[2].ravel())
    centre = centre[np.insert(np.diff(centre) > 0.08, 0, True)]  # steps too small to see are one thing
    order[inside] = 1 + np.argmin(np.abs(v - centre[None]), 1)
    k = max(3, int(0.006 * near.shape[0]) | 1)
    small = cv2.medianBlur(order, min(k, 31))
    return np.where(inside, np.maximum(small, 1), 0).astype(np.uint8)


def importance_map(shape, face, subject):
    """Finish: features most, then the face, then the sitter; the background stays loose."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    imp = 0.06 + 0.24 * subject
    if face is None:
        r2 = ((xx - w / 2) / (0.3 * w)) ** 2 + ((yy - 0.4 * h) / (0.3 * h)) ** 2
        return np.maximum(imp, subject * 0.75 * np.exp(-r2))
    (x, y, fw, fh), p = face
    def spot(cx, cy, sx, sy, a):
        return a * np.exp(-0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2) ** 1.5)
    head = spot(x + fw / 2, y + 0.42 * fh, 0.75 * fw, 0.72 * fh, 0.62)
    imp = np.maximum(imp, head * (0.35 + 0.65 * subject))
    for e in p[:2]:
        imp = np.maximum(imp, spot(e[0], e[1] - 0.02 * fh, 0.17 * fw, 0.10 * fh, 1.0))
    imp = np.maximum(imp, spot(p[2, 0], p[2, 1], 0.15 * fw, 0.10 * fh, 0.80))
    mouth = p[3:].mean(0)
    imp = np.maximum(imp, spot(mouth[0], mouth[1], 0.26 * fw, 0.11 * fh, 0.95))
    return np.clip(imp, 0, 1)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("photo")
    a.add_argument("--out", help="output directory (default out/NAME)")
    a.add_argument("--crop", choices=["none", "bust", "head"], default="bust")
    a.add_argument("--rows", type=int, default=2000, help="grid points along the height of the canvas")
    a.add_argument("--height", type=float, default=0.40, help="height of the canvas, m")
    a.add_argument("--support", choices=["linen", "cotton", "board"], default="linen")
    a.add_argument("--raw", action="store_true", help="no priming: the cloth or the wood shows")
    a.add_argument("--palette", choices=["auto", "full", "earth", "zorn", "rembrandt", "vermeer"], default="auto", help="auto: by style")
    a.add_argument("--knife", choices=["none", "background", "all"], default="background")
    a.add_argument("--strokes", type=int, default=10000, help="how many brush strokes are paid for")
    a.add_argument("--depth", type=float, default=0.6, help="0..1: quiet cool background, warm lights, darker corners")
    a.add_argument("--varnish", type=float, default=0.35, help="0 none .. 1 full gloss, in the still pictures")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--stages", action="store_true", help="save a picture after each pass")
    a.add_argument("--film", type=int, default=0, metavar="N", help="a film of the work, a frame for each N small strokes or 1 %% of painted area")
    a.add_argument("--style", choices=["classical", "loose", "expressive", "fauve", "rembrandt", "vermeer"], default="classical")
    a.add_argument("--freedom", type=float, default=-1, help="0..1: the photograph rules .. it is only a guideline (default: by style)")
    a.add_argument("--abstraction", type=float, default=-1, help="0..1: how freely the background is painted (default: by style)")
    a.add_argument("--eye", type=float, default=0.1, help="weight of the layered (butteraugli-like) judge of each stroke; 0: colour only")
    a.add_argument("--no-viewer", action="store_true", help="do not make viewer.html")
    o = a.parse_args()
    bgr = cv2.imread(o.photo, cv2.IMREAD_COLOR)
    if bgr is None:
        sys.exit(f"paint.py: cannot read {o.photo}")
    face = find_face(bgr)
    if face is None:
        print("no face found: the finish goes to the middle of the picture, and there is no crop")
    out = o.out or os.path.join(HERE, "out", os.path.splitext(os.path.basename(o.photo))[0])
    os.makedirs(os.path.join(out, "stages"), exist_ok=True)
    if o.film:
        frames = os.path.join(out, "frames")
        os.makedirs(frames, exist_ok=True)
        for f in os.listdir(frames):
            if f.endswith(".png"):
                os.remove(os.path.join(frames, f))
    bgr, (dx, dy) = crop_to(bgr, face, o.crop)
    s = o.rows / bgr.shape[0]
    size = (round(bgr.shape[1] * s), o.rows)
    bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if face is not None:
        box, points = face
        face = np.array([(box[0] - dx) * s, (box[1] - dy) * s, box[2] * s, box[3] * s]), (points - [dx, dy]) * s
    near = nearness(bgr)
    if near is None:
        subject = sitter_mask(bgr, face)
    elif face is None:
        t = cv2.threshold((near * 255).astype(np.uint8), 0, 255, cv2.THRESH_OTSU)[0] / 255
        subject = np.clip((near - t) / 0.1 + 0.5, 0, 1)
    else:  # what is about as near as the face, or nearer, belongs to the sitter
        x, y, fw, fh = face[0]
        at = float(np.median(near[int(max(0, y + 0.3 * fh)):int(y + 0.8 * fh), int(max(0, x + 0.25 * fw)):int(x + 0.75 * fw)]))
        subject = np.clip((near - 0.6 * at) / (0.12 * at + 1e-3) + 0.5, 0, 1)
    subject = subject.astype(np.float32)
    if near is not None:
        subject = refine_outline(bgr, subject).astype(np.float32)
    order = painting_order(near, subject)
    print(f"things from far to near, share of the picture: {np.round(np.bincount(order.ravel()) / order.size, 2).tolist()}")
    masks = np.stack([order / 255, subject, importance_map(subject.shape, face, subject)], -1)  # b, g, r
    cv2.imwrite(os.path.join(out, "photo.png"), bgr)
    cv2.imwrite(os.path.join(out, "masks.png"), np.round(masks * 255).astype(np.uint8))
    subprocess.run([os.path.join(HERE, "build", "oilpaint"), "--photo", f"{out}/photo.png", "--masks", f"{out}/masks.png", "--out", out,
                    "--data", os.path.join(HERE, "data", "pigments.csv"), "--support", o.support, "--primed", "0" if o.raw else "1",
                    "--palette", o.palette, "--knife", o.knife, "--height", str(o.height), "--strokes", str(o.strokes),
                    "--depth", str(o.depth), "--varnish", str(o.varnish), "--seed", str(o.seed),
                    "--eye", str(o.eye), "--style", o.style, "--freedom", str(o.freedom), "--abstraction", str(o.abstraction), "--stages", str(int(o.stages)), "--frames", str(o.film)], check=True)
    if o.film:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", f"{out}/frames/%05d.png",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,tpad=stop_mode=clone:stop_duration=3", "-pix_fmt", "yuv420p", "-crf", "18", f"{out}/film.mp4"], check=True)
    if not o.no_viewer:
        subprocess.run([sys.executable, os.path.join(HERE, "tools", "make_viewer.py"), out], check=True)
    print(f"painting: {out}/painting.png")


if __name__ == "__main__":
    main()
