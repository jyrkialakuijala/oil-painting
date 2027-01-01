#!/usr/bin/env python3
"""Paint a photograph as an oil portrait.

    ./paint.py photos/webb.jpg --crop bust --out out/webb

Finds the face and the sitter, decides where the finish goes, and runs the C++ painter. Lengths are in metres."""
import argparse, glob, hashlib, io, json, os, shutil, subprocess, sys, time
import cv2
import numpy as np
from cleaning import quiet, to_bytes
from eyes import KINDS, paint_eyes
from relief import bare_corner, heights
from outline import outline
from distortion import distort
import styles

HERE = os.path.dirname(os.path.abspath(__file__))


def find_face(bgr):
    """The largest face as (box, five landmarks) in pixels, or None. Landmarks: eyes, nose tip, corners of the mouth."""
    model = os.path.join(HERE, "models", "face_detection_yunet_2023mar.onnx")
    if not os.path.exists(model):
        print("no face model (make models)")
        return None
    h, w = bgr.shape[:2]
    scale = 640 / max(h, w)
    small = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    detector = cv2.FaceDetectorYN.create(model, "", (small.shape[1], small.shape[0]), 0.6)
    faces = detector.detect(small)[1]
    if faces is None:
        return None
    if len(faces) > 1:
        print(f"{len(faces)} faces found: the largest one is the sitter, there is only one")
    f = max(faces, key=lambda r: r[2] * r[3]) / scale
    return f[:4], f[4:14].reshape(5, 2)


def read_photo(path):
    """The photograph as encoded sRGB; phones and cameras also write Display P3 or Adobe RGB, with a profile."""
    bgr = cv2.imread(path, cv2.IMREAD_COLOR)
    if bgr is None:
        sys.exit(f"paint.py: cannot read {path}")
    try:
        from PIL import Image, ImageCms
        with Image.open(path) as im:
            profile = im.info.get("icc_profile")
        if profile:
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            name = ImageCms.getProfileDescription(source).strip()
            if "srgb" not in name.lower() and source.profile.xcolor_space.strip() == "RGB":
                print(f"colours converted to sRGB from {name}")
                rgb = ImageCms.profileToProfile(Image.fromarray(bgr[..., ::-1]), source, ImageCms.createProfile("sRGB"))
                bgr = np.asarray(rgb)[..., ::-1].copy()
    except ImportError:
        print("no Pillow: the photograph is taken for sRGB")
    except Exception as e:  # an unreadable profile must not stop the work
        print(f"the colour profile cannot be used, the photograph is taken for sRGB: {e}")
    return bgr


def note_run(out, o):
    """run.json: what is needed to make the same painting again."""
    def digest(p):
        return hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
    git = subprocess.run(["git", "-C", HERE, "describe", "--always", "--dirty"], capture_output=True, text=True).stdout.strip()
    note = dict(options=vars(o), photo=os.path.abspath(o.photo), photo_sha256=digest(o.photo), version=git, opencv=cv2.__version__,
                started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), pigments_sha256=digest(os.path.join(HERE, "data", "pigments.csv")),
                models={os.path.basename(p): digest(p) for p in sorted(glob.glob(os.path.join(HERE, "models", "*.onnx")))})
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(note, f, indent=1)


def crown_of(near, face):
    """The row where the sitter ends above the face (hair, a hat, a crown), by the depth map; None if that cannot be told."""
    x, y, fw, fh = face[0]
    h, w = near.shape
    at = float(np.median(near[int(max(0, y + 0.3 * fh)):int(y + 0.8 * fh), int(max(0, x + 0.25 * fw)):int(x + 0.75 * fw)]))
    band = near[:, int(max(0, x + 0.2 * fw)):int(min(w, x + 0.8 * fw))]
    row = int(np.clip(y + 0.3 * fh, 0, h - 1))
    lowest = max(0, int(y - 1.6 * fh))
    while row > lowest and (band[row - 1] > 0.6 * at).mean() > 0.5:
        row -= 1
    return None if row == lowest and lowest > 0 else row  # near all the way up: a wall behind the head, not a hat


def crop_to(bgr, face, kind, crown=None):
    h, w = bgr.shape[:2]
    if kind == "none" or face is None:
        return bgr, (0, 0)
    (x, y, fw, fh), _ = face
    height = min(h, {"head": 2.6, "bust": 4.2}[kind] * fh)
    width = min(w, 0.8 * height)
    # Classical placing: the eyes a little above two fifths of the height, more air above a bust than above a head.
    top = np.clip(y + 0.4 * fh - (0.42 if kind == "head" else 0.36) * height, 0, h - height)
    if crown is not None and crown - 0.12 * fh < top:  # a tall hat or high hair: more height above, the lower edge stays
        bottom = top + height
        top = max(0, crown - 0.12 * fh)
        height, width = bottom - top, min(w, 0.8 * (bottom - top))
        print(f"the head is tall: the crop goes up to {top / h:.2f} of the height of the photograph")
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
    m[:max(1, int(y - 1.6 * fh))] = cv2.GC_BGD  # between here and the hair colour decides: it may be a hat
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


def lamp_side(face, bgr):
    """+1: the lamp is at the right, -1: at the left; it is on the side that is lighter already."""
    x, y, fw, fh = face[0]
    grey = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 0.1 * fw)
    row = grey[int(np.clip(y + 0.55 * fh, 0, bgr.shape[0] - 1))]
    left, right = (float(row[int(np.clip(x + t * fw, 0, bgr.shape[1] - 1))]) for t in (0.25, 0.75))
    return 1 if right > 1.08 * left else -1


def lamp_map(near, subject, face, bgr):
    """How much light of one lamp, high at one side, each place gets (0..1): the sitter by the form of the depth map; the
    background behind the head a glow on the side away from the lamp. The lamp is on the side that is lighter already."""
    h, w = subject.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y, fw, fh = face[0]
    side = lamp_side(face, bgr)
    glow = np.exp(-0.5 * (((xx - x - fw * (0.5 - 1.1 * side)) / (1.1 * fw)) ** 2 + ((yy - y - 0.55 * fh) / (1.2 * fh)) ** 2))
    if near is None:
        return glow
    # Normals of the depth within the sitter only. Spectacles and single hairs are not form: closed by a median first.
    inside = (subject > 0.5).astype(np.float32)
    k = 256 / h
    small = cv2.resize(near, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    small = cv2.medianBlur((small * 65535).astype(np.uint16), 5).astype(np.float32) / 65535
    z, m = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC), cv2.erode(inside, np.ones((5, 5)))
    def within(v, s):
        return cv2.GaussianBlur(v * m, (0, 0), s) / (cv2.GaussianBlur(m, (0, 0), s) + 1e-3)
    # The scale of the depth is not known: the slopes over the face are given the spread of an ellipsoid of its size.
    light = np.zeros((h, w), np.float32)
    lamp = np.array([0.66 * side, -0.46, 0.60])
    for s, share in ((0.035 * fw, 0.45), (0.09 * fw, 0.55)):
        zs = within(z, s)
        gx, gy = cv2.Sobel(zs, cv2.CV_32F, 1, 0, scale=1 / 8), cv2.Sobel(zs, cv2.CV_32F, 0, 1, scale=1 / 8)
        d = ((xx - x - fw / 2) / fw) ** 2 + ((yy - y - 0.45 * fh) / fh) ** 2 < 0.13
        scale = 0.62 / (np.sqrt(np.mean(gx[d] ** 2 + gy[d] ** 2)) + 1e-9)
        gx, gy = -gx * scale, -gy * scale
        n = np.sqrt(gx ** 2 + gy ** 2 + 1)
        light += share * np.clip(0.12 + 0.88 * (gx * lamp[0] + gy * lamp[1] + lamp[2]) / n, 0, 1)
    light = within(light, 0.02 * fw)
    # It falls off downwards: the hands and the coat get less than the face.
    light *= np.clip(1.08 - 0.42 * np.clip((yy - y - 0.8 * fh) / (1.8 * fh), 0, 1), 0, 1)
    return np.where(inside > 0, light, glow).clip(0, 1)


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
    imp = np.maximum(imp, spot(p[2, 0], p[2, 1], 0.17 * fw, 0.11 * fh, 0.92))
    mouth = p[3:].mean(0)
    imp = np.maximum(imp, spot(mouth[0], mouth[1], max(0.24 * fw, 0.72 * float(np.hypot(*(p[4] - p[3])))), 0.11 * fh, 1.0))
    return np.clip(imp, 0, 1)


FLAT, FILBERT, ROUND, SOFT, KNIFE, RIGGER, FAN = range(7)  # tools.h
HEAD_HAIR, EYES, LOOSE_HAIR, GLOW = 1, 2, 3, 4  # painter.h


def write_drawn(path, hairs, eye_strokes, u):
    """The strokes that are thought out beforehand, one a line, as main.cpp reads them."""
    rng = np.random.Generator(np.random.PCG64(2))
    fine = max(1.6, 1.1 * u)  # points: the finest brush that the grid can show
    lines = []
    def add(group, tool, width, thickness, medium, cover, own, shift, bgr, points):
        points = np.asarray(points)[::3] if len(points) > 12 else np.asarray(points)
        rgb = " ".join(f"{v:.4f}" for v in (bgr[::-1] if bgr is not None else (0, 0, 0)))
        lines.append(f"{group} {tool} {width:.2f} {thickness:.3g} {medium:.2f} {cover:.3f} {int(own)} {shift:.3f} {rgb} {len(points)} " + " ".join(f"{v:.2f}" for v in points.ravel()))
    for points, differs in hairs.get("head", []):
        add(HEAD_HAIR, RIGGER, fine * rng.uniform(1.0, 1.7), 3.5e-5, 0.38, 0.8, False, differs, None, points)
    for tool, width, thickness, medium, shift, points in eye_strokes:
        add(EYES, tool, width, thickness, medium, 1.0, False, shift, None, points)
    for points, colour, cover, shines in hairs.get("loose", []):
        add(LOOSE_HAIR, RIGGER, fine * rng.uniform(1.0, 1.35), 3.5e-5, 0.42, cover, True, 0, colour, points)
        if shines is not None:  # another brush, with light paint, goes over the stretch that shines
            add(GLOW, RIGGER, fine, 4.5e-5, 0.30, 0.9, True, 0, shines[1], shines[0])
    with open(path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("photo", nargs="?")
    a.add_argument("--out", help="output directory (default out/NAME)")
    a.add_argument("--crop", choices=["none", "bust", "head"], default="bust")
    a.add_argument("--rows", type=int, default=2000, help="grid points along the height of the canvas")
    a.add_argument("--height", type=float, default=0.40, help="height of the canvas, m")
    a.add_argument("--support", choices=styles.SUPPORTS, default="linen")
    a.add_argument("--raw", action="store_true", help="no priming: the cloth or the wood shows")
    a.add_argument("--palette", default="auto", help="full, earth, zorn, rembrandt, vermeer, or the names of tubes in data/pigments.csv with commas between them (auto: by style)")
    a.add_argument("--knife", choices=["none", "background", "all"], default="background")
    a.add_argument("--strokes", type=int, default=10000, help="how many brush strokes are paid for")
    a.add_argument("--depth", type=float, default=0.6, help="0..1: aerial perspective: quiet cool blurred background, warm lights, darker corners (0 also turns off the blur of --abstraction)")
    a.add_argument("--varnish", type=float, default=-1, help="0 none .. 1 full gloss, in the still pictures (default: by style)")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--stages", action="store_true", help="save a picture after each pass")
    a.add_argument("--film", type=int, default=0, metavar="N", help="a film of the work, a frame for each N small strokes or 1 %% of painted area")
    a.add_argument("--style", choices=styles.names(), default="classical", metavar="STYLE", help="--styles lists them. A style also chooses support, height, relief and so on; what is given here goes before it")
    a.add_argument("--styles", action="store_true", help="list the styles and stop")
    a.add_argument("--distort", type=float, default=1, help="0..1: how much of the distortions of the style")
    a.add_argument("--freedom", type=float, default=-1, help="0..1: the photograph rules .. it is only a guideline (default: by style)")
    a.add_argument("--abstraction", type=float, default=-1, help="0..1: how freely the background is painted (default: by style)")
    a.add_argument("--eye", type=float, default=0.1, help="weight of the layered (butteraugli-like) judge of each stroke; 0: colour only")
    a.add_argument("--eyes", type=float, default=0.75, help="0..1: how far the eyes are worked out: more colour, light through the iris, a catchlight (0: as in the photograph)")
    a.add_argument("--eye-colour", choices=["auto", *KINDS], default="auto")
    a.add_argument("--irises", help="x,y,x,y: the middles of the irises in points of the photograph, the left one in the picture first, if they are not found")
    a.add_argument("--relief", type=float, default=1, help="0..2: how high the paint is built up on purpose: nose, jaw, folds, spectacles (0: only as the strokes leave it)")
    a.add_argument("--hairs", type=float, default=1, help="0..1: how many of the hairs that are found are painted one by one")
    a.add_argument("--weave", choices=["auto", "none", "corner", "ground"], default="auto", help="a corner painted so thinly that the cloth shows: in two of three paintings, by the seed (auto), never, or always; ground: the whole background")
    a.add_argument("--keep-noise", action="store_true", help="paint the noise and the colour bands of the camera too")
    a.add_argument("--goal", action="store_true", help="only make the goal, target.png, and stop")
    a.add_argument("--no-viewer", action="store_true", help="do not make viewer.html")
    first = a.parse_args()
    if first.styles:
        return print("\n".join(f"{s:15s} {styles.about(s)}" for s in styles.names()))
    if not first.photo:
        a.error("which photograph?")
    base, work, drawing, look = styles.load(first.style)
    a.set_defaults(**work)  # what the style is painted on and with; the command line goes before it
    o = a.parse_args()
    drawing = {k: v if k == "facets" and o.distort > 0 else v * min(1.0, max(0.0, o.distort)) for k, v in drawing.items()}
    if o.style not in styles.KNOWN:
        print(f"style {o.style}: {styles.about(o.style)}")
    if o.film and not shutil.which("ffmpeg"):
        sys.exit("paint.py: --film needs ffmpeg")
    if not 0 <= o.depth <= 1:
        a.error("--depth goes from 0 to 1")
    started = time.time()
    bgr = read_photo(o.photo)
    face = find_face(bgr)
    if face is None:
        print("no face found: the finish goes to the middle of the picture, and there is no crop")
    out = o.out or os.path.join(HERE, "out", os.path.splitext(os.path.basename(o.photo))[0])
    os.makedirs(os.path.join(out, "stages"), exist_ok=True)
    # Nothing of an earlier painting may pass for a part of this one.
    os.makedirs(os.path.join(out, "frames"), exist_ok=True)
    for f in glob.glob(os.path.join(glob.escape(out), "stages", "*.png")) + glob.glob(os.path.join(glob.escape(out), "frames", "*.png")) + [os.path.join(out, "film.mp4")]:
        if os.path.exists(f):
            os.remove(f)
    note_run(out, o)
    whole = nearness(bgr) if face is not None and o.crop != "none" else None
    bgr, (dx, dy) = crop_to(bgr, face, o.crop, None if whole is None else crown_of(whole, face))
    s = o.rows / bgr.shape[0]
    size = (round(bgr.shape[1] * s), o.rows)
    bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    if face is not None:
        box, points = face
        face = np.array([(box[0] - dx) * s, (box[1] - dy) * s, box[2] * s, box[3] * s]), (points - [dx, dy]) * s
        if "contour=" in look.replace(" ", ""):  # the lines in a small face are finer
            look += f";contour_face={min(1.0, max(0.5, face[0][2] / bgr.shape[1] / 0.37)):.3f}"
    if not o.keep_noise:
        clean = quiet(bgr)
        print(f"noise and bands of the camera taken out: {np.abs(clean - bgr).mean():.2f} levels of 255 in the mean")
        bgr = to_bytes(clean, o.seed)
    near = nearness(bgr)
    carried = lambda p: np.asarray(p, float)
    if any(drawing.values()):  # the drawing of the style; from here on this is the photograph
        plain = lambda shape, f: importance_map(shape, f, np.ones(shape, np.float32))
        bgr, near, face, carried = distort(bgr, near, face, drawing, plain, o.seed)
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
    hairs = {}
    subject, cover, over = outline(bgr, subject, face, hairs)
    rest = hairs.get("rest", cover)
    if (cover > 0.3).any():
        print(f"thin things before the background (hair, spectacles, jewellery): {100 * (cover > 0.3).mean():.2f} % of the picture")
    order, eye_strokes = painting_order(near, subject), []
    print(f"things from far to near, share of the picture: {np.round(np.bincount(order.ravel()) / order.size, 2).tolist()}")
    masks = np.stack([order / 255, subject, importance_map(subject.shape, face, subject)], -1)  # b, g, r
    if face is not None:
        lamp = lamp_map(near, subject, face, bgr)
        cv2.imwrite(os.path.join(out, "light.png"), cv2.cvtColor(np.round(lamp * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
        at = None
        if o.irises:
            v = np.array([float(t) for t in o.irises.split(",")])
            if len(v) != 4:
                a.error("--irises needs four numbers")
            at = carried((v.reshape(2, 2) - [dx, dy]) * s)
        eyes_done, eye_strokes, word = paint_eyes(bgr, face[1], lamp_side(face, bgr), o.eyes, None if o.eye_colour == "auto" else o.eye_colour, at)
        print(word)
        bgr = to_bytes(eyes_done, o.seed + 1) if eye_strokes else bgr
    form, detail = heights(bgr, near, subject, face, min(2.0, max(0.0, o.relief)))
    weave, corner = np.zeros_like(form), ""
    if o.weave == "ground":  # thin and dry, so that the support takes part
        weave, corner = 0.62 * np.clip(1 - 1.2 * cv2.GaussianBlur(subject, (0, 0), 0.006 * o.rows), 0, 1), "whole background"
    elif o.weave != "none" and o.support in ("linen", "cotton", "jute"):
        weave, corner = bare_corner(masks[..., 2], subject, o.seed, o.weave == "corner")
    rise = max(1e-4, float(form.max()), float(detail.max()))
    cv2.imwrite(os.path.join(out, "relief.png"), np.round(np.stack([weave, detail / rise, form / rise], -1) * 255).astype(np.uint8))
    print(f"relief: the form up to {form.max():.1e} m, details up to {detail.max():.1e} m; " + (f"the cloth stays in view at the {corner}" if corner else "no bare corner"))
    side = lamp_side(face, bgr) if face is not None else -1
    few = np.random.Generator(np.random.PCG64([o.seed, 0x4a13]))
    for kind in ("head", "loose"):
        hairs[kind] = [v for v in hairs.get(kind, []) if few.random() < o.hairs]
    count = write_drawn(os.path.join(out, "drawn.txt"), hairs, eye_strokes, 0.001 * o.rows)
    print(f"drawn beforehand: {len(hairs.get('head', []))} hairs on the head, {len(hairs.get('loose', []))} loose ones from the head to the tip, {len(eye_strokes)} touches in the eyes, {count} strokes")
    cv2.imwrite(os.path.join(out, "photo.png"), bgr)
    cv2.imwrite(os.path.join(out, "over.png"), over)
    cv2.imwrite(os.path.join(out, "cover.png"), np.round(np.stack([rest, rest, cover], -1) * 255).astype(np.uint8))
    cv2.imwrite(os.path.join(out, "masks.png"), np.round(masks * 255).astype(np.uint8))
    subprocess.run([os.path.join(HERE, "build", "oilpaint"), "--photo", f"{out}/photo.png", "--masks", f"{out}/masks.png", "--over", f"{out}/over.png", "--cover", f"{out}/cover.png", "--drawn", f"{out}/drawn.txt", "--relief", f"{out}/relief.png", "--rise", str(rise), "--side", str(side), "--light", f"{out}/light.png" if face is not None else "", "--out", out,
                    "--data", os.path.join(HERE, "data", "pigments.csv"), "--support", o.support, "--primed", "0" if o.raw else "1",
                    "--palette", o.palette, "--knife", o.knife, "--height", str(o.height), "--strokes", str(o.strokes),
                    "--depth", str(o.depth), "--varnish", str(o.varnish), "--seed", str(o.seed),
                    "--eye", str(o.eye), "--style", base, "--look", look, "--freedom", str(o.freedom), "--abstraction", str(o.abstraction), "--stages", str(int(o.stages)), "--frames", str(o.film), "--goal", str(int(o.goal))], check=True)
    if o.goal:
        return print(f"goal: {out}/target.png")
    if o.film:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-i", f"{out}/frames/%05d.png",
                        "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2,tpad=stop_mode=clone:stop_duration=3", "-pix_fmt", "yuv420p", "-crf", "18", f"{out}/film.mp4"], check=True)
    if not o.no_viewer:
        subprocess.run([sys.executable, os.path.join(HERE, "tools", "make_viewer.py"), out, "--side", str(side)], check=True)
        subprocess.run([sys.executable, os.path.join(HERE, "tools", "make_viewer.py"), out, "--rows", "1000", "--palette"], check=True)
    print(f"painting: {out}/painting.png, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
