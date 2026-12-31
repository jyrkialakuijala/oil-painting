"""The styles: six that the painter knows itself (src/style.h) and those of data/styles.ini, where each is a list of what
differs from one of the six. A line belongs to the drawing (distortion.py), to the work (support, size, relief: options of
paint.py) or to the look and the hand (Style::set in src/style.h); the painter refuses names that it does not know."""
import configparser, os
from distortion import LIMITS

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "styles.ini")
KNOWN = {"classical": "body colour from dark to light, glazes, a finished face", "loose": "broad brushes, less finish",
         "expressive": "thick, strong colours in eddies", "fauve": "hues that follow the light and not the thing",
         "rembrandt": "light out of a brown dark, lights in thick ridges", "vermeer": "even daylight, smooth passages, dots of light"}
SUPPORTS = ["linen", "cotton", "board", "jute", "panel", "copper", "cardboard"]  # recording.h
# Lines that are options of paint.py, and how they are read.
WORK = {"support": str, "raw": lambda v: {"yes": True, "no": False}[v], "height": float, "knife": str, "depth": float, "eyes": float,
        "relief": float, "hairs": float, "weave": str, "strokes": int, "crop": str, "palette": str}


def names():
    return [*KNOWN, *read().sections()]


def read(path=FILE):
    c = configparser.ConfigParser(interpolation=None, comment_prefixes=("#",), inline_comment_prefixes=("#",))
    if not c.read(path, encoding="utf-8"):
        raise FileNotFoundError(path)
    return c


def load(name, path=FILE):
    """(style of the painter that it starts from, options of paint.py, distortions, the look as name=value;...)"""
    if name in KNOWN:
        return name, {}, {}, ""
    table = read(path)
    if name not in table:
        raise KeyError(f"unknown style: {name} ({', '.join(names())})")
    base, work, drawing, look = "classical", {}, {}, []
    for k, v in table[name].items():
        if k == "from":
            base = v
        elif k == "about":
            pass
        elif k in WORK:
            work[k] = WORK[k](v)
        elif k in LIMITS:
            drawing[k] = float(v)
        else:
            look.append(f"{k}={v}")
    if base not in KNOWN or work.get("support", "linen") not in SUPPORTS:
        raise ValueError(f"style {name}: from {base}, support {work.get('support')}")
    return base, work, drawing, ";".join(look)


def about(name):
    return KNOWN.get(name) or read()[name].get("about", "")
