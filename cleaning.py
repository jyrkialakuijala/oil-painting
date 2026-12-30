"""What the camera added and nobody saw: steps between the 8-bit levels of a smooth gradient, and coloured noise and
blotches (red against green) in the dark. They are taken out before the painter looks, or they would be painted."""
import cv2
import numpy as np


def quiet(bgr):
    """The photograph without false bands and false colour, as float 0..255. Edges, texture and real colours stay."""
    u = 0.001 * bgr.shape[0]
    y, cr, cb = [c.astype(np.float32) for c in cv2.split(cv2.cvtColor(bgr.astype(np.float32) / 255, cv2.COLOR_BGR2YCrCb) * 255)]
    dark = np.clip((95 - cv2.GaussianBlur(y, (0, 0), 3 * u + 1)) / 65, 0, 1)

    def spread(x, s):
        m = cv2.GaussianBlur(x, (0, 0), s)
        return m, np.sqrt(np.maximum(cv2.GaussianBlur((x - m) ** 2, (0, 0), s), 0))

    planes = {"y": y, "cr": cr, "cb": cb}
    for s in (1.5 * u + 0.5, 4 * u, 10 * u, 22 * u):
        _, light_moves = spread(cv2.GaussianBlur(planes["y"], (0, 0), 1), s)
        for name in planes:
            x = planes[name]
            # A deviation of this many levels is no form. Colour carries less that matters, and least of all in the dark.
            limit = 1.1 if name == "y" else 2.2 + 5.0 * dark
            mean, moves = spread(cv2.GaussianBlur(x, (0, 0), 0.7 if name == "y" else 1.5), s)
            calm = np.clip(1.6 - moves / limit, 0, 1)
            if name != "y":
                calm = calm * np.clip(1.7 - light_moves / (6 + 4 * dark), 0, 1)  # colour may end at an edge of light
            planes[name] = x + (mean - x) * calm
    out = cv2.cvtColor(cv2.merge([planes["y"], planes["cr"], planes["cb"]]) / 255, cv2.COLOR_YCrCb2BGR) * 255
    return np.clip(out, 0, 255)


def to_bytes(x, seed=1):
    """8-bit levels again, with a dither that keeps the gradients free of steps."""
    rng = np.random.Generator(np.random.PCG64(seed))
    return np.clip(np.round(x + rng.random(x.shape, np.float32) - 0.5), 0, 255).astype(np.uint8)
