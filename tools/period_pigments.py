#!/usr/bin/env python3
"""Appends the pigments of the seventeenth century to data/pigments.csv: ESTIMATES, made from the measured modern paints.

usage: period_pigments.py data/pigments.csv   (run once, after import_pigments.py)
Each row is a measured spectrum with K and S scaled, so that the hue is right and the strength and opacity are those that
are described for the old pigment. They are not measurements."""
import csv, sys
import numpy as np
path = sys.argv[1]
text = open(path).read()
if "\nLead White," in text:
    sys.exit("the period pigments are already there")
row = {r[0]: np.array(r[1:], float) for r in csv.reader(l for l in text.splitlines() if l[:1] != "#" and l[:5] != "name,")}
yellowing = np.zeros(16)
yellowing[:4] = [0.03, 0.02, 0.010, 0.004]  # lead white is a little warm
def scaled(name, k, s, more=0):
    v = row[name]
    return np.concatenate([v[:16] * k + more, v[16:] * s])
umber = row["Raw Umber"]
new = {
    # Refractive index 2.0 against 2.7: covers less than titanium white, but is ground with little oil.
    "Lead White": scaled("Titanium White", 0.6, 0.6, yellowing),
    "Lead-Tin Yellow": scaled("Hansa Yellow Opaque", 0.45, 1.0) + np.concatenate([np.zeros(16), np.full(16, 0.25)]),
    "Vermilion": scaled("Pyrrole Red", 1.7, 1.0) + np.concatenate([np.full(16, 0.012), np.full(16, 0.20)]),
    "Red Lake": scaled("Quinacridone Crimson", 0.6, 0.6),
    "Smalt": scaled("Cobalt Blue", 0.4, 0.3),
    # Transparent and very deep, a little brown.
    "Bone Black": np.concatenate([3.2 * np.linspace(1.06, 0.94, 16), np.full(16, 0.06)]),
}
with open(path, "a") as f:
    f.write("# Not measured: estimates of pigments of the seventeenth century, see tools/period_pigments.py.\n")
    for n, v in new.items():
        f.write(n + "," + ",".join(f"{x:.5g}" for x in v) + "\n")
