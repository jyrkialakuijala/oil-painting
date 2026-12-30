#!/usr/bin/env python3
"""Resample the Okumura K and S spectra (360-750 nm, step 10 nm) to the 16 bands of the engine.

usage: import_pigments.py DIRECTORY_WITH_okumura.rs_AND_spectra.txt > data/pigments.csv
K and S are relative to the scattering of titanium white (= 1 at every wavelength)."""
import csv, os, sys
import numpy as np
d = sys.argv[1]
wavelength = np.loadtxt(os.path.join(d, "spectra.txt"))
bands = np.arange(400, 701, 20)
print("# Source: Y. Okumura, 'Developing a Spectral and Colorimetric Database of Artist Paint Materials',")
print("# RIT thesis 2005; as distributed in github.com/rubenwiersma/painting_tools (MIT licence).")
print("# Two-constant Kubelka-Munk K and S, relative to S(titanium white) = 1; Saunderson k1 0.0308, k2 0.606.")
print("# Measured in an acrylic binder; used here for the same pigments in linseed oil. Resampled by tools/import_pigments.py.")
print("# From painting_tools revision 72f2ced444c1508dfa13ccf5e5d4e25af83fbc38, painting_tools/measurements/pigments/okumura/; checked on 2026-12-30.")
print("# The values are as published but for the resampling. The absolute scale is not in them: kWhiteScattering in src/paint.h is an estimate.")
print("name," + ",".join(f"K{b}" for b in bands) + "," + ",".join(f"S{b}" for b in bands))
for row in csv.reader(open(os.path.join(d, "okumura.rs")), delimiter="\t"):
    v = np.array([float(x) for x in row[1:] if x])
    n = len(wavelength)
    def band(x):  # binomial (1 2 1)/4 window: the 20 nm band around each centre
        i = [int(np.argmin(abs(wavelength - b))) for b in bands]
        return [(x[j - 1] + 2 * x[j] + x[j + 1]) / 4 for j in i]
    print(row[0].strip() + "," + ",".join(f"{x:.5g}" for x in band(v[:n]) + band(v[n:])))
