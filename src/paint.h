// Optics of paint: pigments with absorption K and scattering S (1/m), films by Kubelka-Munk, surface by Saunderson.
#pragma once
#include <string>
#include <vector>

#include "spectrum.h"

constexpr int kComponents = 16;            // 15 pigments and the medium
constexpr int kMedium = kComponents - 1;   // linseed oil (and solvent, in washes)
constexpr float kWhiteScattering = 1.0e5f;  // S of the white, 1/m: the scale of the relative data. An estimate,
                                           // near lead white in oil; modern titanium white in oil hides about four times better

// Volumes of the components of paint. In a wet film: thickness of each, m. In a recipe: fractions with sum 1.
struct alignas(64) Mixture {
  float v[kComponents];
  float& operator[](int i) { return v[i]; }
  float operator[](int i) const { return v[i]; }
  float total() const {
    float s = 0;
    for (float f : v) s += f;
    return s;
  }
};

struct PaintSet {
  std::vector<std::string> names;  // the pigments in use, at most kMedium of them
  Spectrum K[kComponents], S[kComponents];
  int count() const { return int(names.size()); }
  int find(const std::string& name) const;  // -1 if it is not on the palette
  float opacity(int i) const;               // mean of S relative to titanium white
};

// Reads data/pigments.csv; throws std::runtime_error on an unknown name or a bad file.
PaintSet loadPaints(const std::string& csv, const std::vector<std::string>& names);
std::vector<std::string> paletteByName(const std::string& palette);  // full, earth, zorn, rembrandt, vermeer

// Reflectance (inside the binder, before the surface) of a film over a backing.
inline void filmReflectance(const PaintSet& p, const float* __restrict film, const float* __restrict backing,
                            float* __restrict out) {
  alignas(64) float k[kBands] = {0}, s[kBands] = {0};
  for (int c = 0; c < kComponents; ++c) {
    const float f = film[c];
    if (f <= 0) continue;
#pragma omp simd
    for (int i = 0; i < kBands; ++i) k[i] += f * p.K[c].v[i], s[i] += f * p.S[c].v[i];
  }
  // k, s are K*h and S*h. With x = sqrt(k (k + 2 s)) and T = tanh(x) / x the hyperbolic solution has no pole.
#pragma omp simd
  for (int i = 0; i < kBands; ++i) {
    const float x = std::sqrt(k[i] * (k[i] + 2 * s[i]) + 1e-8f);
    const float e = std::exp(-2 * x);
    const float t = (1 - e) / ((1 + e) * x);
    const float a = (k[i] + s[i]) * t;
    out[i] = (s[i] * t + backing[i] * (1 - a)) / (1 + a - backing[i] * s[i] * t);
  }
}

// Saunderson: internal reflection at the oil-air surface. The external (specular) part is the renderer's.
constexpr float kExternal = 0.0308f, kInternal = 0.606f;
inline void throughSurface(const float* __restrict r, float* __restrict out) {
#pragma omp simd
  for (int i = 0; i < kBands; ++i) out[i] = (1 - kExternal) * (1 - kInternal) * r[i] / (1 - kInternal * r[i]);
}
inline Color filmColor(const PaintSet& p, const float* film, const float* backing, const ColorWeights& w) {
  Spectrum r, o;
  filmReflectance(p, film, backing, r.v);
  throughSurface(r.v, o.v);
  return linearRgb(o, w);
}
