// Sixteen spectral bands (400..700 nm, step 20 nm: one 512-bit vector), colour matching, sRGB and Oklab.
#pragma once
#include <algorithm>
#include <cmath>

constexpr int kBands = 16;

struct alignas(64) Spectrum {
  float v[kBands];
  float& operator[](int i) { return v[i]; }
  float operator[](int i) const { return v[i]; }
};
inline Spectrum flatSpectrum(float x) {
  Spectrum s;
  for (float& f : s.v) f = x;
  return s;
}

struct Color {  // linear sRGB or Oklab, by context
  float x, y, z;
};
inline Color operator+(Color a, Color b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Color operator-(Color a, Color b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Color operator*(Color a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float norm2(Color a) { return a.x * a.x + a.y * a.y + a.z * a.z; }
inline float norm(Color a) { return std::sqrt(norm2(a)); }

// Weights from diffuse reflectance to linear sRGB under D65; a perfect reflector gives exactly (1, 1, 1).
struct ColorWeights {
  Spectrum r, g, b;
};
inline const ColorWeights& colorWeights() {
  static const ColorWeights weights = [] {
    // CIE 1931 2 degree observer: analytic approximation of Wyman, Sloan & Shirley (2013).
    auto lobe = [](double l, double m, double s1, double s2) {
      const double t = (l - m) / (l < m ? s1 : s2);
      return std::exp(-0.5 * t * t);
    };
    static const double d65[kBands] = {82.75, 93.43, 104.86, 117.81, 115.92, 109.35, 104.79, 104.41,
                                       100.0, 95.79, 90.01,  87.70,  83.70,  80.21,  78.28,  71.61};
    ColorWeights w;
    double sum[3] = {0, 0, 0};
    for (int i = 0; i < kBands; ++i) {
      const double l = 400 + 20 * i;
      const double x = 1.056 * lobe(l, 599.8, 37.9, 31.0) + 0.362 * lobe(l, 442.0, 16.0, 26.7) -
                       0.065 * lobe(l, 501.1, 20.4, 26.2);
      const double y = 0.821 * lobe(l, 568.8, 46.9, 40.5) + 0.286 * lobe(l, 530.9, 16.3, 31.1);
      const double z = 1.217 * lobe(l, 437.0, 11.8, 36.0) + 0.681 * lobe(l, 459.0, 26.0, 13.8);
      const double c[3] = {(3.2406 * x - 1.5372 * y - 0.4986 * z) * d65[i], (-0.9689 * x + 1.8758 * y + 0.0415 * z) * d65[i],
                           (0.0557 * x - 0.2040 * y + 1.0570 * z) * d65[i]};
      w.r[i] = float(c[0]), w.g[i] = float(c[1]), w.b[i] = float(c[2]);
      for (int k = 0; k < 3; ++k) sum[k] += c[k];
    }
    for (int i = 0; i < kBands; ++i) w.r[i] /= float(sum[0]), w.g[i] /= float(sum[1]), w.b[i] /= float(sum[2]);
    return w;
  }();
  return weights;
}
inline Color linearRgb(const Spectrum& s, const ColorWeights& w) {
  float r = 0, g = 0, b = 0;
  for (int i = 0; i < kBands; ++i) r += s.v[i] * w.r.v[i], g += s.v[i] * w.g.v[i], b += s.v[i] * w.b.v[i];
  return {r, g, b};
}

inline Color oklab(Color c) {
  const float l = std::cbrt(std::max(0.f, 0.4122214708f * c.x + 0.5363325363f * c.y + 0.0514459929f * c.z));
  const float m = std::cbrt(std::max(0.f, 0.2119034982f * c.x + 0.6806995451f * c.y + 0.1073969566f * c.z));
  const float s = std::cbrt(std::max(0.f, 0.0883024619f * c.x + 0.2817188376f * c.y + 0.6299787005f * c.z));
  return {0.2104542553f * l + 0.7936177850f * m - 0.0040720468f * s, 1.9779984951f * l - 2.4285922050f * m + 0.4505937099f * s,
          0.0259040371f * l + 0.7827717662f * m - 0.8086757660f * s};
}
inline Color oklabToLinear(Color c) {
  float l = c.x + 0.3963377774f * c.y + 0.2158037573f * c.z, m = c.x - 0.1055613458f * c.y - 0.0638541728f * c.z,
        s = c.x - 0.0894841775f * c.y - 1.2914855480f * c.z;
  l *= l * l, m *= m * m, s *= s * s;
  return {4.0767416621f * l - 3.3077115913f * m + 0.2309699292f * s, -1.2684380046f * l + 2.6097574011f * m - 0.3413193965f * s,
          -0.0041960863f * l - 0.7034186147f * m + 1.7076147010f * s};
}
inline float srgbEncode(float x) {
  x = std::clamp(x, 0.f, 1.f);
  return x <= 0.0031308f ? 12.92f * x : 1.055f * std::pow(x, 1 / 2.4f) - 0.055f;
}
inline float srgbDecode(float x) { return x <= 0.04045f ? x / 12.92f : std::pow((x + 0.055f) / 1.055f, 2.4f); }
