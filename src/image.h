// Images, PNG files, blurs and pink noise.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "spectrum.h"

template <class T>
struct Image {
  int w = 0, h = 0;
  std::vector<T> d;
  Image() {}
  Image(int w_, int h_, T fill = T()) : w(w_), h(h_), d(size_t(w_) * h_, fill) {}
  T& at(int x, int y) { return d[size_t(y) * w + x]; }
  const T& at(int x, int y) const { return d[size_t(y) * w + x]; }
  const T& clamped(int x, int y) const { return at(std::clamp(x, 0, w - 1), std::clamp(y, 0, h - 1)); }
};
using Plane = Image<float>;
using ColorImage = Image<Color>;

ColorImage readPng(const std::string& path);  // values in [0, 1], as stored (no transfer function)
void writePng(const std::string& path, const ColorImage& encoded);
void writePng16(const std::string& path, const Plane& p, float lo, float hi);

// Gaussian blur (three box passes); sigma in pixels.
ColorImage blur(const ColorImage& in, float sigma);
Plane blur(const Plane& in, float sigma);

// Pink noise (equal power in each octave), zero mean, unit variance; periods from `longest` pixels down to 2.
Plane pinkNoise(int w, int h, float longest, uint64_t seed);
std::vector<float> pinkNoise(int n, float longest, uint64_t seed);
