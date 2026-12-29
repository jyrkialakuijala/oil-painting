#include "image.h"

#include "rng.h"


namespace {
// One box pass of real radius r along lines of n samples; `line` and `out` do not overlap. Edges are clamped.
template <class T>
void boxLine(const T* in, T* out, int n, float r) {
  const int k = int(r);
  const float frac = r - k, scale = 1 / (2 * r + 1);
  auto at = [&](int i) { return in[std::clamp(i, 0, n - 1)]; };
  T sum = in[0] * 0.f;
  for (int i = -k; i <= k; ++i) sum = sum + at(i);
  for (int i = 0; i < n; ++i) {
    out[i] = (sum + (at(i - k - 1) + at(i + k + 1)) * frac) * scale;
    sum = sum + at(i + k + 1) - at(i - k);
  }
}
template <class T>
Image<T> gaussianBlur(const Image<T>& in, float sigma) {
  if (sigma < 0.05f) return in;
  const float r = 0.5f * (std::sqrt(4 * sigma * sigma + 1) - 1);  // three boxes of width 2r+1 have variance sigma^2
  Image<T> a = in;
#pragma omp parallel
  {
    std::vector<T> p(std::max(in.w, in.h)), q(std::max(in.w, in.h));
#pragma omp for
    for (int y = 0; y < in.h; ++y) {
      boxLine(&a.at(0, y), p.data(), in.w, r);
      boxLine(p.data(), q.data(), in.w, r);
      boxLine(q.data(), &a.at(0, y), in.w, r);
    }
#pragma omp for
    for (int x = 0; x < in.w; ++x) {
      for (int y = 0; y < in.h; ++y) p[y] = a.at(x, y);
      boxLine(p.data(), q.data(), in.h, r);
      boxLine(q.data(), p.data(), in.h, r);
      boxLine(p.data(), q.data(), in.h, r);
      for (int y = 0; y < in.h; ++y) a.at(x, y) = q[y];
    }
  }
  return a;
}
}  // namespace
ColorImage blur(const ColorImage& in, float sigma) { return gaussianBlur(in, sigma); }
Plane blur(const Plane& in, float sigma) { return gaussianBlur(in, sigma); }

Plane pinkNoise(int w, int h, float longest, uint64_t seed) {
  Plane out(w, h);
  int octave = 0;
  for (float period = longest; period >= 2; period /= 2, ++octave) {
    Rng rng(seed * 1000003 + octave);
    const float cell = period / 2;
    Plane g(int(w / cell) + 3, int(h / cell) + 3);
    for (float& f : g.d) f = rng.gaussian();
#pragma omp parallel for
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const float fx = x / cell, fy = y / cell;
        const int ix = int(fx), iy = int(fy);
        float u = fx - ix, v = fy - iy;
        u = u * u * (3 - 2 * u), v = v * v * (3 - 2 * v);
        out.at(x, y) += (g.at(ix, iy) * (1 - u) + g.at(ix + 1, iy) * u) * (1 - v) +
                        (g.at(ix, iy + 1) * (1 - u) + g.at(ix + 1, iy + 1) * u) * v;
      }
  }
  double m = 0, s = 0;
  for (float f : out.d) m += f, s += double(f) * f;
  m /= out.d.size();
  const float k = 1 / float(std::sqrt(std::max(1e-12, s / out.d.size() - m * m)));
  for (float& f : out.d) f = (f - float(m)) * k;
  return out;
}
std::vector<float> pinkNoise(int n, float longest, uint64_t seed) {
  std::vector<float> out(n);
  int octaves = 0;
  Rng rng(seed);
  for (float period = longest; period >= 2; period /= 2, ++octaves) {
    const float cell = period / 2, phase = rng.unit();
    std::vector<float> g(int(n / cell) + 3);
    for (float& f : g) f = rng.gaussian();
    for (int i = 0; i < n; ++i) {
      const float x = i / cell + phase;
      const int k = int(x);
      out[i] += g[k] + (g[k + 1] - g[k]) * (x - k);
    }
  }
  const float k = 1 / std::sqrt(0.67f * std::max(1, octaves));
  for (float& f : out) f *= k;
  return out;
}
