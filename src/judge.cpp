#include "judge.h"

#include <cstring>

namespace {
constexpr int N = Judge::kSize;
constexpr int kLog = 6;
static_assert(1 << kLog == N);

struct alignas(64) Field {
  float re[N * N], im[N * N];
};
struct Twiddles {
  float c[N / 2], s[N / 2];
  int reversed[N];
  Twiddles() {
    for (int i = 0; i < N / 2; ++i) c[i] = float(std::cos(2 * M_PI * i / N)), s[i] = float(-std::sin(2 * M_PI * i / N));
    for (int i = 0; i < N; ++i) {
      int r = 0;
      for (int b = 0; b < kLog; ++b) r |= (i >> b & 1) << (kLog - 1 - b);
      reversed[i] = r;
    }
  }
};
const Twiddles tw;

void columns(const Field& in, Field& out, float sign) {  // DFT along the first index, all columns at once
  for (int i = 0; i < N; ++i) {
    std::memcpy(out.re + i * N, in.re + tw.reversed[i] * N, N * sizeof(float));
    std::memcpy(out.im + i * N, in.im + tw.reversed[i] * N, N * sizeof(float));
  }
  for (int half = 1; half < N; half *= 2)
    for (int k = 0; k < half; ++k) {
      const float c = tw.c[k * (N / 2 / half)], s = sign * tw.s[k * (N / 2 / half)];
      for (int i = k; i < N; i += 2 * half) {
        float *ar = out.re + i * N, *ai = out.im + i * N, *br = ar + half * N, *bi = ai + half * N;
#pragma omp simd
        for (int j = 0; j < N; ++j) {
          const float tr = br[j] * c - bi[j] * s, ti = br[j] * s + bi[j] * c;
          br[j] = ar[j] - tr, bi[j] = ai[j] - ti, ar[j] += tr, ai[j] += ti;
        }
      }
    }
}
void dft(const Field& in, Field& out, float sign) {  // the result is transposed: two calls give the layout back
  static thread_local Field t, u;
  columns(in, t, sign);
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) u.re[j * N + i] = t.re[i * N + j], u.im[j * N + i] = t.im[i * N + j];
  columns(u, out, sign);
}
// Sensitivity by layer (UHF, HF, MF, LF). Red-green is seen less finely than light, yellow-blue only coarsely.
const float kLight[Judge::kLayers] = {1.6f, 2.4f, 2.4f, 1.5f};
const float kRedGreen[Judge::kLayers] = {0.f, 0.6f, 1.2f, 1.5f};
const float kYellowBlue[Judge::kLayers] = {0.f, 0.f, 0.5f, 0.9f};
inline float cube(float x) { return x * x * x; }
}  // namespace

Judge::Judge() {
  window_.resize(N * N);
  auto edge = [](int i) {
    const float t = std::min(1.f, std::min(i + 0.5f, N - i - 0.5f) / 7.f);
    return t * t * (3 - 2 * t);
  };
  for (int i = 0; i < N; ++i)
    for (int j = 0; j < N; ++j) window_[i * N + j] = edge(i) * edge(j);
  for (auto& l : layer_) l.assign(N * N, 0);
  for (auto& l : half_) l.assign(N * N, 0);
  for (int p = 0; p < N; ++p)
    for (int q = 0; q < N; ++q) {
      // The transform leaves the array transposed: the first index is the frequency along x.
      const float fx = float(p < N / 2 ? p : p - N) / N, fy = float(q < N / 2 ? q : q - N) / N;
      const float r2 = fx * fx + fy * fy;
      auto low = [&](float sigma) { return std::exp(-2 * float(M_PI * M_PI) * sigma * sigma * r2); };
      const float g1 = low(1.564f), g2 = low(3.225f), g3 = low(7.156f);
      const float part[kLayers] = {1 - g1, g1 - g2, g2 - g3, g3};
      float wedge[kAngles], sum = 0;
      for (int a = 0; a < kAngles; ++a) {
        float d = std::fmod(std::fabs(std::atan2(fy, fx) - float(M_PI) * a / kAngles), float(M_PI));
        d = std::min(d, float(M_PI) - d) / 0.30f;
        sum += wedge[a] = std::exp(-0.5f * d * d);
      }
      for (int l = 0; l < kLayers; ++l) layer_[l][p * N + q] = part[l] / (N * N);
      for (int a = 0; a < kAngles; ++a) {  // one-sided: the response is complex, its magnitude the envelope
        const float side = fx * std::cos(float(M_PI) * a / kAngles) + fy * std::sin(float(M_PI) * a / kAngles);
        for (int l = 0; l < 3; ++l)
          half_[l * kAngles + a][p * N + q] = side > 1e-6f ? 2 * part[l] * wedge[a] / sum / (N * N) : 0;
      }
    }
}

void Judge::look(View& v, const Taste& taste, const ColorImage& goal, const ColorImage& seen, int x0, int y0, int x1, int y1) const {
  const int span = std::max(x1 - x0, y1 - y0) + 1;
  v.taste = taste;
  v.step = std::max(1, (span * 5 / 4 + N - 1) / N);
  v.x0 = (x0 + x1) / 2 - v.step * N / 2, v.y0 = (y0 + y1) / 2 - v.step * N / 2;
  for (auto& b : v.before) b.assign(N * N, 0);
  static thread_local Field f, g, h, r;
  std::memset(&f, 0, sizeof f);
  const float share = 1.f / (v.step * v.step);
  double mean = 0;
  for (int j = 0; j < N; ++j)
    for (int i = 0; i < N; ++i) {
      Color d{0, 0, 0};
      float light = 0;
      for (int b = 0; b < v.step; ++b)
        for (int a = 0; a < v.step; ++a) {
          const int px = v.x0 + i * v.step + a, py = v.y0 + j * v.step + b;
          const int x = std::clamp(px, 0, goal.w - 1), y = std::clamp(py, 0, goal.h - 1);
          light += goal.at(x, y).x;
          if (x != px || y != py) continue;  // beside the canvas there is no error, before the stroke or after it
          if (!v.order || v.order->at(x, y) <= v.layer) d = d + seen.at(x, y) - goal.at(x, y);
        }
      const int p = j * N + i;
      const float k = share * window_[p];
      v.before[0][p] = d.x * k, v.before[1][p] = d.y * k, v.before[2][p] = d.z * k;
      f.re[p] = light * share, mean += f.re[p];
    }
  mean /= N * N;
  for (int p = 0; p < N * N; ++p) f.re[p] = (f.re[p] - float(mean)) * window_[p];
  dft(f, g, 1);
  for (int k = 0; k < kOriented; ++k) {
    const float* w = half_[k].data();
#pragma omp simd
    for (int p = 0; p < N * N; ++p) h.re[p] = g.re[p] * w[p], h.im[p] = g.im[p] * w[p];
    dft(h, r, -1);
    v.goalRe[k].assign(r.re, r.re + N * N), v.goalIm[k].assign(r.im, r.im + N * N);
  }
  v.costBefore = pooled(v, v.before);
}

double Judge::pooled(const View& v, const std::vector<float>* d) const {
  static thread_local Field f, g, h, r;
  double sum = 0;
  auto respond = [&](const std::vector<float>& weights) {
    const float* w = weights.data();
#pragma omp simd
    for (int p = 0; p < N * N; ++p) h.re[p] = g.re[p] * w[p], h.im[p] = g.im[p] * w[p];
    dft(h, r, -1);
  };
  std::memcpy(f.re, d[0].data(), sizeof f.re);
  std::memset(f.im, 0, sizeof f.im);
  dft(f, g, 1);
  for (int k = 0; k < kOriented; ++k) {
    const int layer = k / kAngles;
    const float gain = kLight[layer] * (layer < 2 ? v.taste.fine : 1.f);
    if (gain <= 0) continue;
    respond(half_[k]);
    const float *gr = v.goalRe[k].data(), *gi = v.goalIm[k].data();
    const float loose = v.taste.texture * (layer == 2 ? 0.6f : 1.f);
    float s = 0;
#pragma omp simd reduction(+ : s)
    for (int p = 0; p < N * N; ++p) {
      const float own = std::sqrt(gr[p] * gr[p] + gi[p] * gi[p]);
      const float a = gr[p] + r.re[p], b = gi[p] + r.im[p];
      const float point = std::sqrt(r.re[p] * r.re[p] + r.im[p] * r.im[p]), envelope = std::fabs(std::sqrt(a * a + b * b) - own);
      s += cube(gain * (point + loose * (envelope - point)) / (1 + own * 15));
    }
    sum += s;
  }
  respond(layer_[3]);
  for (int p = 0; p < N * N; ++p) sum += cube(kLight[3] * std::fabs(r.re[p]));
  if (v.taste.colour > 0) {  // two real fields go through each even filter as one complex field
    std::memcpy(f.re, d[1].data(), sizeof f.re);
    std::memcpy(f.im, d[2].data(), sizeof f.im);
    dft(f, g, 1);
    for (int l = 1; l < kLayers; ++l) {
      respond(layer_[l]);
      const float x = kRedGreen[l] * v.taste.colour, y = kYellowBlue[l] * v.taste.colour;
      float s = 0;
#pragma omp simd reduction(+ : s)
      for (int p = 0; p < N * N; ++p) s += cube(x * std::fabs(r.re[p])) + cube(y * std::fabs(r.im[p]));
      sum += s;
    }
  }
  return sum * v.step * v.step;
}

double Judge::cost(View& v, const ColorImage& seen, const std::vector<Undo::Saved>& touched, const std::vector<Color>& now) const {
  for (int c = 0; c < 3; ++c) v.after[c] = v.before[c];
  const float share = 1.f / (v.step * v.step);
  for (size_t i = 0; i < touched.size(); ++i) {
    const int x = int(touched[i].q % seen.w) - v.x0, y = int(touched[i].q / seen.w) - v.y0;
    if (x < 0 || y < 0 || x >= N * v.step || y >= N * v.step) continue;
    if (v.order && v.order->d[touched[i].q] > v.layer) continue;
    const int p = y / v.step * N + x / v.step;
    const Color d = (now[i] - seen.d[touched[i].q]) * (share * window_[p]);
    v.after[0][p] += d.x, v.after[1][p] += d.y, v.after[2][p] += d.z;
  }
  return pooled(v, v.after);
}
