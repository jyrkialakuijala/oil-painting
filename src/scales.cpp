#include "scales.h"

#include <algorithm>
#include <cmath>

namespace {
constexpr int kCoarse = 16, kBins = kCoarse * 16;
constexpr float kFrom[3] = {-0.05f, -0.35f, -0.35f}, kSpan[3] = {1.15f, 0.70f, 0.70f};

struct Histogram {  // of the three channels, in two levels
  uint16_t fine[3][kBins] = {}, coarse[3][kCoarse] = {};
  int count = 0;
  void add(const uint8_t* bin, int sign) {
    for (int c = 0; c < 3; ++c) fine[c][bin[c]] = uint16_t(fine[c][bin[c]] + sign), coarse[c][bin[c] / 16] = uint16_t(coarse[c][bin[c] / 16] + sign);
    count += sign;
  }
  float median(int c) const {
    const float half = 0.5f * count;
    int sum = 0, k = 0;
    while (k + 1 < kCoarse && sum + coarse[c][k] < half) sum += coarse[c][k++];
    int b = 16 * k;
    while (b + 1 < 16 * k + 16 && sum + fine[c][b] < half) sum += fine[c][b++];
    const float inside = fine[c][b] ? std::clamp((half - sum) / fine[c][b], 0.f, 1.f) : 0.5f;  // between the borders of the bin
    return kFrom[c] + (b + inside) * kSpan[c] / kBins;
  }
};

ColorImage discMedian(const ColorImage& in, const Image<uint8_t>& group, const Image<uint8_t>& ask, int r) {
  const int w = in.w, h = in.h;
  std::vector<uint8_t> bins(size_t(w) * h * 3);
#pragma omp parallel for
  for (size_t q = 0; q < in.d.size(); ++q) {
    const float v[3] = {in.d[q].x, in.d[q].y, in.d[q].z};
    for (int c = 0; c < 3; ++c) bins[3 * q + c] = uint8_t(std::clamp(int((v[c] - kFrom[c]) / kSpan[c] * kBins), 0, kBins - 1));
  }
  std::vector<int> reach(size_t(2 * r + 1));
  for (int j = -r; j <= r; ++j) reach[size_t(j + r)] = int(std::sqrt((r + 0.5) * (r + 0.5) - j * j));
  ColorImage out(w, h);
#pragma omp parallel for schedule(dynamic, 16)
  for (int y = 0; y < h; ++y) {
    std::vector<Histogram> seen(8);
    auto column = [&](int x, int side, int sign) {  // the rim of the disc around (x, y)
      for (int j = std::max(-r, -y); j <= std::min(r, h - 1 - y); ++j) {
        const int i = x + side * reach[size_t(j + r)];
        if (i < 0 || i >= w) continue;
        const size_t q = size_t(y + j) * w + i;
        if (group.d[q] < 8) seen[group.d[q]].add(&bins[3 * q], sign);
      }
    };
    for (int j = std::max(-r, -y); j <= std::min(r, h - 1 - y); ++j)
      for (int i = 0; i <= std::min(w - 1, reach[size_t(j + r)]); ++i) {
        const size_t q = size_t(y + j) * w + i;
        if (group.d[q] < 8) seen[group.d[q]].add(&bins[3 * q], 1);
      }
    for (int x = 0; x < w; ++x) {
      if (x) column(x - 1, -1, -1), column(x, 1, 1);
      const int g = ask.at(x, y);
      out.at(x, y) = g < 8 && seen[size_t(g)].count > 0 ? Color{seen[size_t(g)].median(0), seen[size_t(g)].median(1), seen[size_t(g)].median(2)} : Color{-1, 0, 0};
    }
  }
  return out;
}
}  // namespace

ColorImage medianWithin(const ColorImage& in, const Image<uint8_t>& group, const Image<uint8_t>& ask, float diameter) {
  const int r = std::max(1, int(0.5f * diameter + 0.5f)), f = (r + 23) / 24;
  if (f == 1) return discMedian(in, group, ask, r);
  // A large disc has pixels enough: every f-th of them is looked at.
  const int w = (in.w + f - 1) / f, h = (in.h + f - 1) / f;
  ColorImage small(w, h);
  Image<uint8_t> of(w, h);
  std::vector<uint8_t> groups;
  for (uint8_t g : ask.d)
    if (g < 8 && std::find(groups.begin(), groups.end(), g) == groups.end()) groups.push_back(g);
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const int a = std::min(in.w - 1, x * f + (y * 7 + x * 3) % f), b = std::min(in.h - 1, y * f + (x * 5 + y * 3) % f);  // no regular grid: it would beat with the weave of a cloth
      small.at(x, y) = in.at(a, b), of.at(x, y) = group.at(a, b);
    }
  ColorImage out(in.w, in.h, Color{-1, 0, 0});
  for (uint8_t g : groups) {  // each group by itself, so that the interpolation does not mix them either
    Image<uint8_t> all(w, h, g);
    const ColorImage m = discMedian(small, of, all, (r + f / 2) / f);
#pragma omp parallel for
    for (int y = 0; y < in.h; ++y)
      for (int x = 0; x < in.w; ++x) {
        if (ask.at(x, y) != g) continue;
        const float u = (x + 0.5f) / f - 0.5f, v = (y + 0.5f) / f - 0.5f;
        const int a = int(std::floor(u)), b = int(std::floor(v));
        Color sum{0, 0, 0};
        float total = 0;
        for (int k = 0; k < 4; ++k) {
          const Color& c = m.clamped(a + (k & 1), b + (k >> 1));
          const float t = (k & 1 ? u - a : 1 - u + a) * (k >> 1 ? v - b : 1 - v + b);
          if (c.x >= -0.9f) sum = sum + c * t, total += t;
        }
        if (total > 1e-3f) out.at(x, y) = sum * (1 / total);
      }
  }
  return out;
}

ScalePlan decideScales(const ColorImage& target, const std::vector<ColorImage>& state, const std::vector<Brush>& brushes, const Image<uint16_t>& available, const Plane& weight, double budget) {
  constexpr int c = ScalePlan::kCell;
  const int n = int(brushes.size()), w = (target.w + c - 1) / c, h = (target.h + c - 1) / c;
  const size_t cells = size_t(w) * h;
  // By cell: the error that stays in each state, and the share of the cell that a step from state i to state j changes.
  std::vector<Plane> error(size_t(n + 1), Plane(w, h)), change(size_t((n + 1) * (n + 1)));
  for (int i = 0; i <= n; ++i)
    for (int j = i + 1; j <= n; ++j) change[size_t(i * (n + 1) + j)] = Plane(w, h);
  constexpr float seen = 0.05f;  // Oklab: more than the grain of the paint, so that a thin line costs its own length only
#pragma omp parallel for schedule(dynamic, 8)
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x)
      for (int b = y * c; b < std::min(target.h, y * c + c); ++b)
        for (int a = x * c; a < std::min(target.w, x * c + c); ++a) {
          const float k = weight.at(a, b) / (c * c);
          if (k <= 0) continue;
          for (int i = 0; i <= n; ++i) {
            const float e = norm(target.at(a, b) - state[size_t(i)].at(a, b));
            error[size_t(i)].at(x, y) += k * e * e * e;
            for (int j = i + 1; j <= n; ++j) {
              const float d = norm2(state[size_t(j)].at(a, b) - state[size_t(i)].at(a, b));
              change[size_t(i * (n + 1) + j)].at(x, y) += d / (d + seen * seen) / (c * c);
            }
          }
        }
  // A stroke covers more than a cell: decisions are made for its neighbourhood.
  for (int j = 0; j <= n; ++j) {
    const float sigma = std::max(0.7f, 0.5f * brushes[size_t(std::max(0, j - 1))].width / c);
    error[size_t(j)] = blur(error[size_t(j)], std::max(0.7f, 0.5f * brushes[size_t(n - 1)].width / c));
    for (int i = 0; i < j; ++i) change[size_t(i * (n + 1) + j)] = blur(change[size_t(i * (n + 1) + j)], sigma);
  }
  std::vector<Plane> cost(size_t(n + 1), Plane(w, h));
  std::vector<Image<int8_t>> from(size_t(n + 1), Image<int8_t>(w, h));
#pragma omp parallel for
  for (size_t q = 0; q < cells; ++q)
    for (int j = 1; j <= n; ++j) {
      if (!(available.d[q] >> (j - 1) & 1)) {
        cost[size_t(j)].d[q] = 1e30f;
        continue;
      }
      const Brush& b = brushes[size_t(j - 1)];
      const float each = c * c / (0.15f * b.length * b.width * b.width);  // strokes for a cell: about two widths long as painted, and overlapping
      float best = 1e30f;
      for (int i = 0; i < j; ++i) {
        const float v = cost[size_t(i)].d[q] + each * (change[size_t(i * (n + 1) + j)].d[q] + 0.02f);
        if (v < best) best = v, from[size_t(j)].d[q] = int8_t(i);
      }
      cost[size_t(j)].d[q] = best;
    }
  auto end = [&](size_t q, double price) {
    int best = 0;
    for (int j = 1; j <= n; ++j)
      if (cost[size_t(j)].d[q] + price * error[size_t(j)].d[q] < cost[size_t(best)].d[q] + price * error[size_t(best)].d[q]) best = j;
    return best;
  };
  double low = 0, high = 40;  // log of the price
  for (int step = 0; step < 30; ++step) {
    const double mid = 0.5 * (low + high);
    double sum = 0;
    for (size_t q = 0; q < cells; ++q) sum += cost[size_t(end(q, std::exp(mid)))].d[q];
    (sum < budget ? low : high) = mid;
  }
  ScalePlan plan;
  plan.brushes = Image<uint16_t>(w, h);
  plan.strokes.assign(size_t(n), 0);
  for (int j = 0; j < n; ++j) plan.demand[j] = Plane(w, h);
  for (size_t q = 0; q < cells; ++q)
    for (int j = end(q, std::exp(low)); j > 0; j = from[size_t(j)].d[q]) {
      const float v = cost[size_t(j)].d[q] - cost[size_t(from[size_t(j)].d[q])].d[q];
      plan.brushes.d[q] = uint16_t(plan.brushes.d[q] | 1u << (j - 1)), plan.demand[j - 1].d[q] = v, plan.strokes[size_t(j - 1)] += v;
    }
  return plan;
}
