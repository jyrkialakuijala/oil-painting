#include "mixing.h"

#include "rng.h"

Mixer::Mixer(const PaintSet& p) : paints_(p) {
  Rng rng(0x9a1e77e);
  const Spectrum grey = flatSpectrum(0.5f);
  auto add = [&](Mixture m) {
    float s = m.total();
    uint32_t uses = 0;
    Mixture film;
    for (int c = 0; c < kComponents; ++c) {
      m[c] /= s;
      film[c] = 2e-4f * m[c];
      if (m[c] > 0) uses |= 1u << c;
    }
    known_.push_back({m, oklab(filmColor(p, film.v, grey.v, colorWeights())), uses});
  };
  const int n = p.count();
  for (int i = 0; i < n; ++i) {
    Mixture m{};
    m[i] = 1;
    add(m);
  }
  for (int k = 0; k < 6000 && n > 1; ++k) {
    Mixture m{};
    const int parts = 2 + int(rng.next() % 2);
    for (int j = 0; j < parts; ++j) m[int(rng.next() % n)] += std::exp(1.6f * rng.gaussian());  // tinting strengths differ
    add(m);
  }
}

uint32_t Mixer::transparentPigments() const {
  uint32_t m = 0;
  for (int i = 0; i < paints_.count(); ++i)
    if (paints_.opacity(i) < 0.12f) m |= 1u << i;
  return m;
}
uint32_t Mixer::only(const std::vector<std::string>& names) const {
  uint32_t m = 0;
  for (const auto& n : names)
    if (paints_.find(n) >= 0) m |= 1u << paints_.find(n);
  return m;
}

Color Mixer::colorOf(const Mixture& m, const Request& r) const {
  Mixture film;
  for (int c = 0; c < kMedium; ++c) film[c] = m[c] * (1 - r.medium) * r.thickness;
  film[kMedium] = r.medium * r.thickness;
  return oklab(filmColor(paints_, film.v, r.backing.v, colorWeights()));
}

Pile Mixer::refine(Mixture m, const Request& r, uint32_t allowed, int steps) const {
  Color got = colorOf(m, r);
  float error = norm(r.target - got);
  float damping = 1e-3f;
  for (int step = 0; step < steps && error > 0.002f; ++step) {
    Color jac[kMedium];
    float scale[kMedium];
    double a[3][3] = {{damping, 0, 0}, {0, damping, 0}, {0, 0, damping}};
    for (int c = 0; c < paints_.count(); ++c) {
      if (!(allowed >> c & 1)) continue;
      scale[c] = std::sqrt(m[c] + 0.002f);  // step size by share: small shares move by small amounts
      Mixture t = m;
      const float eps = 0.01f * scale[c];
      t[c] += eps;
      const float s = 1 / (1 + eps);
      for (int i = 0; i < kMedium; ++i) t[i] *= s;
      jac[c] = (colorOf(t, r) - got) * (scale[c] / eps);
      const float j[3] = {jac[c].x, jac[c].y, jac[c].z};
      for (int p = 0; p < 3; ++p)
        for (int q = 0; q < 3; ++q) a[p][q] += double(j[p]) * j[q];
    }
    const Color e = r.target - got;
    const double b[3] = {e.x, e.y, e.z};
    const double c00 = a[1][1] * a[2][2] - a[1][2] * a[2][1], c01 = a[1][2] * a[2][0] - a[1][0] * a[2][2],
                 c02 = a[1][0] * a[2][1] - a[1][1] * a[2][0];
    const double det = a[0][0] * c00 + a[0][1] * c01 + a[0][2] * c02;
    if (!(std::fabs(det) > 1e-30)) break;
    const double y0 = (b[0] * c00 + b[1] * (a[0][2] * a[2][1] - a[0][1] * a[2][2]) + b[2] * (a[0][1] * a[1][2] - a[0][2] * a[1][1])) / det;
    const double y1 = (b[0] * c01 + b[1] * (a[0][0] * a[2][2] - a[0][2] * a[2][0]) + b[2] * (a[0][2] * a[1][0] - a[0][0] * a[1][2])) / det;
    const double y2 = (b[0] * c02 + b[1] * (a[0][1] * a[2][0] - a[0][0] * a[2][1]) + b[2] * (a[0][0] * a[1][1] - a[0][1] * a[1][0])) / det;
    Mixture t = m;
    float sum = 0;
    for (int c = 0; c < paints_.count(); ++c) {
      if (allowed >> c & 1) {
        float d = scale[c] * float(jac[c].x * y0 + jac[c].y * y1 + jac[c].z * y2);
        d = std::clamp(d, -0.7f * m[c] - 0.002f, 0.5f * m[c] + 0.05f);
        t[c] = std::max(0.f, m[c] + d);
      } else {
        t[c] = 0;
      }
      sum += t[c];
    }
    if (sum <= 0) break;
    for (int c = 0; c < kMedium; ++c) t[c] /= sum;
    const Color g = colorOf(t, r);
    const float err = norm(r.target - g);
    if (err < error) {
      m = t, got = g, error = err, damping = std::max(1e-6f, damping * 0.4f);
    } else {
      damping *= 6;
      if (damping > 10) break;
    }
  }
  return {m, got, error};
}

Pile Mixer::mix(const Request& r) const {
  const Known* best[3] = {nullptr, nullptr, nullptr};
  float d[3] = {1e9f, 1e9f, 1e9f};
  for (const Known& k : known_) {
    if (k.uses & ~r.allowed) continue;
    const float e = norm2(k.masstone - r.target);
    for (int i = 0; i < 3; ++i)
      if (e < d[i]) {
        for (int j = 2; j > i; --j) d[j] = d[j - 1], best[j] = best[j - 1];
        d[i] = e, best[i] = &k;
        break;
      }
  }
  Pile result{Mixture{}, {0, 0, 0}, 1e9f};
  for (const Known* k : best)
    if (k) {
      const Pile p = refine(k->recipe, r, r.allowed, 25);
      if (p.error < result.error) result = p;
      if (result.error < 0.004f) break;
    }
  // Keep the four main pigments by their effect on the colour, which is strength times share.
  std::vector<std::pair<float, int>> weight;
  for (int c = 0; c < paints_.count(); ++c) {
    if (result.recipe[c] <= 0) continue;
    Mixture without = result.recipe;
    without[c] = 0;
    const float s = without.total();
    if (s <= 0) {
      weight.push_back({1e9f, c});
      continue;
    }
    for (int i = 0; i < kMedium; ++i) without[i] /= s;
    weight.push_back({norm(colorOf(without, r) - result.got), c});
  }
  std::sort(weight.rbegin(), weight.rend());
  if (weight.size() > 4) {
    uint32_t keep = 0;
    Mixture m{};
    float sum = 0;
    for (int i = 0; i < 4; ++i) keep |= 1u << weight[i].second, sum += m[weight[i].second] = result.recipe[weight[i].second];
    if (sum > 0) {
      for (int c = 0; c < kMedium; ++c) m[c] /= sum;
      const Pile p = refine(m, r, keep, 25);
      if (p.error < result.error + 0.006f) result = p;
    }
  }
  for (int c = 0; c < kMedium; ++c) result.recipe[c] *= 1 - r.medium;
  result.recipe[kMedium] = r.medium;
  return result;
}
