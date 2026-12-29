#include "tools.h"

#include <cmath>

#include "rng.h"

std::vector<Point> smoothPath(const std::vector<Point>& c, float step) {
  std::vector<Point> out;
  if (c.empty()) return out;
  const int n = int(c.size());
  for (int i = 0; i + 1 < n; ++i) {
    const Point a = c[std::max(0, i - 1)], b = c[i], d = c[i + 1], e = c[std::min(n - 1, i + 2)];
    const int k = std::max(1, int(std::hypot(d.x - b.x, d.y - b.y) / step + 0.5f));
    for (int j = 0; j < k; ++j) {
      const float t = float(j) / k, t2 = t * t, t3 = t2 * t;
      auto f = [&](float p, float q, float r, float s) {
        return 0.5f * (2 * q + (r - p) * t + (2 * p - 5 * q + 4 * r - s) * t2 + (3 * q - p - 3 * r + s) * t3);
      };
      out.push_back({f(a.x, b.x, d.x, e.x), f(a.y, b.y, d.y, e.y)});
    }
  }
  out.push_back(c.back());
  return out;
}

namespace {
struct Tuft {
  float volume = 0;       // paint held, m * pixel
  Mixture part;           // its composition, fractions
  float strength = 1;     // paint of this tuft relative to the mean: makes the furrows
  float height = 0;       // surface that the tip follows, m (leaky integrator)
  float wander = 0;       // sideways, pixels (leaky integrator)
  size_t last = SIZE_MAX;
  bool down = false;
};
inline void blendInto(Tuft& t, const Mixture& m, float amount) {  // m holds thicknesses with total `amount`
  if (amount <= 0) return;
  const float total = t.volume + amount, keep = t.volume / total, k = 1 / total;
  for (int c = 0; c < kComponents; ++c) t.part[c] = t.part[c] * keep + m[c] * k;
  t.volume = total;
}
inline float smooth(float a, float b, float x) {
  x = std::clamp((x - a) / (b - a), 0.f, 1.f);
  return x * x * (3 - 2 * x);
}

// Scraping: a stiff straight blade, led at a level a little below the mean of what lies under it, shaves off what stands
// higher. The furrows stay as they are, and the support is not cut. The colour does not change: the paint is the same below.
double scrape(Canvas& canvas, const Stroke& s, Undo& undo) {
  const int stations = int(s.path.size()), n = std::max(2, int(s.width / 0.6f + 0.5f));
  float nx = 0, ny = 0, level = 0;
  double removed = 0;
  for (int k = 0; k < stations; ++k) {
    const Point a = s.path[std::max(0, k - 3)], b = s.path[std::min(stations - 1, k + 3)];
    const float dx = b.x - a.x, dy = b.y - a.y, len = std::hypot(dx, dy);
    if (len > 1e-4f) nx = -dy / len, ny = dx / len;
    auto place = [&](int i, size_t& q) {
      const float u = (float(i) / (n - 1) - 0.5f) * s.width;
      const int x = int(std::floor(s.path[k].x + nx * u + 0.5f)), y = int(std::floor(s.path[k].y + ny * u + 0.5f));
      if (x < 0 || y < 0 || x >= canvas.w || y >= canvas.h) return false;
      q = canvas.index(x, y);
      return true;
    };
    double sum = 0, square = 0;
    int m = 0;
    size_t q;
    for (int i = 0; i < n; ++i)
      if (place(i, q)) sum += canvas.relief[q], square += double(canvas.relief[q]) * canvas.relief[q], ++m;
    if (!m) continue;
    const double mean = sum / m, deviation = std::sqrt(std::max(0., square / m - mean * mean));
    const float want = float(mean - std::min(0.2 * deviation, double(s.thickness)));
    level = k ? level + 0.1f * (want - level) : want;  // the hand leads the blade evenly
    for (int i = 0; i < n; ++i) {
      if (!place(i, q)) continue;
      // The blade is a little bowed, and it is set down and lifted gently: its strips have no steps at their borders.
      const float u = std::fabs(2.f * i / (n - 1) - 1), t = std::fabs(2.f * k / (stations - 1) - 1);
      const float lift = 3 * s.thickness * std::max(smooth(0.5f, 1.f, u), smooth(0.7f, 1.f, t));
      const float over = canvas.relief[q] - std::max(level + lift, canvas.support[q] + 1e-5f);
      if (over <= 1e-6f) continue;
      undo.touch(canvas, q);
      canvas.relief[q] -= 0.9f * over, removed += 0.9f * over;
    }
  }
  return -removed;
}
}  // namespace

double apply(Canvas& canvas, const Stroke& s, Undo& undo) {
  const int stations = int(s.path.size());
  if (stations < 2) return 0;
  if (s.scrape) return scrape(canvas, s, undo);
  const bool knife = s.tool == Tool::knife, soft = s.tool == Tool::soft, round = s.tool == Tool::round;
  const int n = std::max(2, int(s.width / 0.6f + 0.5f));
  Rng rng(s.seed);
  std::vector<Tuft> tufts(n);
  // Tufts carry pink-noise differences of load, and of mixture where the paint was not mixed to the end.
  const auto load = pinkNoise(n, std::max(4.f, n * 0.5f), rng.next());
  const auto tone = pinkNoise(n, std::max(4.f, n * 0.7f), rng.next());
  const auto streak = s.streaked ? pinkNoise(n, std::max(6.f, n * 0.4f), rng.next()) : std::vector<float>();
  // Oil makes the paint flow: the furrows of the hairs close, and the paint reaches into the weave.
  const float fluid = std::clamp((s.recipe[kMedium] - 0.15f) / 0.6f, 0.f, 1.f);
  const float uneven = (knife ? 0.15f : soft ? 0.12f : 0.38f) * (1 - 0.6f * fluid), marbling = knife ? 0.35f : 0.13f;
  Mixture lean{};
  for (int c = 0; c < kComponents; ++c) lean[c] = rng.gaussian() * marbling;
  for (int i = 0; i < n; ++i) {
    Tuft& t = tufts[i];
    t.strength = std::clamp(1 + uneven * load[i], 0.15f, 2.2f);
    float sum = 0;
    // Paint from the palette brings its own streaks; without it, noise stands for paint that was not mixed to the end.
    Mixture own = s.recipe;
    if (!s.load.empty()) {
      const float at = float(i) / (n - 1) * (s.load.size() - 1);
      const size_t a = std::min(size_t(at), s.load.size() - 1), b = std::min(a + 1, s.load.size() - 1);
      for (int c = 0; c < kComponents; ++c) own[c] = s.load[a][c] + (at - a) * (s.load[b][c] - s.load[a][c]);
    }
    for (int c = 0; c < kComponents; ++c) {
      const float a = s.streaked ? smooth(-0.6f, 0.6f, streak[i]) : 1.f;
      sum += t.part[c] = (own[c] * a + s.second[c] * (1 - a)) * (s.load.empty() ? std::exp(lean[c] * tone[i]) : 1.f);
    }
    for (int c = 0; c < kComponents; ++c) t.part[c] = sum > 0 ? t.part[c] / sum : (c == kMedium);
    t.volume = s.clean ? 0 : s.thickness * t.strength * s.reach;
  }
  const float full = s.thickness * s.reach;
  double balance = 0;
  std::vector<double> sums;      // for the clean soft brush
  std::vector<float> across(s.clean ? n : 0);
  float nx = 0, ny = 0;
  const float pickup = s.clean ? 0.45f : soft ? 0.12f : 0.22f;
  for (int k = 0; k < stations; ++k) {
    const Point a = s.path[std::max(0, k - 3)], b = s.path[std::min(stations - 1, k + 3)];
    const float dx = b.x - a.x, dy = b.y - a.y, len = std::hypot(dx, dy);
    if (len > 1e-4f) nx = -dy / len, ny = dx / len;
    const float t = float(k) / (stations - 1);
    const float rise = smooth(-0.02f, round ? 0.3f : 0.12f, t), fall = 1 - smooth(round ? 0.55f : 0.8f, 1.05f, t);
    const float pressure = knife ? 1.f : std::min(rise, fall);
    // A round brush narrows with the pressure, a filbert has a rounded tip, a flat keeps its edge.
    const float spread = round ? 0.25f + 0.75f * pressure : s.tool == Tool::filbert ? 0.6f + 0.4f * pressure : 1.f;
    const float half = 0.5f * s.width * spread;
    float blade = 0;
    if (knife) {  // the blade rides on the high places under it, but it bends
      double z = 0;
      int m = 0;
      for (int i = 0; i < n; i += 2) {
        const float u = 2.f * i / (n - 1) - 1;
        const int x = int(s.path[k].x + nx * u * half + 0.5f), y = int(s.path[k].y + ny * u * half + 0.5f);
        if (x < 0 || y < 0 || x >= canvas.w || y >= canvas.h) continue;
        const float r = canvas.relief[canvas.index(x, y)] * 1e4f;
        z += double(r) * r * r, ++m;
      }
      blade = m ? 1e-4f * float(std::cbrt(z / m)) : 0;
    }
    if (s.clean && !knife) {
      // The hairs of a soft smoothing brush lie across many furrows: they follow the mean height beside them, and paint
      // goes from hair to hair.
      const int r = std::clamp(int(8e-4f / (0.6f * canvas.pixel)), 2, std::max(2, n / 4));  // tufts to each side: 8e-4 m
      sums.assign(n + 1, 0);
      for (int i = 0; i < n; ++i) {
        const float u = 2.f * i / (n - 1) - 1;
        const int x = std::clamp(int(s.path[k].x + nx * u * half + 0.5f), 0, canvas.w - 1);
        const int y = std::clamp(int(s.path[k].y + ny * u * half + 0.5f), 0, canvas.h - 1);
        const size_t q = canvas.index(x, y);
        sums[i + 1] = sums[i] + canvas.relief[q] + canvas.film[q];
      }
      for (int i = 0; i < n; ++i) {
        const int a = std::max(0, i - r), b = std::min(n, i + r + 1);
        across[i] = float((sums[b] - sums[a]) / (b - a));
      }
      for (int i = k & 1; i + 1 < n; i += 2) {
        Tuft &a = tufts[i], &b = tufts[i + 1];
        const float total = a.volume + b.volume;
        if (total <= 0) continue;
        for (int c = 0; c < kComponents; ++c) a.part[c] = b.part[c] = (a.part[c] * a.volume + b.part[c] * b.volume) / total;
        a.volume = b.volume = 0.5f * total;
      }
    }
    for (int i = 0; i < n; ++i) {
      Tuft& f = tufts[i];
      const float u = 2.f * i / (n - 1) - 1;
      if (!knife) f.wander += 0.06f * ((s.streaked ? 0.4f : 1.2f) * rng.uniform() - f.wander);
      const int x = int(std::floor(s.path[k].x + nx * (u * half + 2 * f.wander) + 0.5f));
      const int y = int(std::floor(s.path[k].y + ny * (u * half + 2 * f.wander) + 0.5f));
      if (x < 0 || y < 0 || x >= canvas.w || y >= canvas.h) continue;
      const size_t q = canvas.index(x, y);
      if (q == f.last || (s.clean && canvas.film[q] < 1e-7f)) continue;  // a clean tool finds nothing on dry paint
      f.last = q;
      const float z = canvas.relief[q] + canvas.film[q];
      if (knife) {
        f.height = f.down ? f.height + 0.1f * (blade - f.height) : blade;
        f.down = true;
        const float edge = std::fabs(u) > 0.93f ? 1.5f : 1.f;  // the bead along the sides of the blade
        const float want = std::clamp(f.height + s.thickness * edge * f.strength - canvas.relief[q], 0.f, 4 * s.thickness);
        undo.touch(canvas, q);
        Mixture& wet = canvas.wet[q];
        const float over = canvas.film[q] - want;
        if (over > 0) {  // scrape
          Mixture m;
          const float part = 0.85f * over / canvas.film[q];
          for (int c = 0; c < kComponents; ++c) m[c] = wet[c] * part, wet[c] -= m[c];
          blendInto(f, m, 0.85f * over);
          balance -= 0.85f * over;
        } else {
          // Smearing: the blade also exchanges some of the paint that lies there with its own.
          Mixture m;
          for (int c = 0; c < kComponents; ++c) m[c] = 0.5f * wet[c], wet[c] -= m[c];
          const float taken = 0.5f * canvas.film[q];
          blendInto(f, m, taken);
          const float starving = smooth(0, 0.12f, f.volume / (full + 1e-12f));
          const float dep = std::min(f.volume, taken - over * starving);
          for (int c = 0; c < kComponents; ++c) wet[c] += f.part[c] * dep;
          f.volume -= dep, balance += dep - taken;
        }
        canvas.film[q] = wet.total();
        continue;
      }
      if (pressure < 0.02f) continue;
      f.height = s.clean ? across[i] : f.down ? f.height + 0.25f * (z - f.height) : z;
      f.down = true;
      // Contact: a tip follows the mean surface; valleys deeper than its reach stay untouched by a starved brush.
      const float fill = std::min(1.f, f.volume / (0.45f * full + 1e-12f));
      const float depth = 1.2e-5f + 5e-5f * pressure + (1.6f + 2 * fluid) * s.thickness * fill;
      const float contact = std::clamp(1 - (f.height - z) / depth, 0.f, 1.f) * pressure;
      if (contact <= 0) continue;
      undo.touch(canvas, q);
      Mixture& wet = canvas.wet[q];
      // Wet paint that stands above the hair line is pressed down and carried on; dry ridges take less, valleys more.
      // Without this, ridges would grow with each stroke.
      const float over = std::max(0.f, z - f.height - 0.5f * s.thickness);
      const float take = std::min(0.85f, pickup * contact + 0.6f * std::min(1.f, over / (canvas.film[q] + 1e-9f)));
      const float level = std::clamp(1 + 0.6f * fill * (f.height - z) / s.thickness, 0.15f, 1.6f);
      Mixture m;
      for (int c = 0; c < kComponents; ++c) m[c] = wet[c] * take, wet[c] -= m[c];
      const float taken = canvas.film[q] * take;
      blendInto(f, m, taken);
      const float edge = 1 + 0.5f * smooth(0.8f, 1.f, std::fabs(u));  // paint pressed out at the sides
      float dep = 0.55f * s.thickness * f.strength * contact * fill * edge * level + taken * (1 - 0.3f * (over > 0));
      // Smoothing takes from the ridges and fills the furrows, never above the mean height; the rest stays in the brush.
      if (s.clean) dep = std::min(0.6f * f.volume, std::max(0.f, f.height - (z - taken)));
      dep = std::min(dep, f.volume);
      for (int c = 0; c < kComponents; ++c) wet[c] += f.part[c] * dep;
      f.volume -= dep, balance += dep - taken;
      canvas.film[q] = wet.total();
      // Hairs plough the film: some of it goes aside, outwards more often than inwards.
      if (!soft && canvas.film[q] > 2e-6f) {
        const float side = (rng.uniform() + 0.6f * u) > 0 ? 1.4f : -1.4f;
        const int px = int(std::floor(x + nx * side + 0.5f)), py = int(std::floor(y + ny * side + 0.5f));
        if (px >= 0 && py >= 0 && px < canvas.w && py < canvas.h && (px != x || py != y)) {
          const size_t p = canvas.index(px, py);
          if (canvas.relief[p] + canvas.film[p] > z + 2 * s.thickness) continue;  // it does not climb a ridge
          undo.touch(canvas, p);
          const float part = 0.13f * std::min(1.f, contact) * (1 - 0.5f * fluid);
          for (int c = 0; c < kComponents; ++c) {
            const float v = wet[c] * part;
            wet[c] -= v, canvas.wet[p][c] += v;
          }
          canvas.film[q] = wet.total();
          canvas.film[p] = canvas.wet[p].total();
        }
      }
    }
  }
  return balance;
}
