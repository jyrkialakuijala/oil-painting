#include "tools.h"

#include <cmath>

#include "rng.h"

constexpr float kPi = 3.14159265f;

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

// How the surface lies under a blade: the straight line that fits it best across the width (u: -1..1).
struct Lie {
  double n = 0, u = 0, uu = 0, z = 0, zz = 0, uz = 0;
  void add(double at, double height) { ++n, u += at, uu += at * at, z += height, zz += height * height, uz += at * height; }
  double slope() const { return (uz - u * z / n) / (uu - u * u / n + 0.02 * n); }  // regularized: a blade that is half outside lies flat
  double mean() const { return (z - slope() * u) / n; }                              // height at the middle of the blade
  double deviation() const {
    const double s = slope(), a = mean();
    return std::sqrt(std::max(0., (zz - 2 * a * z - 2 * s * uz + 2 * a * s * u + a * a * n + s * s * uu) / n));
  }
};

// Scraping: a stiff straight blade, tilted as the surface is and led a little below its mean level there, shaves off what
// stands higher. The furrows stay as they are, and the support is not cut. The colour does not change: the paint is the same below.
double scrape(Canvas& canvas, const Stroke& s, Undo& undo) {
  const int stations = int(s.path.size()), n = std::max(2, int(s.width / 0.6f + 0.5f));
  float nx = 0, ny = 0, level = 0, tilt = 0;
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
    Lie lie;
    size_t q;
    for (int i = 0; i < n; ++i)
      if (place(i, q)) lie.add(2. * i / (n - 1) - 1, canvas.relief[q]);
    if (!lie.n) continue;
    const double slope = lie.slope(), mean = lie.mean(), deviation = lie.deviation();
    tilt = k ? tilt + 0.1f * (float(slope) - tilt) : float(slope);
    const float want = float(mean - std::min(0.2 * deviation, double(s.thickness)));
    level = k ? level + 0.1f * (want - level) : want;  // the hand leads the blade evenly
    for (int i = 0; i < n; ++i) {
      if (!place(i, q)) continue;
      // The blade is a little bowed, and it is set down and lifted gently: its strips have no steps at their borders.
      const float v = 2.f * i / (n - 1) - 1, u = std::fabs(v), t = std::fabs(2.f * k / (stations - 1) - 1);
      const float lift = 3 * s.thickness * std::max(smooth(0.5f, 1.f, u), smooth(0.7f, 1.f, t));
      const float over = canvas.relief[q] - std::max(level + tilt * v + lift, canvas.support[q] + 1e-5f);
      if (over <= 1e-6f) continue;
      undo.touch(canvas, q);
      canvas.relief[q] -= 0.9f * over, removed += 0.9f * over;
    }
  }
  return -removed;
}
}  // namespace

const BrushMake& brushOf(Tool tool) {
  //                          thick  point shape drag  splay  set   lift  furrow tuft   follow pickup gaps  even
  static const BrushMake flat    {0.22f, 0.10f, 6.f, 0.45f, 0.10f, 0.25f, 0.45f, 0.62f, 8e-4f, 0.14f, 0.26f, 0.f, 0.02f};   // hog bristle
  static const BrushMake filbert {0.28f, 0.55f, 2.6f, 0.50f, 0.14f, 0.35f, 0.70f, 0.50f, 7e-4f, 0.18f, 0.24f, 0.f, 0.04f};  // hog bristle, a rounded tip
  static const BrushMake round   {1.00f, 0.92f, 1.1f, 0.70f, 0.10f, 0.90f, 2.60f, 0.20f, 3e-4f, 0.40f, 0.16f, 0.f, 0.15f};  // sable, a point
  static const BrushMake soft    {0.45f, 0.45f, 2.0f, 0.60f, 0.22f, 0.60f, 1.00f, 0.10f, 3e-4f, 0.45f, 0.10f, 0.f, 0.30f};  // badger, for blending and glazes
  static const BrushMake rigger  {1.00f, 0.80f, 1.0f, 2.50f, 0.05f, 1.50f, 10.0f, 0.10f, 2e-4f, 0.50f, 0.10f, 0.f, 0.20f};  // few long sable hairs that hold much paint
  static const BrushMake fan     {0.10f, 0.35f, 2.0f, 0.40f, 0.25f, 0.35f, 0.80f, 0.75f, 1e-3f, 0.20f, 0.20f, 0.45f, 0.00f};  // a thin spread row of separate tufts
  switch (tool) {
    case Tool::flat: case Tool::knife: return flat;
    case Tool::filbert: return filbert;
    case Tool::round: return round;
    case Tool::soft: return soft;
    case Tool::rigger: return rigger;
    case Tool::fan: return fan;
  }
  return flat;
}

namespace {
struct Hair {
  float u, v;             // place in the ferrule: across -1..1, along -1..1
  float gap;              // pressure at which it first touches
  float x = 0, y = 0;     // its tip against the ferrule, pixels: towed behind it
  float jx, jy;           // a fixed part of a pixel, so that the edge is not a staircase
  float volume = 0;       // m * pixel
  float strength = 1;
  float loose = 1;        // its own length against the mean
  Mixture part;
  float height = 0;
  float wander = 0;
  size_t last = SIZE_MAX;
  bool down = false;
};
inline void take(Hair& t, const Mixture& m, float amount) {
  if (amount <= 0) return;
  const float total = t.volume + amount, keep = t.volume / total, k = 1 / total;
  for (int c = 0; c < kComponents; ++c) t.part[c] = t.part[c] * keep + m[c] * k;
  t.volume = total;
}

// A loaded brush that is set down and lifted again without being led: the paint is pressed out from under all the hairs and
// runs together into one drop, a little uneven at the rim, fuller in the middle and in the hollows of the ground.
double setDown(Canvas& canvas, const Stroke& s, Undo& undo) {
  const Point a = s.path.front(), e = s.path.back(), mid = s.path[s.path.size() / 2];
  const float way = std::hypot(e.x - a.x, e.y - a.y), half = std::max(0.7f, 0.5f * s.width), longer = half + 0.5f * way;
  const float cx = way > 1e-4f ? (e.x - a.x) / way : 1.f, cy = way > 1e-4f ? (e.y - a.y) / way : 0.f;
  Rng rng(s.seed);
  const float two = 0.05f * rng.gaussian(), three = 0.04f * rng.gaussian(), turn2 = 2 * kPi * rng.unit(), turn3 = 2 * kPi * rng.unit();
  const int r = int(1.3f * longer) + 2, x0 = std::max(0, int(mid.x) - r), x1 = std::min(canvas.w - 1, int(mid.x) + r);
  const int y0 = std::max(0, int(mid.y) - r), y1 = std::min(canvas.h - 1, int(mid.y) + r);
  // The share of a pixel under the drop, and the distance from the middle (1 at the rim).
  const auto under = [&](int x, int y, float& far) {
    const float dx = x - mid.x, dy = y - mid.y, u = (dx * cx + dy * cy) / longer, v = (dy * cx - dx * cy) / half;
    const float angle = std::atan2(v, u), rim = std::clamp(1 + two * std::cos(2 * angle + turn2) + three * std::cos(3 * angle + turn3), 0.8f, 1.2f);
    far = std::hypot(u, v) / rim;
    return std::clamp(0.5f + (1 - far) * half, 0.f, 1.f);
  };
  double height = 0, area = 0;
  float far = 0;
  for (int y = y0; y <= y1; ++y)
    for (int x = x0; x <= x1; ++x) {
      const float part = under(x, y, far);
      const size_t q = canvas.index(x, y);
      height += part * (canvas.relief[q] + canvas.film[q]), area += part;
    }
  if (area <= 0) return 0;
  const float mean = float(height / area);
  double balance = 0;
  for (int y = y0; y <= y1; ++y)
    for (int x = x0; x <= x1; ++x) {
      const float part = under(x, y, far);
      if (part <= 0) continue;
      const size_t q = canvas.index(x, y);
      undo.touch(canvas, q);
      Mixture own = s.recipe;
      if (!s.load.empty()) {
        const float at = std::clamp(0.5f + 0.5f * ((y - mid.y) * cx - (x - mid.x) * cy) / half, 0.f, 1.f) * (s.load.size() - 1);
        const size_t l = std::min(size_t(at), s.load.size() - 1), n = std::min(l + 1, s.load.size() - 1);
        for (int c = 0; c < kComponents; ++c) own[c] = s.load[l][c] + (at - l) * (s.load[n][c] - s.load[l][c]);
      }
      Mixture& wet = canvas.wet[q];
      const float z = canvas.relief[q] + canvas.film[q], hollow = std::clamp(1 + 0.5f * (mean - z) / s.thickness, 0.4f, 1.6f);
      const float dep = s.thickness * part * (1.25f - 0.4f * std::min(1.f, far * far)) * hollow, away = 0.15f * part;
      const float taken = canvas.film[q] * away;
      for (int c = 0; c < kComponents; ++c) wet[c] = wet[c] * (1 - away) + own[c] * dep;
      canvas.film[q] = wet.total(), balance += dep - taken;
    }
  return balance;
}

// A loaded brush. The ferrule goes along the path; each hair has its place in it and is towed behind it as far as the
// pressure bends it (a tractrix), so that tips cut the corners, trail in turns and flick forward when the brush is lifted.
// The hairs that are longest touch first: a pointed brush widens with the pressure, a filbert sets down an oval, and a flat
// brush leaves the edge of its hairs. Every hair carries paint of its own, fed from the belly of the brush.
double brushStroke(Canvas& canvas, const Stroke& s, Undo& undo) {
  const BrushMake& b = brushOf(s.tool);
  const int stations = int(s.path.size());
  const float step = 0.5f, width = std::max(1.f, s.width), half = 0.5f * width;
  Rng rng(s.seed);
  // Hairs stand closer than the pixels; a thick bundle has several rows of them, one behind the other.
  const int rows = std::clamp(int(b.thick * width / 2.5f + 0.5f), width < 6 ? 2 : 1, 3);
  const int n = std::max(3, int(width / (rows > 1 ? 0.8f : 0.6f) + 0.5f));
  const float share = 1.f / rows;
  const float tuft = std::clamp(b.tuft / canvas.pixel * n / width, 2.f, std::max(2.5f, 0.5f * n));  // in hairs
  const auto load = pinkNoise(n, std::max(4.f, 1.5f * tuft), rng.next());
  const auto fine = pinkNoise(n, std::max(3.f, 0.5f * tuft), rng.next());
  const auto tone = pinkNoise(n, std::max(4.f, n * 0.7f), rng.next());
  const auto streak = s.streaked ? pinkNoise(n, std::max(6.f, n * 0.4f), rng.next()) : std::vector<float>();
  const auto hand = pinkNoise(stations, std::max(8.f, 8 * width / step), rng.next());  // the pressure of a hand is never quite even
  const float fluid = std::clamp((s.recipe[kMedium] - 0.15f) / 0.6f, 0.f, 1.f);
  const float furrow = b.furrow * (1 - 0.65f * fluid);
  Mixture lean{};
  for (int c = 0; c < kComponents; ++c) lean[c] = rng.gaussian() * 0.13f;
  std::vector<Hair> hairs(size_t(n) * rows);
  for (int i = 0; i < n; ++i) {
    Mixture own = s.recipe;
    if (!s.load.empty()) {
      const float at = float(i) / (n - 1) * (s.load.size() - 1);
      const size_t l = std::min(size_t(at), s.load.size() - 1), r = std::min(l + 1, s.load.size() - 1);
      for (int c = 0; c < kComponents; ++c) own[c] = s.load[l][c] + (at - l) * (s.load[r][c] - s.load[l][c]);
    }
    Mixture part{};
    float sum = 0;
    for (int c = 0; c < kComponents; ++c) {
      const float a = s.streaked ? smooth(-0.6f, 0.6f, streak[i]) : 1.f;
      sum += part[c] = (own[c] * a + s.second[c] * (1 - a)) * (s.load.empty() ? std::exp(lean[c] * tone[i]) : 1.f);
    }
    for (int c = 0; c < kComponents; ++c) part[c] = sum > 0 ? part[c] / sum : (c == kMedium);
    for (int r = 0; r < rows; ++r) {
      Hair& f = hairs[size_t(r) * n + i];
      const float v = rows > 1 ? 2.f * r / (rows - 1) - 1 : 0.f;
      f.v = v;
      f.u = 2.f * (i + (rows > 1 ? 0.5f * (r & 1) : 0.f)) / (n - 0.5f * (rows > 1)) - 1;
      if (b.thick > 0.8f) f.u *= std::sqrt(1 - 0.7f * v * v);  // a round bundle
      const float radius = std::min(1.f, b.thick > 0.8f ? std::sqrt(f.u * f.u + 0.35f * v * v) : std::fabs(f.u));
      f.gap = std::clamp(b.point * std::pow(radius, b.shape) + 0.10f * furrow * fine[i] + 0.05f * rng.uniform() * (width > 6), 0.f, 0.97f);
      f.loose = 1 + 0.25f * rng.uniform();
      f.jx = 0.3f * rng.uniform(), f.jy = 0.3f * rng.uniform();
      // Tufts: load comes in ridges with sharp valleys between them.
      f.strength = std::clamp(1 + furrow * (0.8f * load[i] + 0.45f * fine[i]) + 0.10f * rng.uniform(), 0.08f, 2.4f);
      if (b.gaps > 0) f.strength *= smooth(b.gaps - 0.45f, b.gaps - 0.05f, 0.5f + 0.4f * fine[i]);
      f.part = part;
      f.volume = s.thickness * f.strength * s.reach * share;
    }
  }
  // The point of the brush is its longest hair, and touches at once, also where few hairs stand for the bundle.
  float first = 1;
  for (const Hair& f : hairs) first = std::min(first, f.gap);
  for (Hair& f : hairs) f.gap = (f.gap - first) / (1 - first);
  const float full = s.thickness * s.reach * share, way = step * (stations - 1);
  // On a short stroke the touch and the lift share the way.
  const float fit = std::min(1.f, 0.85f * way / ((b.set + b.lift) * width + 1e-6f)), set = std::max(1.f, b.set * width * fit), lift = std::max(1.f, b.lift * width * fit);
  double balance = 0;
  float tx = 0, ty = 0;
  const int look = std::max(3, int(0.15f * width / step));
  const int exchange = std::max(2, int(0.25f * width / step));
  // The first touch and the last one happen in place; the hairs lie down and stand up again within the footprint.
  for (int k = 0; k < stations; ++k) {
    const Point a = s.path[std::max(0, k - look)], e = s.path[std::min(stations - 1, k + look)];
    const float dx = e.x - a.x, dy = e.y - a.y, len = std::hypot(dx, dy);
    if (len > 1e-4f) {  // the wrist turns the ferrule a little after the hand
      const float turn = k ? std::min(1.f, 1.6f * step / (0.5f * width + 1)) : 1.f;
      tx += turn * (dx / len - tx), ty += turn * (dy / len - ty);
    }
    const float norm = 1 / (std::hypot(tx, ty) + 1e-6f), cx = tx * norm, cy = ty * norm, nx = -cy, ny = cx;
    const float gone = k * step, left = way - gone;
    const float led = (0.12f + 0.88f * smooth(-0.35f * set, set, gone)) * smooth(-0.05f * lift, lift, left);
    const float pressure = std::clamp(led * (0.95f + 0.09f * hand[k]), 0.f, 1.f);
    const float wide = half * (1 - b.splay * (1 - pressure));
    for (int r = 0; r < rows; ++r)
      for (int i = 0; i < n; ++i) {
        Hair& f = hairs[size_t(r) * n + i];
        const float press = (pressure - f.gap) / (1 - f.gap);
        f.wander += 0.05f * (1.2f * rng.uniform() - f.wander);
        const float side = f.u * wide + (width > 3 ? 1.6f : 0.5f) * f.wander, along = f.v * half * b.thick * 0.8f;
        const float rx = s.path[k].x + nx * side + cx * along, ry = s.path[k].y + ny * side + cy * along;
        // Towed: never farther behind the ferrule than the hair is bent.
        if (k == 0) f.x = rx, f.y = ry;
        // Small changes of the pressure do not move the tips: friction holds them. Tips do not come loose all at once.
        const float bent = b.drag * width * std::max(0.f, (led - f.gap) / (1 - f.gap)) * f.loose + 0.01f;
        const float hx = f.x - rx, hy = f.y - ry, far = std::hypot(hx, hy);
        if (far > bent) f.x = rx + hx * bent / far, f.y = ry + hy * bent / far;
        if (press <= 0.02f) {
          f.down = false;
          continue;
        }
        const int x = int(std::floor(f.x + f.jx + 0.5f)), y = int(std::floor(f.y + f.jy + 0.5f));
        if (x < 0 || y < 0 || x >= canvas.w || y >= canvas.h) continue;
        const size_t q = canvas.index(x, y);
        if (q == f.last) continue;
        f.last = q;
        const float z = canvas.relief[q] + canvas.film[q];
        f.height = f.down ? f.height + b.follow * (z - f.height) : z;
        f.down = true;
        const float touch = std::min(1.f, (1.6f + 6 * b.follow) * press);  // wet soft hair keeps together: a clean edge
        const float fill = std::min(1.f, f.volume / (0.4f * full + 1e-12f));
        // How deep into the weave the paint reaches: by pressure, by its body, by the oil. A starved hair only grazes.
        const float depth = 0.8e-5f + 5e-5f * std::min(1.f, press * (1 + 3 * b.follow)) * (0.4f + 0.6f * b.follow + 0.3f * fill) + (1.5f + 2.5f * fluid) * s.thickness * fill;
        const float contact = std::clamp(1.15f - (f.height - z) / depth, 0.f, 1.f) * touch;
        if (contact <= 0) continue;
        undo.touch(canvas, q);
        Mixture& wet = canvas.wet[q];
        const float over = std::max(0.f, z - f.height - 0.5f * s.thickness);
        const float part = std::min(0.85f, share * b.pickup * 1.4f * contact + 0.5f * std::min(1.f, over / (canvas.film[q] + 1e-9f)));
        const float level = std::clamp(1 + 0.6f * fill * (f.height - z) / s.thickness, 0.15f, 1.6f);
        Mixture m;
        for (int c = 0; c < kComponents; ++c) m[c] = wet[c] * part, wet[c] -= m[c];
        const float taken = canvas.film[q] * part;
        take(f, m, taken);
        // Paint is pressed out at the sides, and a little heap stays where a full brush was set down.
        const float edge = 1 + 0.6f * smooth(0.80f, 1.f, std::fabs(f.u)) * (1 - 0.6f * fluid) + 0.5f * smooth(0.5f * set, 0.f, gone) * (1 - fluid);
        float dep = share * 0.62f * s.thickness * f.strength * contact * fill * edge * level + taken * (1 - 0.3f * (over > 0));
        dep = std::min(dep, f.volume);
        for (int c = 0; c < kComponents; ++c) wet[c] += f.part[c] * dep;
        f.volume -= dep, balance += dep - taken;
        canvas.film[q] = wet.total();
        // Stiff hairs plough: some of the paint goes aside, outwards more often than inwards.
        if (canvas.film[q] > 2e-6f && b.follow < 0.3f) {
          const float to = (rng.uniform() + 0.6f * f.u) > 0 ? 1.4f : -1.4f;
          const int px = int(std::floor(x + nx * to + 0.5f)), py = int(std::floor(y + ny * to + 0.5f));
          if (px >= 0 && py >= 0 && px < canvas.w && py < canvas.h && (px != x || py != y)) {
            const size_t p = canvas.index(px, py);
            if (canvas.relief[p] + canvas.film[p] > z + 2 * s.thickness) continue;
            undo.touch(canvas, p);
            const float aside = share * 0.17f * contact * (1 - 0.5f * fluid);
            for (int c = 0; c < kComponents; ++c) {
              const float amount = wet[c] * aside;
              wet[c] -= amount, canvas.wet[p][c] += amount;
            }
            canvas.film[q] = wet.total(), canvas.film[p] = canvas.wet[p].total();
          }
        }
      }
    // Paint creeps from hair to hair: soft hair evens itself out, bristles hardly do.
    if (b.even > 0 && k % exchange == 0)
      for (int r = 0; r < rows; ++r)
        for (int i = (k / exchange) & 1; i + 1 < n; i += 2) {
          Hair &one = hairs[size_t(r) * n + i], &two = hairs[size_t(r) * n + i + 1];
          const float a = 0.5f * b.even * one.volume, c = 0.5f * b.even * two.volume;
          Mixture ma, mb;
          for (int j = 0; j < kComponents; ++j) ma[j] = one.part[j] * a, mb[j] = two.part[j] * c;
          one.volume -= a, two.volume -= c;
          take(one, mb, c), take(two, ma, a);
        }
  }
  return balance;
}
}  // namespace

double apply(Canvas& canvas, const Stroke& s, Undo& undo) {
  const int stations = int(s.path.size());
  if (stations < 2) return 0;
  if (s.scrape) return scrape(canvas, s, undo);
  if (!s.clean && s.tool != Tool::knife) return 0.5f * (stations - 1) < 0.6f * s.width ? setDown(canvas, s, undo) : brushStroke(canvas, s, undo);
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
  std::vector<float> under;
  std::vector<float> across(s.clean ? n : 0);
  float nx = 0, ny = 0, tilt = 0;
  // A thick load is set down and lifted off gradually: no steps at the ends of the touch.
  const bool feathered = knife && s.thickness > 2e-4f;
  const float pickup = s.clean ? 0.45f : soft ? 0.12f : 0.22f;
  // A clean brush smudges: it carries what it takes for a part of its own width before it has given it back.
  const float giving = std::min(0.6f, 1 / (1 + 0.15f * s.width));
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
    if (knife) {  // the blade is tilted as the surface is, and rides on the high places under it, but it bends
      Lie lie;
      std::vector<float>& found = under;
      found.assign(n, -1);
      for (int i = 0; i < n; i += 2) {
        const float u = 2.f * i / (n - 1) - 1;
        const int x = int(s.path[k].x + nx * u * half + 0.5f), y = int(s.path[k].y + ny * u * half + 0.5f);
        if (x < 0 || y < 0 || x >= canvas.w || y >= canvas.h) continue;
        found[i] = canvas.relief[canvas.index(x, y)];
        lie.add(u, found[i]);
      }
      if (lie.n) {
        const float slope = float(lie.slope()), mean = float(lie.mean());
        double above = 0;
        for (int i = 0; i < n; i += 2)
          if (found[i] >= 0) {
            const double over = 1e4 * std::max(0.f, found[i] - mean - slope * (2.f * i / (n - 1) - 1));
            above += over * over * over;
          }
        tilt = k ? tilt + 0.1f * (slope - tilt) : slope;
        blade = mean + 1e-4f * float(std::cbrt(above / lie.n));
      }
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
        const float here = blade + tilt * u;
        f.height = f.down ? f.height + 0.1f * (here - f.height) : here;
        f.down = true;
        const float edge = std::fabs(u) > 0.93f ? 1.5f : 1.f;  // the bead along the sides of the blade
        const float ends = feathered ? smooth(0, 0.25f, t) * smooth(1, 0.75f, t) * (1 - smooth(0.6f, 1.f, std::fabs(u))) : 1.f;
        const float want = std::clamp(f.height + s.thickness * edge * ends * f.strength - canvas.relief[q], 0.f, std::max(4 * s.thickness, 4e-4f));  // paint is pressed into cracks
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
      if (s.clean) dep = std::min(giving * f.volume, std::max(0.f, f.height - (z - taken)));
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
