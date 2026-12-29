// Tests of the physics and of the rules of the work. usage: test data/pigments.csv
#include <cstdio>
#include <numeric>

#include "judge.h"
#include "mixing.h"
#include "painter.h"
#include "rng.h"
#include "tools.h"

static int failed = 0;
static void check(bool ok, const char* what, double value = 0) {
  std::printf("%s  %s (%.4g)\n", ok ? "ok  " : "FAIL", what, value);
  failed += !ok;
}

int main(int argc, char** argv) {
  const PaintSet paints = loadPaints(argc > 1 ? argv[1] : "data/pigments.csv", paletteByName("full"));
  const int white = paints.find("Titanium White"), black = paints.find("Carbon Black"), umber = paints.find("Burnt Umber");
  {  // Kubelka-Munk: no film shows the backing; a thick film hides it and has R = 1 + K/S - sqrt((K/S)^2 + 2 K/S)
    Spectrum r, dark = flatSpectrum(0.05f), light = flatSpectrum(0.9f), a, b;
    Mixture m{};
    filmReflectance(paints, m.v, light.v, r.v);
    check(std::fabs(r[8] - 0.9f) < 1e-3, "an empty film shows the backing", r[8]);
    m[umber] = 5e-3f;
    filmReflectance(paints, m.v, dark.v, a.v), filmReflectance(paints, m.v, light.v, b.v);
    const double q = paints.K[umber][8] / paints.S[umber][8], want = 1 + q - std::sqrt(q * q + 2 * q);
    check(std::fabs(a[8] - b[8]) < 1e-4 && std::fabs(a[8] - want) < 1e-3, "a thick film hides and has the masstone", a[8] - want);
    // Two thin films, one dried under the other, are one film of the sum.
    m[umber] = 1e-5f;
    filmReflectance(paints, m.v, light.v, a.v), filmReflectance(paints, m.v, a.v, b.v);
    m[umber] = 2e-5f;
    filmReflectance(paints, m.v, light.v, r.v);
    check(std::fabs(b[8] - r[8]) < 1e-3, "films compose", b[8] - r[8]);
  }
  {
    const Color c = linearRgb(flatSpectrum(1), colorWeights());
    check(std::fabs(c.x - 1) + std::fabs(c.y - 1) + std::fabs(c.z - 1) < 1e-4, "a perfect reflector is white", c.y);
  }
  const Mixer mixer(paints);
  {  // colours made from known recipes must be found again
    Rng rng(5);
    double worst = 0;
    int most = 0;
    for (int i = 0; i < 200; ++i) {
      Mixture m{};
      float sum = 0;
      for (int k = 0; k < 3; ++k) {
        const int c = int(rng.next() % paints.count());
        const float v = 0.05f + rng.unit();
        m[c] += v, sum += v;
      }
      const float t = 1e-4f;
      Mixture film;
      for (int c = 0; c < kComponents; ++c) film[c] = m[c] / sum * 0.8f * t;
      film[kMedium] = 0.2f * t;
      const Spectrum back = flatSpectrum(0.4f);
      const Pile p = mixer.mix({oklab(filmColor(paints, film.v, back.v, colorWeights())), t, 0.2f, mixer.allPigments(), back});
      worst = std::max(worst, double(p.error));
      int used = 0;
      for (int c = 0; c < kMedium; ++c) used += p.recipe[c] > 0;
      most = std::max(most, used);
      if (std::fabs(p.recipe.total() - 1) > 1e-4) worst = 1;
    }
    check(worst < 0.02, "the mixer finds reachable colours, worst Oklab error", worst);
    check(most <= 5, "with few pigments", most);
  }
  Canvas canvas(300, 240, 2e-4f, paints);
  canvas.prepareSupport("linen", true, 3);
  Undo undo;
  auto volume = [&] { return canvas.wetVolume() / (canvas.pixel * canvas.pixel); };
  for (Tool tool : {Tool::flat, Tool::filbert, Tool::round, Tool::soft, Tool::knife}) {
    Stroke s;
    s.tool = tool, s.width = 24, s.thickness = 1e-4f, s.reach = 200;
    s.recipe[white] = 0.7f, s.recipe[umber] = 0.1f, s.recipe[kMedium] = 0.2f;
    s.path = smoothPath({{40, 60}, {150, 100 + 20.f * int(tool)}, {260, 90}}, 0.5f);
    const double before = volume();
    undo.begin(canvas.wet.size());
    const double given = apply(canvas, s, undo), gained = volume() - before;
    check(std::fabs(given - gained) < 2e-3 * std::fabs(gained) + 1e-6, "paint is conserved between tool and canvas", (given - gained) / gained);
    float least = 0;
    for (const Mixture& m : canvas.wet)
      for (float f : m.v) least = std::min(least, f);
    check(least > -1e-9f, "no negative paint", least);
  }
  {
    const auto film = canvas.film;
    Stroke s;
    s.width = 30, s.recipe[black] = 1, s.path = smoothPath({{20, 200}, {280, 40}}, 0.5f);
    undo.begin(canvas.wet.size());
    apply(canvas, s, undo);
    const bool changed = canvas.film != film;
    undo.restore(canvas);
    check(changed && canvas.film == film, "a stroke can be wiped off exactly");
    const double before = volume();
    canvas.settle(10);
    check(std::fabs(volume() / before - 1) < 1e-4, "levelling conserves paint", volume() / before - 1);
    const Color wet = canvas.colorAt(canvas.index(150, 110));
    canvas.dry();
    check(volume() == 0 && norm(canvas.colorAt(canvas.index(150, 110)) - wet) < 0.03, "drying keeps the colour", norm(canvas.colorAt(canvas.index(150, 110)) - wet));
  }
  for (Tool tool : {Tool::knife, Tool::soft}) {  // smoothing: fresh paint gets smoother; dry paint does not feel it
    Canvas c(300, 200, 2e-4f, paints);
    Stroke s;
    s.width = 40, s.thickness = 1.5e-4f, s.reach = 400, s.recipe[white] = 1;
    s.path = smoothPath({{30, 100}, {270, 100}}, 0.5f);
    undo.begin(c.wet.size());
    apply(c, s, undo);
    auto rough = [&] {
      double sum = 0;
      for (int x = 90; x < 210; ++x)
        for (int y = 90; y < 110; ++y) sum += std::fabs(c.film[c.index(x, y)] - c.film[c.index(x, y + 1)]);
      return sum;
    };
    Stroke t = s;
    t.tool = tool, t.clean = true, t.width = 50, t.thickness = 2e-5f;
    const double before = rough();
    auto highest = [&] {
      float z = 0;
      for (size_t q = 0; q < c.film.size(); ++q) z = std::max(z, c.relief[q] + c.film[q]);
      return z;
    };
    const float top = highest();
    apply(c, t, undo);
    check(rough() < 0.8 * before, tool == Tool::knife ? "a clean knife levels fresh paint" : "a soft brush smooths fresh paint", rough() / before);
    check(highest() < 1.05f * top, "smoothing piles nothing up", highest() / top);
    c.dry();
    const auto relief = c.relief;
    apply(c, t, undo);
    c.dry();
    check(c.relief == relief, "and does nothing to dry paint");
  }
  {  // the judge: exactly the goal costs nothing; streaks out of phase are good texture but bad points; crosswise is bad
    const Judge judge;
    ColorImage goal(200, 200), same(200, 200), shifted(200, 200), across(200, 200);
    for (int y = 0; y < 200; ++y)
      for (int x = 0; x < 200; ++x) {
        auto wave = [](float t) { return 0.6f + 0.08f * std::sin(t * 0.9f); };
        goal.at(x, y) = same.at(x, y) = {wave(float(x)), 0, 0}, shifted.at(x, y) = {wave(x + 3.5f), 0, 0}, across.at(x, y) = {wave(float(y)), 0, 0};
      }
    auto cost = [&](const ColorImage& seen, float texture) {
      Judge::View v;
      judge.look(v, {texture, 1, 1}, goal, seen, 80, 80, 120, 120);
      return v.costBefore;
    };
    check(cost(same, 0) < 1e-9, "the goal itself costs nothing", cost(same, 0));
    check(cost(shifted, 1) < 0.1 * cost(shifted, 0), "streaks out of phase pass as texture", cost(shifted, 1) / cost(shifted, 0));
    check(cost(across, 1) > 5 * cost(shifted, 1), "streaks across do not", cost(across, 1) / cost(shifted, 1));
  }
  {  // a small painting: the budget, fat over lean, far to near, and the same again from the same seed
    ColorImage photo(200, 240), masks(200, 240);
    for (int y = 0; y < 240; ++y)
      for (int x = 0; x < 200; ++x) {
        const bool in = std::hypot(x - 100.f, y - 120.f) < 60;
        photo.at(x, y) = in ? Color{0.8f, 0.6f, 0.45f} * (0.6f + 0.004f * x) : Color{0.35f, 0.4f, 0.45f};
        masks.at(x, y) = {in ? 0.6f : 0.06f, in ? 1.f : 0.f, in ? 1 / 255.f : 0.f};
      }
    const Style style = styleByName("classical");
    std::vector<float> relief[2];
    for (int turn = 0; turn < 2; ++turn) {
      Canvas small(200, 240, 1e-3f, paints);
      small.prepareSupport("linen", true, 1);
      const Scene scene = lookAt(photo, masks, paints, 0.5f, style);
      Painter painter(small, scene, mixer, style, 9);
      const float start = painter.error();
      size_t last = 0;
      bool within = true, kept = true;
      int layer = 0;
      bool wet = false;
      std::vector<float> oil;
      size_t looked = 0, lean = 0;
      auto volumeOf = [](const Canvas& c) { return c.wetVolume(); };
      size_t onBackground = 0, under = 0;
      std::vector<Color> sky;
      std::vector<Spectrum> base;
      std::vector<float> height;
      bool order = true;
      for (const Pass& p : painter.layers("background")) {
        if (volumeOf(small) == 0) oil = small.oil;
        const float before = painter.error();
        const bool later = p.layer > 0 || (p.layer < 0 && p.kind != Pass::value && p.kind != Pass::draw);
        if (later && sky.empty())
          for (size_t q = 0; q < small.wet.size(); ++q) sky.push_back(small.colorAt(q));
        if (later && base.empty()) base = small.base, height = small.relief;
        wet |= volumeOf(small) > 0 && p.kind != Pass::smooth;
        const size_t first = painter.records.size();
        painter.run(p, 60);
        for (size_t r = first; r < painter.records.size(); ++r) {
          const auto& path = painter.records[r].stroke.path;
          const Point m = path[path.size() / 2];
          const bool out = scene.order.clamped(int(m.x), int(m.y)) == 0;
          onBackground += later && out, under += p.layer == 0 && !out;
        }
        if (!p.under && p.kind == Pass::opaque) kept &= painter.error() < before + 0.002f;
        within &= painter.records.size() - last <= 60;
        last = painter.records.size();
        if (p.name.rfind("masses", 0) == 0) order &= p.layer >= layer, layer = p.layer;
        if (p.kind == Pass::draw || p.wet) continue;
        for (size_t q = 0; q < oil.size(); q += 37) ++looked, lean += small.oil[q] < std::min(0.65f, oil[q]) - 0.12f;
      }
      check(within, "no more strokes than paid for", double(last));
      check(order, "far before near");
      check(lean < 0.01 * looked, "fat over lean, share of leaner places", double(lean) / looked);
      check(onBackground == 0, "no stroke on the background once something stands before it", double(onBackground));
      check(under > 0, "the background runs on under the sitter, strokes", double(under));
      double change = 0;
      for (int y = 0; y < 240; ++y)
        for (int x = 0; x < 200; ++x)
          if (std::hypot(x - 100.f, y - 120.f) > 72) change = std::max(change, double(norm(small.colorAt(small.index(x, y)) - sky[small.index(x, y)])));
      size_t lower = 0, altered = 0;
      for (int y = 0; y < 240; ++y)
        for (int x = 0; x < 200; ++x) {
          const size_t q = small.index(x, y);
          lower += small.relief[q] < height[q];
          bool same = small.relief[q] == height[q];
          for (int i = 0; i < kBands; ++i) same &= small.base[q][i] == base[q][i];
          altered += !same && std::hypot(x - 100.f, y - 120.f) > 72;
        }
      check(!wet, "each coat is dry before the next");
      check(lower == 0, "dry paint is never taken away, pixels", double(lower));
      check(altered == 0, "the background is bit for bit as painted, pixels altered", double(altered));
      check(change < 0.05, "the background stays as first painted", change);
      check(kept, "no layer spoils what is already painted");
      check(painter.error() < 0.5f * start, "the painting approaches the goal", painter.error() / start);
      relief[turn] = small.relief;
    }
    check(relief[0] == relief[1], "the same seed gives the same painting");
  }
  std::printf(failed ? "%d FAILED\n" : "all passed\n", failed);
  return failed != 0;
}
