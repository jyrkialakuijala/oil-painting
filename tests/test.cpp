// Tests of the physics and of the rules of the work. usage: test data/pigments.csv
#include <omp.h>

#include <cstdio>
#include <numeric>

#include "judge.h"
#include "mixing.h"
#include "painter.h"
#include "palette.h"
#include "rng.h"
#include "scales.h"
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
    check(most <= 4, "with at most four pigments", most);
  }
  {  // the order of the work, on a format where all the brushes are used
    Canvas large(1500, 2000, 2e-4f, paints);
    Scene scene{ColorImage(1500, 2000), Plane(1500, 2000), Plane(1500, 2000), Image<uint8_t>(1500, 2000), 3, {}, {}, {}, {}, {}};
    const Painter painter(large, scene, mixer, styleByName("classical"), 1);
    const auto passes = painter.layers("background");
    const char* wanted[] = {"underdrawing", "dead colour, broad", "dead colour, drawing", "masses 0", "scraping", "masses 1", "masses 2", "planes 1",
                            "turns of the form 1", "drawing, small filbert", "drawing, round", "drawing, fine round", "glazes", "accents", "lights"};
    size_t at = 0;
    for (const Pass& p : passes) at += at < std::size(wanted) && p.name == wanted[at];
    check(at == std::size(wanted), "all kinds of work, in the order of the masters", double(at));
  }
  {  // a colour that the palette cannot reach gives a sound recipe and says how far off it is
    const PaintSet zorn = loadPaints(argc > 1 ? argv[1] : "data/pigments.csv", paletteByName("zorn"));
    const Mixer few(zorn);
    const Pile p = few.mix({{0.7f, -0.2f, 0.1f}, 1e-4f, 0.2f, few.allPigments(), flatSpectrum(0.4f)});
    bool sound = std::fabs(p.recipe.total() - 1) < 1e-4f;
    for (float f : p.recipe.v) sound &= f >= 0;
    check(sound && p.error > 0.1f && p.error < 1, "an unreachable green is reported as far off", p.error);
    check(few.transparentPigments() == 0, "no glaze from body colours only");
  }
  Canvas canvas(300, 240, 2e-4f, paints);
  canvas.prepareSupport("linen", true, 3);
  Undo undo;
  auto volume = [&] { return canvas.wetVolume() / (canvas.pixel * canvas.pixel); };
  for (Tool tool : {Tool::flat, Tool::filbert, Tool::round, Tool::soft, Tool::knife, Tool::rigger, Tool::fan}) {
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
  {  // what the hand of each brush leaves: a rigger an unbroken line, bristles furrows, sable few of them, a fan separate lines
    auto sheet = [&](Tool tool, float width, float thickness, uint64_t seed = 1) {
      Canvas c(400, 100, 2e-4f, paints);
      Stroke s;
      s.tool = tool, s.width = width, s.thickness = thickness, s.reach = 800, s.seed = seed, s.recipe[umber] = 0.7f, s.recipe[kMedium] = 0.3f;
      s.path = smoothPath({{30, 50}, {200, 50}, {370, 50}}, 0.5f);
      undo.begin(c.wet.size());
      apply(c, s, undo);
      return c;
    };
    const Canvas line = sheet(Tool::rigger, 2, 4e-5f);
    int gaps = 0, wide = 0;
    for (int x = 40; x < 360; ++x) {
      int n = 0;
      for (int y = 0; y < 100; ++y) n += line.film[line.index(x, y)] > 1e-5f;
      gaps += n == 0, wide = std::max(wide, n);
    }
    check(gaps == 0 && wide <= 4, "a rigger draws one unbroken thin line, widest place, pixels", wide);
    auto furrows = [&](Tool tool) {  // rms depth of the furrows along the stroke, against the mean thickness
      double all = 0;
      for (uint64_t seed = 1; seed <= 6; ++seed) {  // no two brushes have the same tufts
        const Canvas c = sheet(tool, 40, 1e-4f, seed);
        double across[25] = {}, rough = 0, sum = 0;
        for (int x = 150; x < 250; ++x)
          for (int y = 38; y < 63; ++y) across[y - 38] += c.film[c.index(x, y)];
        for (int y = 4; y < 21; ++y) {  // against the mean of 9 pixels: the form of the whole stroke does not count
          double mean = 0;
          for (int d = -4; d <= 4; ++d) mean += across[y + d] / 9;
          rough += (across[y] - mean) * (across[y] - mean), sum += mean;
        }
        all += std::sqrt(rough * 17) / sum / 6;
      }
      return all;
    };
    const double flat = furrows(Tool::flat), round = furrows(Tool::round), fan = furrows(Tool::fan);
    check(flat > 1.15 * round, "bristles leave deeper furrows than sable", flat / round);
    check(fan > 1.3 * flat, "and a fan separate lines", fan / flat);
  }
  {  // smudging: a clean soft brush drawn across the border of two wet colours makes a passage of it
    Canvas c(300, 200, 2e-4f, paints);
    Stroke s;
    s.width = 60, s.thickness = 1e-4f, s.reach = 800;
    for (int side : {0, 1}) {
      s.recipe = Mixture{}, s.recipe[side ? white : umber] = 0.8f, s.recipe[kMedium] = 0.2f;
      s.path = smoothPath({{122.f + 56 * side, 20}, {122.f + 56 * side, 180}}, 0.5f);
      undo.begin(c.wet.size());
      apply(c, s, undo);
    }
    auto step = [&] {  // difference of lightness between the two sides, close to the border
      double sum = 0;
      for (int y = 80; y < 120; ++y)
        for (int d = 6; d < 16; ++d) sum += (c.colorAt(c.index(150 + d, y)).x - c.colorAt(c.index(150 - d, y)).x) / 400;
      return sum;
    };
    const double before = step();
    Stroke t;
    t.tool = Tool::soft, t.clean = true, t.width = 60, t.thickness = 2e-5f, t.reach = 800;
    for (int way : {1, -1, 1}) {
      t.path = smoothPath({{150.f - 45 * way, 100}, {150.f + 45 * way, 100}}, 0.5f);
      undo.begin(c.wet.size());
      apply(c, t, undo);
    }
    check(step() < 0.6 * before, "smudging turns a border of wet colours into a passage", step() / before);
  }
  {  // scraping: dry ridges come down, the support is not cut, and it can be undone
    Canvas c(300, 200, 2e-4f, paints);
    c.prepareSupport("linen", true, 3);
    Stroke s;
    s.width = 60, s.thickness = 1.5e-4f, s.reach = 400, s.recipe[white] = 1;
    s.path = smoothPath({{30, 100}, {270, 100}}, 0.5f);
    undo.begin(c.wet.size());
    apply(c, s, undo);
    c.dry();
    auto rough = [&] {
      double sum = 0, square = 0;
      for (int x = 90; x < 210; ++x)
        for (int y = 85; y < 115; ++y) sum += c.relief[c.index(x, y)], square += double(c.relief[c.index(x, y)]) * c.relief[c.index(x, y)];
      return std::sqrt(square / 3600 - sum * sum / 3600 / 3600);
    };
    const auto relief = c.relief;
    const double before = rough();
    Stroke t = s;
    t.tool = Tool::knife, t.clean = t.scrape = true, t.width = 50, t.thickness = 1e-4f;
    undo.begin(c.wet.size());
    apply(c, t, undo);
    check(rough() < 0.6 * before, "scraping evens dry paint", rough() / before);
    bool cut = false, raised = false;
    for (size_t q = 0; q < relief.size(); ++q) cut |= c.relief[q] < std::min(relief[q], c.support[q]), raised |= c.relief[q] > relief[q];
    check(!cut && !raised, "it neither cuts the support nor raises anything");
    undo.restore(c);
    check(c.relief == relief, "scraping can be undone");
  }
  {  // the palette: folding mixes and keeps every volume; what leaves the tubes is on the board, on brushes or in the rag
    Lump l;
    for (int y = 0; y < Lump::kSide; ++y)
      for (int x = 0; x < Lump::kSide; ++x)
        for (int z = 0; z < Lump::kLayers; ++z) l.at(x, y, z)[x < Lump::kSide / 2 ? 0 : 1] = 1e-4f;
    auto spread = [&] {  // 0.5 when unmixed, 0 when even
      double s = 0;
      for (const Mixture& m : l.part) s += std::fabs(m[0] / m.total() - 0.5);
      return s / l.part.size();
    };
    const Mixture v = l.volumes();
    std::vector<double> after;
    Rng turns(3);
    for (int i = 0; i < 60; ++i) {
      const int from = int(turns.next() % 21) - 5;
      l.fold(i & 1, turns.next() & 1, from, from + 10);
      if (i == 5 || i == 59) after.push_back(spread());
    }
    const Mixture w = l.volumes();
    check(std::fabs(w[0] / v[0] - 1) < 1e-4 && std::fabs(w[1] / v[1] - 1) < 1e-4, "folding keeps the paint", w[0] / v[0] - 1);
    check(after[0] > 0.05 && after[1] < 0.01, "a few folds leave streaks, many mix", after[0]);
    Palette palette(paints, 5);
    Mixture recipe{};
    recipe[white] = 0.6f, recipe[(white + 1) % paints.count()] = 0.25f, recipe[kMedium] = 0.15f;
    const int pile = palette.mix({0.7f, 0, 0}, recipe, 1e-7, 8, false);
    check(palette.find({0.7f, 0.005f, 0}, 0.15f, 0.014f, false) == pile && palette.find({0.6f, 0, 0}, 0.15f, 0.014f, false) < 0, "a pile is found by its colour");
    double streaks = 0, whites = 0;
    for (int i = 0; i < 40; ++i) {
      Palette::Spot spot;
      const auto load = palette.load(pile, 0.01f, 1e-7, 100 + i, spot);
      float lo = 1, hi = 0;
      for (const Mixture& m : load) lo = std::min(lo, m[white]), hi = std::max(hi, m[white]), whites += m[white] / 320;
      streaks += (hi - lo) / 40;
      if (i % 3 == 0) palette.putBack(spot, load, 1e-7);
    }
    check(streaks > 0.01, "a brush picks up streaks", streaks);
    check(std::fabs(whites - 0.6) < 0.05, "and the right paint on the whole", whites);
    for (int i = 0; i < 60; ++i) palette.mix({0.3f, 0, 0.01f * i}, recipe, 1e-7, 8, false);
    double worst = 0;
    const Mixture rest = palette.onBoard();
    for (int c : {white, (white + 1) % paints.count(), kMedium})
      worst = std::max(worst, std::fabs((rest[c] + palette.onBrushes[c] + palette.scrapedOff[c]) / double(palette.fromTubes[c]) - 1));
    check(worst < 2e-3, "no paint is lost or made on the palette", worst);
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
    std::vector<Spectrum> colours[2];
    std::vector<std::pair<int, uint64_t>> strokes[2];
    for (int turn = 0; turn < 2; ++turn) {
      omp_set_num_threads(turn ? 1 : 3);  // neither the seed's work nor its result may depend on the threads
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
      size_t looked = 0, lean = 0, lower = 0, scraped = 0, scrapedSky = 0;
      auto volumeOf = [](const Canvas& c) { return c.wetVolume(); };
      size_t onBackground = 0, under = 0;
      std::vector<Color> sky;
      std::vector<Spectrum> base;
      std::vector<float> height;
      bool order = true;
      std::vector<Pass> passes = painter.layers("background");
      for (size_t next = 0; next < passes.size(); ++next) {
        painter.decide(passes, next, 60 * (passes.size() - next));
        const Pass& p = passes[next];
        if (volumeOf(small) == 0) oil = small.oil;
        const float before = painter.error();
        const bool later = p.layer > 0 || (p.layer < 0 && p.kind != Pass::value && p.kind != Pass::draw);
        if (later && sky.empty())
          for (size_t q = 0; q < small.wet.size(); ++q) sky.push_back(small.colorAt(q));
        if (later && base.empty()) base = small.base, height = small.relief;
        wet |= volumeOf(small) > 0 && p.kind != Pass::smooth;
        const size_t first = painter.records.size();
        const auto heightBefore = small.relief;
        painter.run(p, 60);
        for (size_t q = 0; q < heightBefore.size(); ++q)
          if (small.relief[q] < heightBefore[q]) ++(p.kind != Pass::scrape ? lower : scene.order.d[q] == 0 ? scrapedSky : scraped);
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
        for (size_t q = 0; q < oil.size(); q += 37) ++looked, lean += p.kind != Pass::light && small.oil[q] < oil[q] - 0.12f;  // 0.12: a stroke has one share of oil for all the places it crosses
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
      size_t altered = 0;
      for (int y = 0; y < 240; ++y)
        for (int x = 0; x < 200; ++x) {
          const size_t q = small.index(x, y);
          bool same = small.relief[q] == height[q];
          for (int i = 0; i < kBands; ++i) same &= small.base[q][i] == base[q][i];
          altered += !same && std::hypot(x - 100.f, y - 120.f) > 72;
        }
      check(!wet, "each coat is dry before the next");
      check(lower == 0, "no brush takes dry paint away, pixels", double(lower));
      check(scraped > 0 && scrapedSky == 0, "the knife scrapes under the sitter only, pixels of sky", double(scrapedSky));
      check(altered == 0, "the background is bit for bit as painted, pixels altered", double(altered));
      check(change < 0.05, "the background stays as first painted", change);
      check(kept, "no layer spoils what is already painted");
      check(painter.error() < 0.5f * start, "the painting approaches the goal", painter.error() / start);
      relief[turn] = small.relief, colours[turn] = small.base;
      for (const Record& r : painter.records) strokes[turn].push_back({r.pass, r.stroke.seed});
    }
    bool same = relief[0] == relief[1] && strokes[0] == strokes[1];
    for (size_t q = 0; q < colours[0].size(); ++q)
      for (int i = 0; i < kBands; ++i) same &= colours[0][q][i] == colours[1][q][i];
    check(same, "the same seed gives the same relief, colours and strokes with 1 and 3 threads");
  }
  {  // a hair and a glint before the finished background: painted on top of it, and nothing else there is touched
    const int w = 200, h = 240;
    ColorImage photo(w, h, Color{0.75f, 0.8f, 0.85f}), masks(w, h, Color{0.06f, 0, 0}), over = photo;
    Plane cover(w, h);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        if (std::hypot(x - 100.f, y - 140.f) < 50) photo.at(x, y) = {0.5f, 0.35f, 0.25f}, masks.at(x, y) = {0.6f, 1, 1 / 255.f};
        const bool hair = std::abs(x - 100) < 2 && y > 40 && y < 92, glint = std::abs(x - 160) < 3 && std::abs(y - 110) < 3;
        if (hair) over.at(x, y) = photo.at(x, y) = {0.15f, 0.1f, 0.08f}, cover.at(x, y) = 1;
        if (glint) over.at(x, y) = photo.at(x, y) = {1, 1, 1}, cover.at(x, y) = 1;
      }
    const Style style = styleByName("classical");
    Canvas small(w, h, 1e-3f, paints);
    small.prepareSupport("linen", true, 1);
    const Scene scene = lookAt(photo, masks, paints, 0.6f, style, Plane(), over, cover);
    check(norm(scene.target.at(100, 60) - scene.target.at(60, 60)) < 0.02, "the background is planned without the hair", norm(scene.target.at(100, 60) - scene.target.at(60, 60)));
    Painter painter(small, scene, mixer, style, 4);
    std::vector<Spectrum> before;
    size_t made = 0;
    for (const Pass& p : painter.layers("background")) {
      if (p.over && before.empty()) before = small.base;
      const size_t had = painter.records.size();
      painter.run(p, 80);
      if (p.over) made += painter.records.size() - had;
      if (p.kind == Pass::light) break;
    }
    check(!before.empty() && made > 0, "it is painted in strokes of its own", double(made));
    double left = 0, touched = 0;
    for (int y = 48; y < 84; ++y) left += norm(small.colorAt(small.index(100, y)) - scene.over.at(100, y)) / 36;
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const bool close = (std::abs(x - 100) < 8 && y > 32 && y < 98) || (std::abs(x - 160) < 9 && std::abs(y - 110) < 9);
        if (scene.order.at(x, y) || close || before.empty()) continue;
        for (int i = 0; i < kBands; ++i) touched = std::max(touched, std::fabs(double(small.base[small.index(x, y)][i] - before[small.index(x, y)][i])));
      }
    check(left < 0.12, "the hair has its colour, mean error", left);
    check(norm(small.colorAt(small.index(160, 110)) - scene.over.at(160, 110)) < 0.08, "and so has the glint", norm(small.colorAt(small.index(160, 110)) - scene.over.at(160, 110)));
    check(touched == 0, "the background beside them stays as it was", touched);
  }
  {  // a stroke thought out beforehand (a hair from the head to its tip): made once, whole, in its own colour
    const int w = 200, h = 240;
    ColorImage photo(w, h, Color{0.75f, 0.8f, 0.85f}), masks(w, h, Color{0.06f, 0, 0});
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        if (std::hypot(x - 100.f, y - 140.f) < 50) photo.at(x, y) = {0.5f, 0.35f, 0.25f}, masks.at(x, y) = {0.6f, 1, 1 / 255.f};
    DrawnStroke hair;
    hair.group = kLooseHair, hair.width = 2, hair.colour = {0.2f, 0.14f, 0.1f};
    for (int i = 0; i <= 90; ++i) hair.path.push_back({70 - 0.5f * i, 110 - 0.004f * i * i + i});
    const Style style = styleByName("classical");
    Canvas small(w, h, 1e-3f, paints);
    small.prepareSupport("linen", true, 1);
    const Scene scene = lookAt(photo, masks, paints, 0.6f, style, Plane(), photo, Plane(w, h), Plane(w, h), {hair});
    Painter painter(small, scene, mixer, style, 4);
    size_t made = 0;
    int gaps = 0, seen = 0;
    for (const Pass& p : painter.layers("background")) {
      std::vector<float> before;
      for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) before.push_back(small.colorAt(small.index(x, y)).x);
      const size_t had = painter.records.size();
      painter.run(p, 80);
      if (p.drawn == kLooseHair) {
        made = painter.records.size() - had;
        for (const Point& q : hair.path) {
          if (std::hypot(q.x - 100, q.y - 140) < 53) continue;
          float most = 0;
          for (int d = -2; d <= 2; ++d) {
            const int x = int(q.x + 0.5f) + d, y = int(q.y + 0.5f);
            most = std::max(most, before[size_t(y) * w + x] - small.colorAt(small.index(x, y)).x);
          }
          gaps += most < 0.04f, ++seen;
        }
      }
      if (p.kind == Pass::light) break;
    }
    check(made == 1, "a drawn hair is one stroke", double(made));
    check(seen > 40 && gaps <= 3, "without gaps from the head to its tip, points without paint", gaps);
  }
  {  // the knife on a slope: ridges come off, the slope stays; with paint it fills a crack up to the surface
    Canvas c(200, 200, 2e-4f, paints);
    c.prepareSupport("board", true, 3);
    auto plane = [](int x) { return 1e-3f + 0.15f * 2e-4f * x; };
    for (int y = 0; y < 200; ++y)
      for (int x = 0; x < 200; ++x) c.relief[c.index(x, y)] = plane(x) + (y % 12 < 2 ? 6e-5f : 0.f);
    const std::vector<float> before = c.relief;
    Stroke s;
    s.tool = Tool::knife, s.clean = s.scrape = true, s.width = 40, s.thickness = 1e-4f, s.path = smoothPath({{100, 20}, {100, 180}}, 0.5f);
    undo.begin(c.wet.size()), apply(c, s, undo);
    double ridge = 0, side = 0;
    for (int y = 60; y < 144; ++y)
      for (int x = 92; x < 108; ++x) {
        const double gone = before[c.index(x, y)] - c.relief[c.index(x, y)];
        (y % 12 < 2 ? ridge : side) += gone / (16 * (y % 12 < 2 ? 14 : 70));
      }
    check(ridge > 2e-5 && side < 0.2 * ridge, "a tilted blade takes the ridges and leaves the slope, m of the ridge", ridge);
    c.relief = before;
    for (int y = 0; y < 200; ++y)
      for (int x = 0; x < 200; ++x) c.relief[c.index(x, y)] = plane(x) - (x >= 98 && x < 102 ? 3e-4f : 0.f);
    s.clean = s.scrape = false, s.thickness = 6e-5f, s.reach = 1000,  // more paint than the crack takes
    s.recipe[white] = 0.9f, s.recipe[kMedium] = 0.1f;
    undo.begin(c.wet.size());
    const double given = apply(c, s, undo), got = c.wetVolume() / (double(c.pixel) * c.pixel);
    double left = 0;
    for (int y = 80; y < 120; ++y)
      for (int x = 98; x < 102; ++x) left += (plane(x) - c.relief[c.index(x, y)] - c.film[c.index(x, y)]) / 160;
    check(left < 1e-4, "paint from the knife goes down into a crack of 3e-4 m, m left", left);
    check(std::fabs(given - got) < 2e-3 * got, "and none is lost", (given - got) / got);
  }
  {  // paint built up on purpose: a nose on a face stands as high as wanted; in one corner the linen stays in view
    const int w = 240, h = 300;
    ColorImage photo(w, h), masks(w, h);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const bool in = std::hypot((x - 120) / 70.f, (y - 160) / 100.f) < 1;
        photo.at(x, y) = in ? Color{0.8f, 0.62f, 0.5f} : Color{0.45f, 0.5f, 0.55f};
        masks.at(x, y) = {in ? 0.6f : 0.06f, in ? 1.f : 0.f, in ? 1 / 255.f : 0.f};
      }
    const Style style = styleByName("classical");
    Scene scene = lookAt(photo, masks, paints, 0.f, style);
    auto rise = [](int x, int y) { return 8e-4f * std::exp(-0.5f * (std::pow((x - 120) / 14.f, 2.f) + std::pow((y - 160) / 30.f, 2.f))); };
    scene.form = scene.weave = Plane(w, h);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) scene.form.at(x, y) = rise(x, y), scene.weave.at(x, y) = std::hypot(x, y) < 70;
    auto work = [&](Canvas& c, const Scene& scene, uint64_t seed) {
      c.prepareSupport("linen", true, 7);
      Painter painter(c, scene, mixer, style, seed);
      painter.tone({{"Raw Umber", 1.f}}, 1.6e-5f, 0.6f);
      for (const Pass& p : painter.layers("background")) painter.run(p, p.kind == Pass::build ? 200 : 60);
      c.dry();
    };
    std::vector<Canvas> all(3, Canvas(w, h, 2e-4f, paints));  // one painting alone says little about the corner: from 0.02 to 0.08 by the seed
    Canvas &built = all[0], plain(w, h, 2e-4f, paints);
    Scene without = scene;
    without.form = without.weave = Plane();
    for (size_t i = 0; i < all.size(); ++i) work(all[i], scene, 4 + i);
    work(plain, without, 4);
    auto mean = [&](const Canvas& c, int x0, int y0, int x1, int y1) {
      double s = 0;
      for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x) s += c.relief[c.index(x, y)] / double((x1 - x0) * (y1 - y0));
      return s;
    };
    const double nose = mean(built, 116, 150, 124, 170) - mean(built, 70, 150, 80, 170), flat = mean(plain, 116, 150, 124, 170) - mean(plain, 70, 150, 80, 170);
    check(nose - flat > 6e-4 && nose - flat < 1e-3, "the nose stands higher than without a wanted form by the wanted 8e-4 m or nearly", nose - flat);
    // How much of the pattern of the threads is left in the surface: the slope of a line through (support, relief).
    auto threads = [&](const Canvas& c, int x0, int y0) {
      double a = 0, b = 0;
      for (int y = y0; y < y0 + 36; ++y)
        for (int x = x0; x < x0 + 36; ++x) {
          auto fine = [&](const std::vector<float>& v) {
            return 4 * v[c.index(x, y)] - v[c.index(x - 1, y)] - v[c.index(x + 1, y)] - v[c.index(x, y - 1)] - v[c.index(x, y + 1)];
          };
          a += double(fine(c.support)) * fine(c.relief), b += double(fine(c.support)) * fine(c.support);
        }
      return a / b;
    };
    double corner = 0, covered = threads(plain, 6, 6) / 10;
    for (const Canvas& c : all) {
      corner += threads(c, 6, 6) / 3;
      for (const auto& [x, y] : {std::pair{w - 42, 6}, std::pair{6, h - 42}, std::pair{w - 42, h - 42}}) covered += threads(c, x, y) / 10;
    }
    // The toned ground alone, a fluid wash that runs into the hollows, leaves 0.29.
    check(corner > 1.4 * covered && corner > 0.025, "the weave shows in the thin corner, share of its relief, mean of three paintings", corner);
    std::printf("      (%.2f where the paint is as thick as elsewhere)\n", covered);
  }
  {  // goals by scale: a thin dark line (a spectacle frame) on skin, beside a large dark form
    const int w = 200, h = 160;
    const Color skin{0.75f, 0.03f, 0.05f}, dark{0.2f, 0, 0}, sky{0.5f, 0, -0.1f};
    ColorImage in(w, h, skin), clean(w, h, skin);
    Image<uint8_t> group(w, h, 1);
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        if (x >= 140) in.at(x, y) = clean.at(x, y) = dark;
        if (y < 30) in.at(x, y) = clean.at(x, y) = sky, group.at(x, y) = 0;
        if (y >= 30 && x >= 60 && x < 63) in.at(x, y) = dark;
      }
    for (float d : {13.f, 60.f}) {  // the second one is worked out on fewer points
      const ColorImage m = medianWithin(in, group, group, d);
      double line = 0, leak = 0, edge = 0;
      for (int y = 30; y < 130; ++y) {
        for (int x = 50; x < 73; ++x) line = std::max(line, double(norm(m.at(x, y) - skin)));
        leak = std::max(leak, double(norm(m.at(20, y) - skin)));
        edge = std::max(edge, double(norm(m.at(135, y) - skin) + norm(m.at(146, y) - dark)));
      }
      check(line < 0.01, "a thin line leaves no trace in the goal of a broad brush, nor beside it", line);
      check(leak < 0.01, "nothing leaks from the background into the sitter", leak);
      if (d < 20) check(edge < 0.02, "the edge of a large form stays sharp", edge);
    }
    const std::vector<Brush> brushes{{20, 5}, {8, 7}, {2, 10}};
    const std::vector<ColorImage> state{ColorImage(w, h, {0.6f, 0, 0}), clean, clean, in};
    const Image<uint16_t> all(w / ScalePlan::kCell, h / ScalePlan::kCell, 7);
    const Plane weight(w, h, 1);
    auto works = [](const ScalePlan& p, int x, int y) { return int(p.brushes.at(x / ScalePlan::kCell, y / ScalePlan::kCell)); };
    const ScalePlan rich = decideScales(in, state, brushes, all, weight, 1000);
    check(works(rich, 61, 90) == 5 && works(rich, 20, 90) == 1, "a line on skin: the broad brush, then at once the finest; plain skin: the broad one only", works(rich, 61, 90));
    const double sum = rich.strokes[0] + rich.strokes[1] + rich.strokes[2];
    const ScalePlan poor = decideScales(in, state, brushes, all, weight, 0.3 * sum);
    check(poor.strokes[0] + poor.strokes[1] + poor.strokes[2] <= 0.3 * sum, "a plan keeps to what is paid", (poor.strokes[0] + poor.strokes[1] + poor.strokes[2]) / sum);
    const ScalePlan none = decideScales(in, state, brushes, Image<uint16_t>(all.w, all.h, 2), weight, 1000);
    check(none.strokes[0] == 0 && none.strokes[2] == 0 && none.strokes[1] > 0, "only brushes that are offered are used");
  }
  std::printf(failed ? "%d FAILED\n" : "all passed\n", failed);
  return failed != 0;
}
