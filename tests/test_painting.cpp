// Tests of whole paintings and of what the physics leaves on them: layers, marks, bookkeeping, recordings, other grids.
// usage: test_painting data/pigments.csv
#include <omp.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>

#include "judge.h"
#include "painter.h"
#include "recording.h"
#include "rng.h"
#include "saving.h"

extern "C" uint8_t* replayInput(int);
extern "C" int replayOpen(int, const float*);
extern "C" int replayAdvance(int);
extern "C" int replayAt();
const Canvas* replayCanvas();

static int failed = 0;
static void check(bool ok, const char* what, double value = 0) {
  std::printf("%s  %s (%.4g)\n", ok ? "ok  " : "FAIL", what, value);
  std::fflush(stdout);
  failed += !ok;
}

static void noiseAndBlur() {
  const Plane n = pinkNoise(160, 120, 80, 3);
  double m = 0, s = 0;
  for (float f : n.d) m += f / n.d.size(), s += double(f) * f / n.d.size();
  check(std::fabs(m) < 1e-4 && std::fabs(s - 1) < 1e-3, "pink noise over a plane: mean 0, variance 1", s);
  s = 0;
  for (uint64_t seed = 0; seed < 400; ++seed)
    for (float f : pinkNoise(64, 64, seed)) s += double(f) * f / (400 * 64);
  check(std::fabs(s - 1) < 0.12, "along a line: variance 1 over many seeds", s);
  Plane point(101, 101);
  point.at(50, 50) = 1;
  const Plane b = blur(point, 6);
  double sum = 0, xx = 0;
  for (int y = 0; y < 101; ++y)
    for (int x = 0; x < 101; ++x) sum += b.at(x, y), xx += double(b.at(x, y)) * (x - 50) * (x - 50);
  check(std::fabs(sum - 1) < 1e-3 && std::fabs(xx / sum / 36 - 1) < 0.1, "a blurred point has the variance sigma^2", xx / sum / 36);
}

static void judgeByScale() {
  const Judge judge;
  // The same picture, eight times larger, under a brush eight times wider: the judge has to say the same.
  double pass[2], bad[2];
  for (int k : {0, 1}) {
    const int z = k ? 8 : 1, n = 200 * z;
    ColorImage goal(n, n), shifted(n, n), across(n, n);
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        auto wave = [&](float t) { return 0.6f + 0.08f * std::sin(t * 0.9f / z); };
        goal.at(x, y) = {wave(float(x)), 0, 0}, shifted.at(x, y) = {wave(x + 3.5f * z), 0, 0}, across.at(x, y) = {wave(float(y)), 0, 0};
      }
    auto cost = [&](const ColorImage& seen, float texture) {
      Judge::View v;
      judge.look(v, {texture, 1, 1}, goal, seen, 80 * z, 80 * z, 120 * z, 120 * z);
      return v.costBefore;
    };
    pass[k] = cost(shifted, 1) / cost(shifted, 0), bad[k] = cost(across, 1) / cost(shifted, 1);
  }
  check(pass[1] < 0.1 && bad[1] > 5, "under a brush eight times wider streaks still pass as texture, but not crosswise", bad[1] / bad[0]);
  // On an even goal nothing masks: the cost goes with the cube of the amplitude.
  const ColorImage flat(200, 200, Color{0.6f, 0, 0});
  auto wave = [&](float a) {
    ColorImage seen(200, 200);
    for (int y = 0; y < 200; ++y)
      for (int x = 0; x < 200; ++x) seen.at(x, y) = {0.6f + a * std::sin(0.9f * x), 0, 0};
    Judge::View v;
    judge.look(v, {0, 1, 1}, flat, seen, 80, 80, 120, 120);
    return v.costBefore;
  };
  check(std::fabs(wave(0.04f) / wave(0.02f) / 8 - 1) < 0.02, "twice the error costs eight times as much", wave(0.04f) / wave(0.02f));
}

static void filmsOnTheCanvas(const PaintSet& paints) {
  const int white = paints.find("Titanium White"), umber = paints.find("Burnt Umber");
  // Paint heaped up on one half runs until its slope is the one that such paint holds.
  for (const bool fat : {false, true}) {
    Canvas c(120, 40, 2e-4f, paints);
    const float medium = fat ? kFluidMedium : 0.1f;
    for (int y = 0; y < c.h; ++y)
      for (int x = 0; x < c.w; ++x) {
        const float f = x < 60 ? 3e-4f : 2e-5f;
        const size_t q = c.index(x, y);
        c.wet[q][white] = f * (1 - medium), c.wet[q][kMedium] = f * medium, c.film[q] = f;
      }
    c.settle(3000);
    float steepest = 0;
    for (int x = 20; x < 100; ++x) steepest = std::max(steepest, (c.film[c.index(x, 20)] - c.film[c.index(x + 1, 20)]) / c.pixel);
    const float hold = fat ? kYieldFat : kYieldLean;
    check(steepest < 1.25f * hold && steepest > 0.6f * hold, fat ? "fluid paint holds hardly any slope" : "stiff paint holds a slope", steepest);
  }
  auto coat = [&](Canvas& c, float f, float medium, bool wash) {
    const float before = c.relief[0];
    for (size_t q = 0; q < c.film.size(); ++q) c.wet[q] = Mixture{}, c.wet[q][white] = f * (1 - medium), c.wet[q][kMedium] = f * medium, c.film[q] = f;
    c.dry(wash);
    return (c.relief[0] - before) / f;
  };
  Canvas primed(20, 20, 2e-4f, paints), raw(20, 20, 2e-4f, paints);
  primed.prepareSupport("linen", true, 1), raw.prepareSupport("linen", false, 1);
  const float kept = coat(primed, 5e-5f, 0.5f, false);
  check(std::fabs(kept - 1) < 1e-2, "paint in oil keeps its volume when it dries", kept);
  const float washed = coat(primed, 5e-5f, 0.6f, true);
  check(std::fabs(washed - (1 - kWashLoss * 0.6f)) < 1e-2 && primed.oil[0] == kWashOil, "a wash loses its solvent and stays lean", washed);
  coat(raw, 5e-5f, 0.4f, false);
  const float first = raw.oil[0];
  for (int i = 0; i < 4; ++i) coat(raw, 5e-5f, 0.4f, false);
  Canvas other(20, 20, 2e-4f, paints);
  other.prepareSupport("linen", true, 1), coat(other, 5e-5f, 0.4f, false);
  check(first < 0.6f * other.oil[0] && raw.oil[0] > 0.6f, "the first paint sinks into raw cloth and goes matte, the fifth does not", first);
  // How well white covers: the scale of all scattering (kWhiteScattering) is pinned here by the contrast over black and white.
  Mixture m{};
  m[white] = 8e-5f * 0.85f, m[kMedium] = 8e-5f * 0.15f;
  const Spectrum black = flatSpectrum(0.02f), light = flatSpectrum(0.9f);
  Spectrum a, b;
  filmReflectance(paints, m.v, black.v, a.v), filmReflectance(paints, m.v, light.v, b.v);
  check(a[8] / b[8] > 0.88 && a[8] / b[8] < 0.97, "a body coat of white, 8e-5 m, covers nearly but not quite: contrast ratio", a[8] / b[8]);
  // Marks survive on the canvas: a brush loaded with two tones leaves streaks of colour also after settling and drying.
  double scatter[2];
  for (const bool two : {false, true}) {
    Canvas c(400, 120, 2e-4f, paints);
    Stroke s;
    s.width = 50, s.thickness = 1e-4f, s.reach = 800, s.path = smoothPath({{30, 60}, {200, 60}, {370, 60}}, 0.5f);
    s.recipe[white] = two ? 0.8f : 0.6f, s.recipe[umber] = two ? 0.f : 0.2f, s.recipe[kMedium] = 0.2f;
    if (two) s.streaked = true, s.second[umber] = 0.8f, s.second[kMedium] = 0.2f;
    Undo undo;
    undo.begin(c.wet.size()), apply(c, s, undo), c.level(2), c.dry();
    double all = 0, square = 0;
    for (int y = 45; y < 75; ++y) {
      double line = 0;
      for (int x = 150; x < 250; ++x) line += c.colorAt(c.index(x, y)).x / 100;
      all += line / 30, square += line * line / 30;
    }
    scatter[two] = std::sqrt(std::max(0., square - all * all));
  }
  check(scatter[1] > 0.03 && scatter[1] > 3 * scatter[0], "streaks of two tones are still there when the paint is dry, scatter of lightness", scatter[1]);
}

static void palette(const PaintSet& paints) {
  Palette p(paints, 5);
  Mixture recipe{};
  recipe[0] = 0.85f, recipe[kMedium] = 0.15f;
  std::vector<int> column;  // one column of the board holds kRows piles of nearly one lightness
  for (int i = 0; i < Palette::kRows; ++i) column.push_back(p.mix({0.5f, 0, 0.02f * i}, recipe, 1e-8, 4, false));
  Palette::Spot first, second;
  const auto paint = p.load(column[0], 0.01f, 1e-8, 1, first);  // now the second pile is the one unused for longest
  const auto other = p.load(column[1], 0.01f, 1e-8, 2, second);
  p.load(column[0], 0.01f, 1e-8, 3, first);
  for (int i = 2; i < Palette::kRows; ++i) {
    Palette::Spot s;
    p.load(column[size_t(i)], 0.01f, 1e-8, 4, s);
  }
  const int slot = p.mix({0.5f, 0, 0.5f}, recipe, 1e-8, 4, false);
  check(slot == column[1], "the pile unused for longest makes room", slot);
  const double rag = p.scrapedOff[0], brushes = p.onBrushes[0];
  double back = 0;
  for (const Mixture& m : other) back += m[0] * 1e-8 / kLoadSamples;
  p.putBack(second, other, 1e-8);
  check(std::fabs((p.scrapedOff[0] - rag) / back - 1) < 0.01 && p.onBrushes[0] < brushes, "paint whose pile is gone ends in the rag", p.scrapedOff[0] - rag);
  const double now = p.scrapedOff[0];
  p.putBack(first, paint, 1e-8);
  check(p.scrapedOff[0] == now, "and else on its pile");
}

struct Sitter {
  ColorImage photo, masks;
  float scale;
  bool eye(float x, float y) const { return std::hypot((std::fabs(x - 0.5f) - 0.12f) / 0.05f, (y - 0.42f) / 0.03f) < 1; }
  bool in(float x, float y) const { return std::hypot((x - 0.5f) / 0.30f, (y - 0.5f) / 0.33f) < 1; }
};
static Sitter sitter(int w, int h) {  // a lit face with two eyes, each with a catchlight; x and y from 0 to 1
  Sitter s{ColorImage(w, h), ColorImage(w, h), float(w)};
  for (int j = 0; j < h; ++j)
    for (int i = 0; i < w; ++i) {
      const float x = (i + 0.5f) / w, y = (j + 0.5f) / h;
      const bool in = s.in(x, y);
      const float light = 0.45f + 0.55f * std::exp(-0.5f * (std::pow((x - 0.38f) / 0.14f, 2.f) + std::pow((y - 0.36f) / 0.16f, 2.f)));
      Color c = in ? Color{0.90f, 0.68f, 0.52f} * light : Color{0.28f, 0.26f, 0.24f};
      const float dx = (std::fabs(x - 0.5f) - 0.12f) * w, dy = (y - 0.42f) * h;
      if (in && std::hypot(dx, dy) < 0.022f * w) c = {0.16f, 0.12f, 0.10f};
      if (in && std::hypot(dx + 0.006f * w, dy + 0.006f * w) < 0.006f * w) c = {1, 1, 1};
      s.photo.at(i, j) = c;
      s.masks.at(i, j) = {!in ? 0.06f : s.eye(x, y) ? 1.f : 0.6f, in ? 1.f : 0.f, in ? 1 / 255.f : 0.f};
    }
  return s;
}

static void wholePainting(const std::string& pigments) {
  const int w = 750, h = 900;
  const Style style = styleByName("rembrandt");
  const PaintSet paints = loadPaints(pigments, paletteByName(style.palette));
  const Mixer mixer(paints, style.tubes);
  const Sitter it = sitter(w, h);
  Canvas canvas(w, h, 0.4f / h, paints);
  canvas.prepareSupport("linen", true, 109);
  const Scene scene = lookAt(it.photo, it.masks, paints, 0.6f, style);
  Painter painter(canvas, scene, mixer, style, 9);
  painter.tone({{"Raw Umber", 0.6f}, {"Burnt Sienna", 0.6f}, {"Yellow Ochre", 0.3f}, {"Lead White", 0.05f}}, style.groundThickness, 0.6f);
  std::vector<Pass> passes = painter.layers("background");
  const size_t ground = painter.records.size();
  size_t lowered = 0, lean = 0, looked = 0, wrongTube = 0, accents = 0, lights = 0, altered = 0, dead = 0;
  double glazeBody = 0, lightBody = 0, eyes = 0, cheek = 0, eyeArea = 0, cheekArea = 0;
  std::vector<float> sky, oil = canvas.oil;
  std::vector<Spectrum> skyColour;
  for (size_t next = 0; next < passes.size(); ++next) {
    const size_t quota = 100;
    painter.decide(passes, next, quota * (passes.size() - next));
    const Pass& p = passes[next];
    if (sky.empty() && p.layer > 0) sky = canvas.relief, skyColour = canvas.base;
    if (canvas.wetVolume() == 0) oil = canvas.oil;
    const std::vector<float> before = canvas.relief;
    const size_t first = painter.records.size();
    painter.run(p, quota);
    const size_t made = painter.records.size() - first;
    if (p.kind != Pass::scrape)
      for (size_t q = 0; q < before.size(); ++q) lowered += canvas.relief[q] < before[q];
    if (!p.wet && p.kind != Pass::light && p.kind != Pass::build && p.kind != Pass::scrape)
      for (size_t q = 0; q < oil.size(); q += 13) ++looked, lean += canvas.oil[q] < oil[q] - 0.12f;
    if (p.name == "accents") accents = made;
    double body = 0;
    for (size_t r = first; r < painter.records.size(); ++r) {
      const Stroke& s = painter.records[r].stroke;
      if (p.kind == Pass::value) {
        ++dead;
        for (int c = 0; c < paints.count(); ++c) {
          const std::string& n = paints.names[size_t(c)];
          wrongTube += s.recipe[c] > 0 && n != "Burnt Umber" && n != "Raw Umber" && n != "Yellow Ochre" && n != "Lead White" && n != "Bone Black";
        }
      }
      const Point m = s.path[s.path.size() / 2];
      const size_t q = canvas.index(std::clamp(int(m.x), 0, w - 1), std::clamp(int(m.y), 0, h - 1));
      if (p.kind == Pass::light) body += (canvas.relief[q] - before[q]) / made;
      if (p.kind == Pass::opaque && p.width < 1.5e-3f) (it.eye(m.x / w, m.y / h) ? eyes : cheek) += it.in(m.x / w, m.y / h);
    }
    if (p.kind == Pass::light) lights = made, lightBody = body;
    if (p.kind == Pass::glaze) glazeBody = 1.5 * p.thickness;
  }
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const float u = (x + 0.5f) / w, v = (y + 0.5f) / h;
      if (it.in(u, v)) (it.eye(u, v) ? eyeArea : cheekArea) += 1;
      if (std::hypot((u - 0.5f) / 0.34f, (v - 0.5f) / 0.37f) < 1) continue;
      const size_t q = canvas.index(x, y);
      altered += canvas.relief[q] != sky[q] || canvas.base[q][8] != skyColour[q][8];
    }
  check(dead > 0 && wrongTube == 0, "the dead colour is in umber, ochre, white and black only, strokes in another tube", double(wrongTube));
  check(accents > 0 && lights > 0, "accents and thick lights are set, lights", double(lights));
  check(lowered == 0, "no brush takes dry paint away, up to the last layer, pixels", double(lowered));
  check(lean < 0.01 * looked, "fat over lean up to the accents, share of leaner places", double(lean) / looked);
  check(altered == 0, "the background is as painted up to the last layer, pixels altered", double(altered));
  check(lightBody > 2 * glazeBody && lightBody > 5e-5, "the lights stand up, m under the middle of a stroke", lightBody);
  const double share = eyes / std::max(1., eyes + cheek), area = eyeArea / (eyeArea + cheekArea);
  std::printf("      (%.0f strokes of the finest brushes on the sitter; the eyes are %.3f of its area)\n", eyes + cheek, area);
  check(eyes + cheek > 20 && share > 5 * area, "the finest brushes work at the eyes: their share of the strokes", share);
  // The books: what lies on the canvas came from the palette or the dipper, and some paint always stays in the brush.
  double least = 1, all[2] = {};
  for (int c = 0; c < kComponents; ++c) {
    const double taken = painter.palette().onBrushes[c] + (c == kMedium ? painter.fromDipper : 0), laid = painter.onCanvas[size_t(c)];
    all[0] += taken, all[1] += laid;
    if (taken > 1e-10) least = std::min(least, (taken - laid) / taken);
  }
  check(least > 0 && all[1] > 0.02 * all[0], "no tube gives less than the canvas got from it; share of the paint that stayed on the canvas", all[1] / all[0]);

  // The recording, replayed by the engine of the viewer, makes the same painting.
  const std::string file = std::filesystem::temp_directory_path() / ("test_painting_" + std::to_string(::getpid()) + ".bin");
  saveRecording(file, painter, canvas, passes, "linen", true, 9);
  std::ifstream in(file, std::ios::binary);
  const std::vector<char> bytes(std::istreambuf_iterator<char>(in), {});
  in.close(), std::filesystem::remove(file);
  const std::vector<float> optics(16 * 9 + 1, 0.f);
  std::copy(bytes.begin(), bytes.begin() + bytes.size() / 2, replayInput(int(bytes.size() / 2)));
  check(replayOpen(1, optics.data()) == -1, "half a recording is refused");
  std::copy(bytes.begin(), bytes.end(), replayInput(int(bytes.size())));
  const int strokes = replayOpen(1, optics.data());
  check(strokes == int(painter.records.size()) && ground > 0, "the recording holds all strokes", strokes);
  if (strokes < 0) return;
  while (replayAdvance(1 << 30)) {}
  const Canvas& c = *replayCanvas();
  double colour = 0, height = 0, spread = 0, mean = 0, gloss = 0;
  const double n = double(canvas.relief.size());
  for (float z : canvas.relief) mean += z / n;
  for (size_t q = 0; q < canvas.relief.size(); ++q) {
    for (int b = 0; b < kBands; ++b) colour += std::pow(c.base[q][b] - canvas.base[q][b], 2) / (n * kBands);
    height += std::pow(c.relief[q] - canvas.relief[q], 2) / n, spread += std::pow(canvas.relief[q] - mean, 2) / n, gloss += std::pow(c.oil[q] - canvas.oil[q], 2) / n;
  }
  check(std::sqrt(colour) < 0.02, "the replay has the colours of the painting, rms of the reflectance", std::sqrt(colour));
  check(std::sqrt(height / spread) < 0.25, "and its relief, rms against the spread", std::sqrt(height / spread));
  check(std::sqrt(gloss) < 0.05, "and its oil, rms", std::sqrt(gloss));
}

static void otherGrid(const std::string& pigments) {
  // The same canvas on a grid twice as fine: the brushes that both can show must come to nearly the same picture.
  const Style style = styleByName("classical");
  const PaintSet paints = loadPaints(pigments, paletteByName(style.palette));
  const Mixer mixer(paints);
  double error[2], strokes[2];
  ColorImage small[2];
  std::vector<std::string> common;
  for (int k : {0, 1}) {
    const int z = k + 1, w = 240 * z, h = 288 * z;
    const Sitter it = sitter(w, h);
    Canvas canvas(w, h, 0.4f / h, paints);
    canvas.prepareSupport("linen", true, 1);
    const Scene scene = lookAt(it.photo, it.masks, paints, 0.5f, style);
    Painter painter(canvas, scene, mixer, style, 3);
    const float start = painter.error();
    for (const Pass& p : painter.layers("background")) {
      if (k == 0) common.push_back(p.name);
      else if (std::find(common.begin(), common.end(), p.name) == common.end()) continue;
      painter.run(p, 80);
    }
    canvas.dry();
    error[k] = painter.error() / start, strokes[k] = double(painter.records.size());
    small[k] = ColorImage(24, 28);
    for (int y = 0; y < 28 * 10 * z; ++y)
      for (int x = 0; x < w; ++x) small[k].at(x / (10 * z), y / (10 * z)) = small[k].at(x / (10 * z), y / (10 * z)) + canvas.colorAt(canvas.index(x, y)) * (1.f / (100 * z * z));
  }
  double off = 0;
  for (size_t i = 0; i < small[0].d.size(); ++i) off += std::pow(double(norm(small[0].d[i] - small[1].d[i])), 3) / small[0].d.size();
  check(std::fabs(error[1] / error[0] - 1) < 0.3, "on a grid twice as fine the error that stays is about the same, ratio", error[1] / error[0]);
  check(std::fabs(strokes[1] / strokes[0] - 1) < 0.25, "and so is the number of strokes, ratio", strokes[1] / strokes[0]);
  check(std::cbrt(off) < 0.06, "and the colours of places of 0.014 m, 3-norm in Oklab", std::cbrt(off));
}

static void supports(const PaintSet& paints) {
  // Each support has its own surface and colour. Rms of the height, and the reflectance at 550 nm, raw.
  std::map<std::string, std::pair<double, double>> of;
  for (const char* name : kSupports) {
    Canvas c(200, 160, 2e-4f, paints);
    c.prepareSupport(name, false, 5);
    double mean = 0, square = 0, colour = 0;
    for (size_t q = 0; q < c.relief.size(); ++q) mean += c.relief[q] / c.relief.size(), square += double(c.relief[q]) * c.relief[q] / c.relief.size(), colour += c.base[q][8] / c.relief.size();
    of[name] = {std::sqrt(square - mean * mean), colour};
    check(c.thirst.empty() == (std::string(name) == "copper"), name, of[name].first);
  }
  check(of["jute"].first > 1.4 * of["linen"].first && of["linen"].first > of["cotton"].first && of["cotton"].first > 2 * of["panel"].first && of["panel"].first > of["copper"].first,
        "sackcloth is rougher than linen, linen than cotton, cotton than a panel, a panel than copper", of["jute"].first);
}

static void linesInTheFace(const std::string& pigments) {
  // Contours are finer at the eyes of a small face, and nearly as wide as ever elsewhere.
  const int w = 300, h = 360;
  const Sitter it = sitter(w, h);
  double wide[2][2] = {}, count[2][2] = {};
  for (int k = 0; k < 2; ++k) {
    Style style = styleByName("fauve");
    style.set("wild", "0"), style.set("contour", "0.024"), style.set("contour_face", k ? "0.5" : "1");
    const PaintSet paints = loadPaints(pigments, paletteByName(style.palette));
    const Mixer mixer(paints, style.tubes);
    Canvas canvas(w, h, 0.4f / h, paints);
    canvas.prepareSupport("cotton", true, 1);
    const Scene scene = lookAt(it.photo, it.masks, paints, 0, style);
    Painter painter(canvas, scene, mixer, style, 3);
    for (const Pass& p : painter.layers("none")) {
      const size_t from = painter.records.size();
      painter.run(p, p.contour ? 1500 : 60);
      if (!p.contour) continue;
      for (size_t i = from; i < painter.records.size(); ++i) {
        const Stroke& s = painter.records[i].stroke;
        const Point m = s.path[s.path.size() / 2];
        const int j = scene.importance.clamped(int(m.x), int(m.y)) < 0.9f;
        wide[k][j] += s.width, count[k][j] += 1;
      }
    }
    for (int j = 0; j < 2; ++j) wide[k][j] /= std::max(1.0, count[k][j]);
  }
  check(count[0][0] > 0 && count[1][0] > 0 && count[1][1] > 0, "contours are set at the eyes and elsewhere, at the eyes", count[1][0]);
  check(wide[1][0] < 0.75 * wide[0][0], "they are finer at the eyes of a small face, ratio of the widths", wide[1][0] / wide[0][0]);
  check(std::fabs(wide[1][1] / wide[0][1] - 1) < 0.15, "and nearly as wide as before elsewhere, ratio", wide[1][1] / wide[0][1]);
}

static void drops(const PaintSet& paints) {
  // A brush set down without being led leaves one round spot, on a grid of any fineness.
  double area[2] = {}, wide[2] = {}, bare = 0, volume = 0;
  for (int k = 0; k < 2; ++k) {
    const int n = 40 << k;
    Canvas canvas(n, n, 4e-4f / (1 << k), paints);
    canvas.prepareSupport("board", true, 1);
    Undo undo;
    undo.begin(canvas.film.size());
    Stroke s;
    s.tool = Tool::round, s.width = 0.25f * n, s.thickness = 8e-5f, s.recipe[0] = 1, s.seed = 5;
    s.path = smoothPath({{0.46f * n, 0.5f * n}, {0.5f * n, 0.5f * n}, {0.54f * n, 0.5f * n}}, 0.5f);
    s.reach = 2 * s.width;
    const double left = apply(canvas, s, undo);
    double x0 = n, x1 = 0, y0 = n, y1 = 0, sum = 0;
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const float f = canvas.film[canvas.index(x, y)];
        sum += f;
        if (f > 2e-5f) area[k] += 1.0 / (n * n), x0 = std::min<double>(x0, x), x1 = std::max<double>(x1, x), y0 = std::min<double>(y0, y), y1 = std::max<double>(y1, y);
        if (std::hypot(x - 0.5f * n, y - 0.5f * n) < 0.09f * n) bare += f < 4e-5f;
      }
    wide[k] = (x1 - x0 + 1) / (y1 - y0 + 1), volume = std::max(volume, std::fabs(sum / left - 1));
  }
  check(bare == 0, "a dab of the round brush has no bare places inside, pixels", bare);
  check(wide[1] > 0.8 && wide[1] < 1.8, "and is about as long as it is wide", wide[1]);
  check(std::fabs(area[1] / area[0] - 1) < 0.15, "and as large on a grid twice as fine, ratio", area[1] / area[0]);
  check(volume < 1e-3, "and all the paint that left the brush is in it", volume);
}

static void ways(const std::string& pigments) {
  // Contours and touches: a face before a ground, painted in a style made for this.
  const int w = 300, h = 360;
  const Sitter it = sitter(w, h);
  size_t lines = 0, sound = 0, dots = 0, blades = 0;
  float dark[2] = {}, scatter[2] = {};
  for (const bool with : {false, true}) {
    Style style = styleByName("fauve");
    style.set("wild", "0"), style.set("finest", "0.009"), style.set("broken", "0");
    if (with) style.set("contour", "0.012"), style.set("contour_l", "0.2"), style.set("dab", "0.022"), style.set("divided", "0.07"), style.set("tool", "knife");
    const PaintSet paints = loadPaints(pigments, paletteByName(style.palette));
    const Mixer mixer(paints, style.tubes);
    Canvas canvas(w, h, 0.4f / h, paints);
    canvas.prepareSupport("cotton", true, 1);
    const Scene scene = lookAt(it.photo, it.masks, paints, 0, style);
    Painter painter(canvas, scene, mixer, style, 3);
    for (const Pass& p : painter.layers("none")) {
      const size_t from = painter.records.size();
      painter.run(p, p.dabs ? 1500 : 150);  // touches have to cover the place that is measured
      const bool body = p.kind == Pass::opaque && !p.coat && !p.dabs && p.least <= 0 && p.width > 5e-3f && p.tool != Tool::soft && p.tool != Tool::round;
      if (with && body && p.tool == Tool::knife) blades += painter.records.size() - from;
      if (p.dabs) dots += painter.records.size() - from;
      if (p.contour)
        for (size_t i = from; i < painter.records.size(); ++i) {
          const Stroke& s = painter.records[i].stroke;
          const Point m = s.path[s.path.size() / 2];
          const float edge = std::fabs(std::hypot((m.x / w - 0.5f) / 0.30f, (m.y / h - 0.5f) / 0.33f) - 1);
          ++lines, sound += edge < 0.12f || it.eye(m.x / w, m.y / h) || std::fabs(m.y / h - 0.42f) < 0.05f;
        }
    }
    canvas.dry();
    // Just inside the outline, and the scatter of hue on the cheeks.
    double n = 0, a = 0, aa = 0;
    for (int i = 0; i < 360; ++i) {
      float least = 1;
      for (float r = 0.90f; r < 1; r += 0.01f)
        least = std::min(least, canvas.colorAt(canvas.index(int(w * (0.5f + 0.30f * r * std::cos(i * 0.01745f))), int(h * (0.5f + 0.33f * r * std::sin(i * 0.01745f))))).x);
      dark[with] += least / 360;
    }
    for (int y = int(0.55f * h); y < int(0.7f * h); ++y)
      for (int x = int(0.35f * w); x < int(0.65f * w); ++x) {
        const Color c = canvas.colorAt(canvas.index(x, y));
        const double b = std::atan2(c.z, c.y);
        ++n, a += b, aa += b * b;
      }
    scatter[with] = float(std::sqrt(std::max(0., aa / n - a * a / n / n)));
  }
  check(lines >= 5 && sound >= 0.7 * lines, "contours lie on the edges, share", double(sound) / std::max<size_t>(1, lines));
  check(dark[1] < dark[0] - 0.08f, "and the outline is darker by them, lightness", dark[0] - dark[1]);
  check(dots > 100 && scatter[1] > 1.5f * scatter[0], "touches side by side differ in hue, rad", scatter[1]);
  check(blades > 0, "the knife takes the place of the brushes that model", double(blades));
}

int main(int argc, char** argv) {
  const std::string pigments = argc > 1 ? argv[1] : "data/pigments.csv";
  const PaintSet paints = loadPaints(pigments, paletteByName("full"));
  noiseAndBlur(), judgeByScale(), filmsOnTheCanvas(paints), palette(paints);
  supports(paints), ways(pigments);
  drops(paints), linesInTheFace(pigments);
  wholePainting(pigments), otherGrid(pigments);
  std::printf(failed ? "%d FAILED\n" : "all passed\n", failed);
  return failed != 0;
}
