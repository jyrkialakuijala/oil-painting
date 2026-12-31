// Paints a recorded painting again, stroke by stroke, inside the viewer: the same canvas, tools and optics, compiled to
// WebAssembly. Also builds natively (tests/replay_test.cpp). No exceptions: every function reports failure by its result.
#include <iterator>
#include <cmath>
#include <cstring>
#include <memory>

#include "recording.h"

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#define EXPORT extern "C" EMSCRIPTEN_KEEPALIVE
#else
#define EXPORT extern "C"
#endif

namespace {
constexpr int kParts = 8;       // principal components of the reflectance
constexpr int kChannels = 12;   // 8 components, then height (mm), oil, squared slope, 0
struct Step {
  int pass;
  Stroke stroke;
};
struct Level {
  int w, h;
  std::vector<float> d;
};
struct Replay {
  PaintSet paints;
  std::unique_ptr<Canvas> canvas;
  std::vector<uint8_t> wetPass;
  std::vector<Step> steps;
  std::vector<Level> levels;
  Undo undo;
  float mean[kBands], back[kParts][kBands], median = 0;
  size_t next = 0;
  int ended = 0;  // passes that are complete
  int x0, y0, x1, y1;                // what changed since the last update
};
std::unique_ptr<Replay> R;
std::vector<uint8_t> input;
std::vector<uint16_t> output;

uint16_t half(float f) {  // rounds to nearest; small numbers go to zero
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int e = int((u >> 23) & 255) - 112;
  if (e <= 0) return uint16_t(sign);
  if (e >= 31) return uint16_t(sign | 0x7bff);
  const uint32_t v = (uint32_t(e) << 10 | ((u >> 13) & 1023)) + ((u >> 12) & 1);
  return uint16_t(sign | std::min(v, 0x7bffu));
}
void shade(size_t q) {
  const Canvas& c = *R->canvas;
  Spectrum r = c.base[q];
  if (c.film[q] > 0) filmReflectance(c.paints, c.wet[q].v, c.base[q].v, r.v);
  float* o = &R->levels[0].d[q * kChannels];
  for (int k = 0; k < kParts; ++k) {
    float s = 0;
    for (int i = 0; i < kBands; ++i) s += (r.v[i] - R->mean[i]) * R->back[k][i];
    o[k] = s;
  }
  o[8] = (c.relief[q] + c.film[q] - R->median) * 1000;
  o[9] = c.film[q] > 1e-6f ? 0.8f : c.oil[q];  // wet paint shines, as in render.cpp
}
void changed(int x0, int y0, int x1, int y1) {
  R->x0 = std::min(R->x0, x0), R->y0 = std::min(R->y0, y0), R->x1 = std::max(R->x1, x1), R->y1 = std::max(R->y1, y1);
}
void nothingChanged() { R->x0 = R->y0 = 1 << 30, R->x1 = R->y1 = 0; }
void shadeAll() {
  for (size_t q = 0; q < R->canvas->film.size(); ++q) shade(q);
  changed(0, 0, R->canvas->w, R->canvas->h);
}
}  // namespace

EXPORT uint8_t* replayInput(int bytes) {
  input.assign(size_t(std::max(0, bytes)), 0);
  return input.data();
}
// Reads the recording in the input. `shrink`: grid points of the recording for each one here. `optics`: mean (16), the
// rows that give the components (8 x 16), and the height that counts as zero (m). Returns the number of strokes, or -1.
EXPORT int replayOpen(int shrink, const float* optics) {
  R.reset();
  const uint8_t *p = input.data(), *end = p + input.size();
  bool good = shrink >= 1;
  auto take = [&](void* to, size_t n) {
    if (!good || size_t(end - p) < n) {
      good = false, std::memset(to, 0, n);
      return;
    }
    std::memcpy(to, p, n), p += n;
  };
  auto word = [&] { int32_t v; take(&v, 4); return v; };
  auto real = [&] { float v; take(&v, 4); return v; };
  auto seedOf = [&] { uint64_t v; take(&v, 8); return v; };
  if (uint32_t(word()) != kRecordingMagic) return -1;
  if (word() != kBands || word() != kComponents || word() != kLoadSamples) return -1;
  auto r = std::make_unique<Replay>();
  const int w = word(), h = word();
  const float pixel = real();
  const int support = word(), primed = word();
  const uint64_t seed = seedOf();
  const int passes = word(), strokes = word();
  if (!good || w < 8 * shrink || h < 8 * shrink || w > 32768 || h > 32768 || support < 0 || support >= int(std::size(kSupports)) || passes < 0 || passes > 1000 || strokes < 0 ||
      strokes > 10000000)
    return -1;
  take(r->paints.K, sizeof r->paints.K), take(r->paints.S, sizeof r->paints.S);
  auto sane = [](float v, float most) { return v >= 0 && v <= most; };  // false for NaN as well
  for (int c = 0; c < kComponents; ++c)
    for (int i = 0; i < kBands; ++i)
      if (!sane(r->paints.K[c][i], 1e9f) || !sane(r->paints.S[c][i], 1e9f)) return -1;
  for (int i = 0; i < passes; ++i) {
    char name[32];
    r->wetPass.push_back(word() != 0), take(name, 32);
  }
  const float k = 1.f / shrink;
  for (int i = 0; i < strokes && good; ++i) {
    Step s;
    s.pass = word();
    const int tool = word(), flags = word(), points = word();
    s.stroke.tool = Tool(tool), s.stroke.streaked = flags & 1, s.stroke.clean = flags & 2, s.stroke.scrape = flags & 4;
    s.stroke.width = real() * k, s.stroke.thickness = real(), s.stroke.reach = real() * k, s.stroke.seed = seedOf();
    if (!sane(s.stroke.width, 4.f * std::max(w, h)) || !sane(s.stroke.thickness, 0.1f) || !sane(s.stroke.reach, 1e7f)) return -1;
    take(s.stroke.recipe.v, sizeof(Mixture)), take(s.stroke.second.v, sizeof(Mixture));
    if (flags & 8) {
      uint16_t v[kLoadSamples * kComponents];
      take(v, sizeof v);
      s.stroke.load.resize(kLoadSamples);
      for (int j = 0; j < kLoadSamples * kComponents; ++j) s.stroke.load[size_t(j / kComponents)][j % kComponents] = v[j] / 65535.f;
    }
    if (!good || tool < 0 || tool > int(Tool::fan) || points < 2 || points > 1000000 || s.pass < 0 || s.pass >= passes || (i && s.pass < r->steps.back().pass)) return -1;
    std::vector<Point> key;
    for (int j = 0;; j += kPointStep) {
      int16_t v[2];
      take(v, 4);
      key.push_back({v[0] / kPointScale * k, v[1] / kPointScale * k});
      if (j >= points - 1) break;
    }
    const int n = std::max(2, (points + shrink - 1) / shrink);
    for (int j = 0; j < n; ++j) {
      const float at = float(j) * (points - 1) / (n - 1);
      const int a = std::min(int(at / kPointStep), int(key.size()) - 2);
      const float from = float(a * kPointStep), to = float(std::min((a + 1) * kPointStep, points - 1));
      const float t = std::min(1.f, (at - from) / (to - from));
      s.stroke.path.push_back({key[a].x + t * (key[a + 1].x - key[a].x), key[a].y + t * (key[a + 1].y - key[a].y)});
    }
    r->steps.push_back(std::move(s));
  }
  if (!good) return -1;
  std::memcpy(r->mean, optics, sizeof r->mean), std::memcpy(r->back, optics + kBands, sizeof r->back), r->median = optics[kBands * (kParts + 1)];
  r->canvas = std::make_unique<Canvas>(w / shrink, h / shrink, pixel * shrink, r->paints);
  r->canvas->prepareSupport(kSupports[support], primed, seed + 100);
  for (int lw = w / shrink, lh = h / shrink;; lw = std::max(1, lw / 2), lh = std::max(1, lh / 2)) {
    r->levels.push_back({lw, lh, std::vector<float>(size_t(lw) * lh * kChannels)});
    if (std::min(lw, lh) <= 4) break;
  }
  R = std::move(r);
  nothingChanged(), shadeAll();
  return int(R->steps.size());
}
EXPORT int replayLevels() { return R ? int(R->levels.size()) : 0; }
EXPORT int replayWidth(int level) { return R->levels[level].w; }
EXPORT int replayHeight(int level) { return R->levels[level].h; }
EXPORT int replayAt() { return int(R->next); }

// Makes up to `strokes` strokes and stops early at the end of a pass, whose paint settles and dries. Returns how many it
// made; 0 with replayAt() at the end when the painting is finished.
EXPORT int replayAdvance(int strokes) {
  Canvas& c = *R->canvas;
  int made = 0;
  while (made < strokes && R->ended < int(R->wetPass.size())) {
    if (R->next < R->steps.size() && R->steps[R->next].pass == R->ended) {
      R->undo.begin(c.film.size());
      apply(c, R->steps[R->next].stroke, R->undo);
      for (const Undo::Saved& s : R->undo.saved) {
        const int x = int(s.q % size_t(c.w)), y = int(s.q / size_t(c.w));
        shade(s.q), changed(x, y, x + 1, y + 1);
      }
      ++R->next, ++made;
      continue;
    }
    c.level(R->ended ? 2 : 12);
    if (!R->wetPass[R->ended]) c.dry(R->ended == 0);
    ++R->ended, shadeAll();
    if (made) break;
  }
  return made;
}
// What changed since the last call: for each level x, y, width, height (4 words) and the place of its data in `data`, in
// half floats: a block of components 0-3, of 4-7 and of the surface, each w * h * 4. Returns the levels, 0 for no change.
EXPORT int replayUpdate(int32_t* rects, uint16_t** data) {
  if (R->x1 <= R->x0) return 0;
  const Canvas& c = *R->canvas;
  int x0 = std::max(0, R->x0 - 1), y0 = std::max(0, R->y0 - 1), x1 = std::min(c.w, R->x1 + 1), y1 = std::min(c.h, R->y1 + 1);
  nothingChanged();
  output.clear();
  std::vector<float>& top = R->levels[0].d;
  for (int y = y0; y < y1; ++y)
    for (int x = x0; x < x1; ++x) {
      auto z = [&](int i, int j) { return top[c.index(std::clamp(i, 0, c.w - 1), std::clamp(j, 0, c.h - 1)) * kChannels + 8] * 1e-3f; };
      const float gx = (z(x + 1, y) - z(x - 1, y)) / (2 * c.pixel), gy = (z(x, y + 1) - z(x, y - 1)) / (2 * c.pixel);
      top[c.index(x, y) * kChannels + 10] = gx * gx + gy * gy;
    }
  for (size_t l = 0; l < R->levels.size(); ++l) {
    Level& to = R->levels[l];
    if (l) {
      const Level& from = R->levels[l - 1];
      x0 = std::min(x0 / 2, to.w - 1), y0 = std::min(y0 / 2, to.h - 1), x1 = std::clamp((x1 + 1) / 2, x0 + 1, to.w), y1 = std::clamp((y1 + 1) / 2, y0 + 1, to.h);
      for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x)
          for (int k = 0; k < kChannels; ++k) {
            const int a = 2 * x, b = std::min(a + 1, from.w - 1), u = 2 * y, v = std::min(u + 1, from.h - 1);
            auto at = [&](int i, int j) { return from.d[(size_t(j) * from.w + i) * kChannels + k]; };
            to.d[(size_t(y) * to.w + x) * kChannels + k] = 0.25f * (at(a, u) + at(b, u) + at(a, v) + at(b, v));
          }
    }
    rects[4 * l] = x0, rects[4 * l + 1] = y0, rects[4 * l + 2] = x1 - x0, rects[4 * l + 3] = y1 - y0;
    for (int part = 0; part < 3; ++part)
      for (int y = y0; y < y1; ++y)
        for (int x = x0; x < x1; ++x)
          for (int k = 0; k < 4; ++k) output.push_back(half(to.d[(size_t(y) * to.w + x) * kChannels + 4 * part + k]));
  }
  *data = output.data();
  return int(R->levels.size());
}
const Canvas* replayCanvas() { return R ? R->canvas.get() : nullptr; }  // for the test
