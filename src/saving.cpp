#include "saving.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "recording.h"

namespace {
template <class T>
void write(std::ofstream& f, const T* d, size_t n) {
  f.write(reinterpret_cast<const char*>(d), std::streamsize(n * sizeof(T)));
}
}  // namespace

void saveObject(const std::string& path, const Canvas& canvas) {
  std::ofstream f(path, std::ios::binary);
  const float head[4] = {float(canvas.w), float(canvas.h), canvas.pixel, float(kBands)};
  write(f, head, 4), write(f, canvas.relief.data(), canvas.relief.size()), write(f, canvas.oil.data(), canvas.oil.size());
  write(f, canvas.base[0].v, canvas.base.size() * kBands);
  if (!f) throw std::runtime_error("cannot write " + path);
}
void saveRecording(const std::string& path, const Painter& painter, const Canvas& canvas, const std::vector<Pass>& layers,
                   const std::string& support, bool primed, uint64_t seed) {
  std::ofstream f(path, std::ios::binary);
  auto word = [&](int32_t v) { write(f, &v, 1); };
  int kind = 0;
  while (kind + 1 < int(std::size(kSupports)) && support != kSupports[kind]) ++kind;
  word(int32_t(kRecordingMagic)), word(kBands), word(kComponents), word(kLoadSamples), word(canvas.w), word(canvas.h), write(f, &canvas.pixel, 1), word(kind), word(primed), write(f, &seed, 1);
  word(int32_t(layers.size() + 1)), word(int32_t(painter.records.size()));
  write(f, canvas.paints.K, kComponents), write(f, canvas.paints.S, kComponents);
  for (size_t i = 0; i <= layers.size(); ++i) {  // pass 0 is the toned ground
    char name[32] = {};
    std::snprintf(name, sizeof name, "%s", i ? layers[i - 1].name.c_str() : "toned ground");
    word(i && layers[i - 1].wet), write(f, name, 32);
  }
  for (const auto& r : painter.records) {
    const Stroke& s = r.stroke;
    const int n = int(s.path.size());
    word(r.pass), word(int(s.tool)), word(s.streaked | s.clean << 1 | s.scrape << 2 | !s.load.empty() << 3), word(n);
    write(f, &s.width, 1), write(f, &s.thickness, 1), write(f, &s.reach, 1), write(f, &s.seed, 1), write(f, s.recipe.v, kComponents), write(f, s.second.v, kComponents);
    for (const Mixture& m : s.load)
      for (float v : m.v) {
        const uint16_t u = uint16_t(std::lround(std::clamp(v, 0.f, 1.f) * 65535));
        write(f, &u, 1);
      }
    for (int j = 0;; j += kPointStep) {
      const Point p = s.path[size_t(std::min(j, n - 1))];
      const int16_t v[2] = {int16_t(std::clamp(std::lround(p.x * kPointScale), -32768L, 32767L)), int16_t(std::clamp(std::lround(p.y * kPointScale), -32768L, 32767L))};
      write(f, v, 2);
      if (j >= n - 1) break;
    }
  }
  if (!f) throw std::runtime_error("cannot write " + path);
}
