// Replays DIRECTORY/strokes.bin and compares it with DIRECTORY/object.bin, which the painter left.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>

#include "canvas.h"

extern "C" uint8_t* replayInput(int);
extern "C" int replayOpen(int, const float*);
extern "C" int replayAdvance(int);
extern "C" int replayAt();
extern "C" int replayUpdate(int32_t*, uint16_t**);
const Canvas* replayCanvas();

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const std::string d = argv[1];
  const int shrink = argc > 2 ? std::atoi(argv[2]) : 1;
  auto read = [](const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    return std::vector<char>(std::istreambuf_iterator<char>(f), {});
  };
  const auto bytes = read(d + "/strokes.bin"), object = read(d + "/object.bin");
  const std::vector<float> optics(16 * 9 + 1, 0.f);
  // Broken files must be refused, not crash.
  std::copy(bytes.begin(), bytes.begin() + bytes.size() / 2, replayInput(int(bytes.size() / 2)));
  if (replayOpen(shrink, optics.data()) != -1) return std::puts("FAIL  half a file was accepted"), 1;
  std::copy(bytes.begin(), bytes.end(), replayInput(int(bytes.size())));
  const int strokes = replayOpen(shrink, optics.data());
  if (strokes <= 0) return std::puts("FAIL  cannot open the recording"), 1;
  const auto t0 = std::chrono::steady_clock::now();
  while (replayAdvance(1 << 30)) {}
  std::vector<int32_t> rects(200);
  uint16_t* data;
  if (!replayUpdate(rects.data(), &data)) return std::puts("FAIL  no update"), 1;
  const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const Canvas& c = *replayCanvas();
  const float* o = reinterpret_cast<const float*>(object.data());
  const int w = int(o[0]);
  const size_t n = size_t(w) * size_t(o[1]);
  double color = 0, height = 0, spread = 0, mean = 0;
  for (size_t q = 0; q < n; ++q) mean += o[4 + q] / n;
  for (int y = 0; y < c.h; ++y)
    for (int x = 0; x < c.w; ++x) {
      double z = 0, r[kBands] = {};
      for (int j = 0; j < shrink; ++j)
        for (int i = 0; i < shrink; ++i) {
          const size_t q = size_t(y * shrink + j) * w + x * shrink + i;
          z += o[4 + q] / (shrink * shrink);
          for (int b = 0; b < kBands; ++b) r[b] += o[4 + 2 * n + q * kBands + b] / (shrink * shrink);
        }
      double e = 0;
      for (int b = 0; b < kBands; ++b) e += std::pow(c.base[c.index(x, y)].v[b] - r[b], 2) / kBands;
      color += e, height += std::pow(c.relief[c.index(x, y)] - z, 2), spread += std::pow(z - mean, 2);
    }
  const double m = double(c.w) * c.h;
  color = std::sqrt(color / m), height = std::sqrt(height / m), spread = std::sqrt(spread / m);
  const bool good = replayAt() == strokes && color < 0.05 && height < 0.6 * spread;
  std::printf("%s  replay of %d strokes at 1/%d: reflectance differs by %.4f rms, height by %.2e m (its own spread %.2e m), %.1f s\n", good ? "ok  " : "FAIL",
              strokes, shrink, color, height, spread, seconds);
  return !good;
}
