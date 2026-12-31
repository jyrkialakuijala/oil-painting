#include "canvas.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

Canvas::Canvas(int w_, int h_, float pixel_, const PaintSet& p)
    : w(w_), h(h_), pixel(pixel_), paints(p), wet(size_t(w_) * h_), film(size_t(w_) * h_), relief(size_t(w_) * h_),
      support(size_t(w_) * h_, 0.f), base(size_t(w_) * h_, flatSpectrum(0.95f)), oil(size_t(w_) * h_, 0.3f) {
  for (Mixture& m : wet) m = Mixture{};
}

void Canvas::prepareSupport(const std::string& kind, bool primed, uint64_t seed) {
  // Raw reflectance at 400 and 700 nm; of cloth the pitch of the threads (m), their slubs and the depth of the weave (m);
  // of the others the waves of the grain and the fine roughness (m); and how much oil it drinks when it is raw. Estimates.
  struct Make {
    const char* name;
    float low, high, pitch, irregular, depth, grain, rough, thirst;
  };
  static const Make makes[] = {{"linen", 0.22f, 0.48f, 7.0e-4f, 0.35f, 1.6e-4f, 0, 0, 1},       // grey-brown flax
                               {"cotton", 0.60f, 0.82f, 5.0e-4f, 0.12f, 1.1e-4f, 0, 0, 1},      // cream, even
                               {"board", 0.30f, 0.62f, 0, 0, 0, 2e-5f, 5e-6f, 1},               // a pale hardwood
                               {"jute", 0.16f, 0.42f, 1.7e-3f, 0.55f, 3.4e-4f, 0, 0, 1.3f},     // sackcloth: thick uneven threads
                               {"panel", 0.20f, 0.46f, 0, 0, 0, 4e-6f, 1.5e-6f, 0.7f},          // oak, with a scraped chalk ground when primed
                               {"copper", 0.30f, 0.86f, 0, 0, 0, 0, 7e-7f, 0},                  // a smooth plate, which takes no oil
                               {"cardboard", 0.24f, 0.47f, 0, 0, 0, 0, 1.1e-5f, 2}};            // grey-brown and thirsty
  const Make* found = nullptr;
  for (const Make& m : makes)
    if (kind == m.name) found = &m;
  if (!found) throw std::runtime_error("unknown support: " + kind + " (linen, cotton, board, jute, panel, copper, cardboard)");
  const Make& make = *found;
  const bool cloth = make.pitch > 0;
  const Plane noise = pinkNoise(w, h, 0.08f / pixel, seed);
  const Plane fine = pinkNoise(w, h, 0.002f / pixel + 2, seed + 1);
  const float low = make.low, high = make.high;
  if (cloth) {
    const float pitch = make.pitch / pixel;      // thread pitch, pixels
    const float irregular = make.irregular;
    const float depth = make.depth * (primed ? 0.45f : 1.f);
    const int nx = int(w / pitch) + 3, ny = int(h / pitch) + 3;
    const auto warpShift = pinkNoise(nx, 64, seed + 2), weftShift = pinkNoise(ny, 64, seed + 3);
    const auto warpThick = pinkNoise(nx, 16, seed + 4), weftThick = pinkNoise(ny, 16, seed + 5);
    const Plane waver = pinkNoise(w, h, 0.03f / pixel, seed + 6);
    const float contrast = std::min(1.f, pitch / 3.0f);  // a weave finer than the grid fades out, it does not alias
#pragma omp parallel for
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const float u = x / pitch + 0.12f * waver.at(x, y) + 1, v = y / pitch + 0.12f * waver.at(y % w, x % h) + 1;
        const int iu = std::clamp(int(u), 0, nx - 1), iv = std::clamp(int(v), 0, ny - 1);
        const float a = u - int(u) - 0.5f + 0.1f * irregular * warpShift[iu], b = v - int(v) - 0.5f + 0.1f * irregular * weftShift[iv];
        const float ra = 1 - std::min(1.f, 4 * a * a) * (1 - irregular * 0.3f * warpThick[iu]);
        const float rb = 1 - std::min(1.f, 4 * b * b) * (1 - irregular * 0.3f * weftThick[iv]);
        const bool over = (iu + iv) & 1;  // plain weave: warp over weft, alternating
        const float z = over ? std::max(ra, 0.55f * rb) : std::max(rb, 0.55f * ra);
        relief[index(x, y)] = depth * contrast * z + 8e-6f * noise.at(x, y) + 4e-6f * fine.at(x, y);
      }
  } else {
#pragma omp parallel for
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {  // grain along y, kept low by sanding
        const float t = x * pixel / 0.004f + 1.5f * noise.at(x, y / 12);
        relief[index(x, y)] = (primed ? 0.3f : 1.f) * make.grain * std::sin(6.2832f * t) + make.rough * fine.at(x, make.grain > 0 ? y / 6 : y) +
                              (primed ? 1.2f * make.rough * fine.at(x / 8, y) : 0);
      }
  }
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      Spectrum& s = base[index(x, y)];
      const float vary = 1 + 0.04f * noise.at(x, y) + 0.03f * fine.at(x, y);
      for (int i = 0; i < kBands; ++i) {
        const float raw = (low + (high - low) * i / (kBands - 1)) * vary;
        s[i] = std::clamp(primed ? 0.955f - 0.05f * std::exp(-i / 2.5f) : raw, 0.02f, 0.97f);
      }
    }
  support = relief;
  thirst.clear();
  if (!primed && make.thirst > 0) thirst.assign(relief.size(), kThirst * make.thirst);
}

void Canvas::settle(int steps) {
  std::vector<Mixture> next(wet.size());
  std::vector<uint8_t> pit(wet.size()), peak(wet.size());
  for (int step = 0; step < steps; ++step) {
    // A pinhole that no hair touched, lower than all four neighbours of which most are wet: surface tension closes it.
    // It pulls a peak of a single pixel down in the same way.
#pragma omp parallel for
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const size_t q = index(x, y);
        pit[q] = peak[q] = 0;
        if (x == 0 || y == 0 || x + 1 == w || y + 1 == h) continue;
        int higher = 0, lower = 0, fresh = 0;
        for (size_t n : {q - 1, q + 1, q - w, q + w}) higher += relief[n] + film[n] > relief[q] + film[q], 
              lower += relief[n] + film[n] < relief[q] + film[q], fresh += film[n] > 1e-6f;
        pit[q] = higher == 4 && fresh >= 3, peak[q] = lower == 4 && fresh >= 3;
      }
    // Outflow of pixel q to a neighbour n as a fraction of q's film. Both sides compute the same number.
    auto outflow = [&](size_t q, size_t n) {
      const float f = film[q];
      if (f < 1e-7f) return 0.f;
      const float fluid = std::clamp((wet[q][kMedium] / f - kStiffMedium) / (kFluidMedium - kStiffMedium), 0.f, 1.f);
      const float hold = kYieldLean + (kYieldFat - kYieldLean) * fluid;
      const float drop = (relief[q] + f) - (relief[n] + film[n]) - (pit[n] || peak[q] ? 0 : hold * pixel);
      return drop <= 0 ? 0.f : std::min(0.2f, 0.2f * (pit[n] || peak[q] ? 1 : 0.2f + 0.8f * fluid) * drop / f);
    };
#pragma omp parallel for
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const size_t q = index(x, y);
        size_t nb[4];
        int n = 0;
        if (x > 0) nb[n++] = q - 1;
        if (x + 1 < w) nb[n++] = q + 1;
        if (y > 0) nb[n++] = q - w;
        if (y + 1 < h) nb[n++] = q + w;
        float keep = 1;
        for (int i = 0; i < n; ++i) keep -= outflow(q, nb[i]);
        Mixture m;
        for (int c = 0; c < kComponents; ++c) m[c] = keep * wet[q][c];
        for (int i = 0; i < n; ++i) {
          const float in = outflow(nb[i], q);
          if (in > 0)
            for (int c = 0; c < kComponents; ++c) m[c] += in * wet[nb[i]][c];
        }
        next[q] = m;
      }
    wet.swap(next);
#pragma omp parallel for
    for (size_t q = 0; q < wet.size(); ++q) film[q] = wet[q].total();
  }
}

void Canvas::level(int steps) {
  // A step moves paint by one pixel. The slope that drives it is in metres, so for the same distance in the same time the
  // number of steps goes with 1 / pixel^2; `steps` is for a pixel of 2e-4 m.
  settle(std::clamp(int(std::lround(steps * 4e-8 / (double(pixel) * pixel))), 1, 40 * steps));
}

void Canvas::dry(bool solvent) {
  // Light in the film spreads sideways by its diffusion length 1 / sqrt(K (K + 2 S)), at most about the depth of the
  // film. One explicit diffusion of the reflectance for each band, in `steps` stable steps.
  constexpr int steps = 3;
  std::vector<Spectrum> r(base.size()), spread(base.size());
#pragma omp parallel for
  for (size_t q = 0; q < base.size(); ++q) {
    if (film[q] < 1e-8f) {
      r[q] = base[q], spread[q] = flatSpectrum(0);
      continue;
    }
    filmReflectance(paints, wet[q].v, base[q].v, r[q].v);
    for (int i = 0; i < kBands; ++i) {
      float k = 0, s = 0;
      for (int c = 0; c < kComponents; ++c) k += wet[q][c] * paints.K[c][i], s += wet[q][c] * paints.S[c][i];
      k /= film[q], s /= film[q];
      const float length = std::min(1 / std::sqrt(k * (k + 2 * s) + 1.f), 2 * film[q]) / pixel;
      spread[q][i] = std::min(0.2f, length * length / (2 * steps));
    }
  }
  std::vector<Spectrum>& next = base;  // its content is in r by now
  for (int step = 0; step < steps; ++step) {
#pragma omp parallel for
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        const size_t q = index(x, y);
        const size_t l = x > 0 ? q - 1 : q, e = x + 1 < w ? q + 1 : q, u = y > 0 ? q - w : q, d = y + 1 < h ? q + w : q;
        for (int i = 0; i < kBands; ++i)
          next[q][i] = r[q][i] + spread[q][i] * (r[l][i] + r[e][i] + r[u][i] + r[d][i] - 4 * r[q][i]);
      }
    r.swap(next);
  }
  base.swap(r);
#pragma omp parallel for
  for (size_t q = 0; q < wet.size(); ++q) {
    const float f = film[q];
    if (f > 1e-8f) {
      float medium = wet[q][kMedium], body = f;
      if (!thirst.empty()) {  // the first paint sinks in: a raw support takes oil out of it, and it goes lean and matte
        const float soaked = std::min(thirst[q], 0.7f * medium);
        thirst[q] -= soaked, medium -= soaked, body -= soaked;
      }
      const float rich = std::min(1.f, medium / body / kFatMedium);
      const float cover = 1 - std::exp(-f / kHidingFilm);
      oil[q] += (rich - oil[q]) * cover;
      relief[q] += body - (solvent ? kWashLoss * medium : 0.f);
    }
    wet[q] = Mixture{};
    film[q] = 0;
    if (solvent) oil[q] = kWashOil;
  }
}

double Canvas::wetVolume() const {
  double v = 0;
  for (float f : film) v += f;
  return v * pixel * pixel;
}
