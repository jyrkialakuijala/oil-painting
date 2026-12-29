#include "palette.h"

#include <algorithm>
#include <cmath>

#include "rng.h"

namespace {
constexpr float kPi = 3.14159265f;
constexpr float kPitch = 0.040f, kLeft = 0.052f, kTop = 0.075f;  // the piles on the board, m
constexpr double kSqueeze = 1.5e-6;                              // m^3 of paint for one squeeze of a tube
double sum(const Mixture& m) {
  double s = 0;
  for (float f : m.v) s += f;
  return s;
}
void beadPlace(int tube, float& x, float& y) {  // along the top of the board and then down its left side, m
  if (tube < 8) x = 0.045f + 0.032f * tube, y = 0.024f;
  else x = 0.018f, y = 0.075f + 0.046f * (tube - 8);
}
}  // namespace

Mixture Lump::volumes() const {
  double v[kComponents] = {};
  for (const Mixture& m : part)
    for (int c = 0; c < kComponents; ++c) v[c] += m[c];
  Mixture out;
  for (int c = 0; c < kComponents; ++c) out[c] = float(v[c] * cell * cell);
  return out;
}

void Lump::fold(bool alongX, bool flip, int from, int to) {
  std::vector<Mixture> next(part);
  for (int y = std::max(0, from); y < std::min(kSide, to); ++y)
    for (int x = 0; x < kSide; ++x)
      for (int z = 0; z < kLayers; ++z) {
        // The lower half is the first half of the pile, pressed; the upper half is the second one, turned over.
        const bool upper = z >= kLayers / 2;
        const int along = upper ? kSide - 1 - x / 2 : x / 2, low = upper ? 2 * (kLayers - 1 - z) : 2 * z;
        const int a = flip ? kSide - 1 - along : along;
        const Mixture &p = alongX ? at(a, y, low) : at(y, a, low), &q = alongX ? at(a, y, low + 1) : at(y, a, low + 1);
        Mixture& o = next[((alongX ? size_t(y) * kSide + x : size_t(x) * kSide + y)) * kLayers + z];
        for (int c = 0; c < kComponents; ++c) o[c] = 0.5f * (p[c] + q[c]);
      }
  part.swap(next);
}

void Lump::mound(uint64_t seed) {
  const Mixture before = volumes();
  Rng rng(seed);
  const float turn = 2 * kPi * rng.unit(), cx = 0.5f + 0.05f * rng.uniform(), cy = 0.5f + 0.05f * rng.uniform();
  const auto marks = pinkNoise(64, 24, rng.next());
  for (int y = 0; y < kSide; ++y)
    for (int x = 0; x < kSide; ++x) {
      const float u = (x + 0.5f) / kSide - cx, v = (y + 0.5f) / kSide - cy, r2 = 4.6f * (u * u + v * v);
      const float across = u * std::cos(turn) + v * std::sin(turn);
      const float w = std::max(0.f, 1 - r2) * (1 + 0.28f * marks[std::clamp(int((across + 0.75f) * 42), 0, 63)]);
      for (int z = 0; z < kLayers; ++z)
        for (int c = 0; c < kComponents; ++c) at(x, y, z)[c] *= std::max(0.f, w);
    }
  const Mixture after = volumes();  // heaping up moves paint, it makes none: each component keeps its volume
  float k[kComponents];
  for (int c = 0; c < kComponents; ++c) k[c] = after[c] > 0 ? before[c] / after[c] : 0;
  for (Mixture& m : part)
    for (int c = 0; c < kComponents; ++c) m[c] *= k[c];
}

double Lump::take(float x, float y, float radius, double volume, Mixture& into) {
  const double area = double(cell) * cell;
  double left = volume / area;  // as a thickness on one cell
  auto draw = [&](Mixture& m, double share) {
    for (int c = 0; c < kComponents; ++c) {
      const float t = float(m[c] * share);
      m[c] -= t, into[c] += float(t * area);
    }
  };
  std::vector<size_t> place;
  for (int j = 0; j < kSide; ++j)
    for (int i = 0; i < kSide; ++i)
      if (std::hypot(i + 0.5f - x, j + 0.5f - y) <= radius) place.push_back(size_t(j) * kSide + i);
  for (int z = kLayers - 1; z >= 0 && left > 0; --z) {  // from the top down
    double there = 0;
    for (size_t p : place) there += sum(part[p * kLayers + z]);
    if (there <= 0) continue;
    const double share = std::min(1., left / there);
    for (size_t p : place) draw(part[p * kLayers + z], share);
    left -= share * there;
  }
  if (left > 1e-12) {  // that place is bare: the rest is gathered from all over the lump
    double there = 0;
    for (const Mixture& m : part) there += sum(m);
    const double share = there > 0 ? std::min(1., left / there) : 0;
    for (Mixture& m : part) draw(m, share);
    left -= share * there;
  }
  return volume - std::max(0., left) * area;
}

Palette::Palette(const PaintSet& paints, uint64_t seed) : paints_(paints), heaps_(kPiles), beads_(size_t(paints.count())), seed_(seed) {
  for (Lump& b : beads_) b.cell = 1.3e-3f;
}

// The knife cuts `volume` from the bead of a tube and lays it in one corner of a pile; the tube is squeezed when needed.
void Palette::cut(int tube, double volume, Lump& to, int corner) {
  Lump& bead = beads_[size_t(tube)];
  while (sum(bead.volumes()) < volume) {  // a worm of paint in three bends
    ++squeezed;
    constexpr int n = Lump::kSide;
    std::vector<float> h(size_t(n) * n, 0.f);
    Rng rng(seed_ + 977 * squeezed);
    const float shift = rng.uniform();
    double total = 0;
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const float mid = n * 0.5f + (n * 0.24f) * std::sin(y * 0.85f + shift), d = (x + 0.5f - mid) / 3.6f, end = std::min(y + 0.5f, n - y - 0.5f) / 3;
        h[size_t(y) * n + x] = std::sqrt(std::max(0.f, 1 - d * d)) * std::min(1.f, end), total += h[size_t(y) * n + x];
      }
    const double k = kSqueeze / (total * bead.cell * bead.cell * Lump::kLayers);
    for (size_t p = 0; p < h.size(); ++p)
      for (int z = 0; z < Lump::kLayers; ++z) bead.part[p * Lump::kLayers + z][tube] += float(h[p] * k);
    fromTubes[tube] += float(kSqueeze);
  }
  Mixture got{};
  Rng rng(seed_ + 31 * ++clock_);
  bead.take(Lump::kSide * (0.3f + 0.4f * rng.unit()), Lump::kSide * (0.15f + 0.7f * rng.unit()), 4.5f, volume, got);
  // A quarter of the block, all its layers.
  constexpr int half = Lump::kSide / 2;
  const float each = 1.f / (half * half * Lump::kLayers * to.cell * to.cell);
  for (int y = 0; y < half; ++y)
    for (int x = 0; x < half; ++x)
      for (int z = 0; z < Lump::kLayers; ++z)
        for (int c = 0; c < kComponents; ++c) to.at(x + (corner & 1) * half, y + (corner >> 1 & 1) * half, z)[c] += got[c] * each;
}

void Palette::add(Heap& h, double volume) {
  int corner = 0;
  for (int c = 0; c < kMedium; ++c)
    if (h.recipe[c] > 0) cut(c, volume * h.recipe[c], h.lump, corner++);
  if (h.recipe[kMedium] > 0) {  // oil from the dipper, over all of it
    const double v = volume * h.recipe[kMedium];
    fromTubes[kMedium] += float(v);
    for (Mixture& m : h.lump.part) m[kMedium] += float(v / (h.lump.part.size() * h.lump.cell * h.lump.cell));
  }
  Rng rng(seed_ + 7 * ++clock_);
  for (int i = 0; i < h.folds; ++i) {  // the blade is half as wide as the pile
    const int from = int(rng.next() % (Lump::kSide + 1)) - Lump::kSide / 4;
    h.lump.fold(i & 1, rng.next() & 1, from, from + Lump::kSide / 2);
  }
  h.lump.mound(rng.next());
}

int Palette::find(const Color& target, float medium, float tolerance, bool transparent) const {
  int best = -1;
  for (int i = 0; i < kPiles; ++i) {
    const Heap& h = heaps_[size_t(i)];
    if (!h.used || h.transparent != transparent || std::fabs(h.recipe[kMedium] - medium) > 0.03f) continue;
    const float d = norm(h.target - target);
    if (d < tolerance) tolerance = d, best = i;
  }
  return best;
}

int Palette::mix(const Color& target, const Mixture& recipe, double volume, int folds, bool transparent) {
  // The tints lie in order, as painters laid them: the lights in the left column, then the halftones, the darks at the right.
  const size_t column = size_t(std::clamp(int((0.80f - target.x) / 0.52f * kColumns), 0, kColumns - 1));
  size_t slot = column;
  for (size_t i = column; i < heaps_.size(); i += kColumns)
    if (heaps_[i].used < heaps_[slot].used || (heaps_[i].used == heaps_[slot].used && heaps_[i].last < heaps_[slot].last)) slot = i;
  Heap& h = heaps_[slot];
  if (h.used) {
    const Mixture rest = h.lump.volumes();
    for (int c = 0; c < kComponents; ++c) scrapedOff[c] += rest[c];
  }
  h.lump.clear();
  volume = std::clamp(4 * volume, 6e-8, 6e-6);
  // Its mean height over the square is a twelfth of the width; heaped up, the middle is about a quarter as high as wide.
  h.lump.cell = std::clamp(float(std::cbrt(volume * 12)) / Lump::kSide, 4e-4f, 0.95f * kPitch / Lump::kSide);
  h.target = target, h.recipe = recipe, h.folds = folds, h.transparent = transparent, h.used = true, ++h.filling, h.last = ++clock_;
  add(h, volume);
  ++mixed;
  return int(slot);
}

std::array<Mixture, kLoadSamples> Palette::load(int pile, float width, double volume, uint64_t seed, Spot& from) {
  Heap& h = heaps_[size_t(pile)];
  const double there = sum(h.lump.volumes());
  if (there < 1.2 * volume) add(h, 3 * volume), ++topped;
  h.last = ++clock_, from = {pile, h.filling};
  Rng rng(seed);
  const float a = 2 * kPi * rng.unit(), half = std::min(0.5f * width / h.lump.cell, 0.33f * Lump::kSide);
  const float cx = Lump::kSide * (0.5f + 0.12f * rng.uniform()), cy = Lump::kSide * (0.5f + 0.12f * rng.uniform());
  std::array<Mixture, kLoadSamples> out;
  for (int i = 0; i < kLoadSamples; ++i) {
    const float u = (2 * i + 1.f) / kLoadSamples - 1;
    Mixture m{};
    h.lump.take(cx + u * half * std::cos(a), cy + u * half * std::sin(a), 1.3f, volume / kLoadSamples, m);
    const double s = sum(m);
    for (int c = 0; c < kComponents; ++c) onBrushes[c] += m[c], out[size_t(i)][c] = s > 0 ? float(m[c] / s) : h.recipe[c];
  }
  return out;
}

void Palette::putBack(const Spot& to, const std::array<Mixture, kLoadSamples>& paint, double volume) {
  if (to.pile < 0) return;
  Heap& h = heaps_[size_t(to.pile)];
  const bool same = h.filling == to.filling;  // else its pile is gone: the paint goes into the rag
  const int n = Lump::kSide;
  for (int i = 0; i < kLoadSamples; ++i)
    for (int c = 0; c < kComponents; ++c) {
      const float v = float(paint[size_t(i)][c] * volume / kLoadSamples);
      onBrushes[c] -= v;
      if (!same) {
        scrapedOff[c] += v;
        continue;
      }
      const int x0 = n / 2 - kLoadSamples / 2 + i;  // wiped off on the top of the pile, eight strips side by side
      for (int y = n / 4; y < 3 * n / 4; ++y) h.lump.at(x0, y, Lump::kLayers - 1)[c] += v / (n / 2 * h.lump.cell * h.lump.cell);
    }
}

Mixture Palette::onBoard() const {
  Mixture m{};
  auto more = [&](const Lump& l) {
    const Mixture v = l.volumes();
    for (int c = 0; c < kComponents; ++c) m[c] += v[c];
  };
  for (const Lump& b : beads_) more(b);
  for (const Heap& h : heaps_) more(h.lump);
  return m;
}

Canvas Palette::emptyBoard(const PaintSet& paints, uint64_t seed) {
  Canvas board(750, 1000, 4e-4f, paints);
  board.prepareSupport("board", false, seed);
  return board;
}

void Palette::draw(Canvas& board) const {
  auto lay = [&](const Lump& l, float x, float y) {
    const int n = Lump::kSide;
    const float half = 0.5f * n * l.cell;
    const int x0 = std::max(0, int((x - half) / board.pixel)), x1 = std::min(board.w - 1, int((x + half) / board.pixel));
    const int y0 = std::max(0, int((y - half) / board.pixel)), y1 = std::min(board.h - 1, int((y + half) / board.pixel));
#pragma omp parallel for schedule(dynamic, 4)
    for (int j = y0; j <= y1; ++j)
      for (int i = x0; i <= x1; ++i) {
        const float u = (i * board.pixel - x + half) / l.cell - 0.5f, v = (j * board.pixel - y + half) / l.cell - 0.5f;
        const int a = int(std::floor(u)), b = int(std::floor(v));
        const size_t q = board.index(i, j);
        for (int z = 0; z < Lump::kLayers; ++z) {  // layer over layer, as films
          Mixture m{};
          for (int k = 0; k < 4; ++k) {
            const int s = a + (k & 1), t = b + (k >> 1);
            if (s < 0 || t < 0 || s >= n || t >= n) continue;
            const float w = (k & 1 ? u - a : 1 - u + a) * (k >> 1 ? v - b : 1 - v + b);
            const Mixture& f = l.at(s, t, z);
            for (int c = 0; c < kComponents; ++c) m[c] += w * f[c];
          }
          const float h = m.total();
          if (h < 1e-8f) continue;
          Spectrum r;
          filmReflectance(board.paints, m.v, board.base[q].v, r.v);
          board.base[q] = r, board.relief[q] += h, board.oil[q] = 0.75f;
        }
      }
  };
  for (size_t t = 0; t < beads_.size(); ++t) {
    float x, y;
    beadPlace(int(t), x, y), lay(beads_[t], x, y);
  }
  for (int i = 0; i < kPiles; ++i)
    if (heaps_[size_t(i)].used) lay(heaps_[size_t(i)].lump, kLeft + kPitch * (i % kColumns) + 0.01f, kTop + kPitch * (i / kColumns));
}
