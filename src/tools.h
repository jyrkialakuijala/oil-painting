// Brush and palette knife. A stroke is a path with a tool, a load of paint and a hand (pressure, angle).
#pragma once
#include <cstdint>
#include <vector>

#include "canvas.h"

constexpr int kLoadSamples = 8;  // places across a brush whose paint is followed

enum class Tool { flat, filbert, round, soft, knife };

struct Point {
  float x, y;
};
struct Stroke {
  Tool tool = Tool::flat;
  std::vector<Point> path;  // pixels, about one step of 0.5 pixel apart
  float width = 10;         // pixels
  float thickness = 1e-4f;  // m, film that a full tool lays down
  float reach = 200;        // pixels of path that the load lasts for
  Mixture recipe{};         // fractions, sum 1
  Mixture second{};         // for a double-loaded brush: other tufts carry this paint; streaks (hair, cloth, water)
  std::vector<Mixture> load;  // paint found at even places across the tool, fractions; empty: `recipe` everywhere
  bool streaked = false;
  bool clean = false;       // a clean tool, without paint: smooths what is wet (a knife levels it, a soft brush blends it)
  bool scrape = false;      // a clean knife that shaves the ridges off dry paint, `thickness` below their mean level at most
  uint64_t seed = 1;
};

// Remembers pixels before their first change, so that a stroke that does not help can be wiped off.
class Undo {
 public:
  struct Saved {
    size_t q;
    float film, relief;
    Mixture wet;
  };
  std::vector<Saved> saved;
  void begin(size_t pixels) {
    if (stamp_.size() != pixels) stamp_.assign(pixels, 0), id_ = 0;
    if (++id_ == 0) std::fill(stamp_.begin(), stamp_.end(), 0u), id_ = 1;
    saved.clear();
  }
  void touch(const Canvas& c, size_t q) {
    if (stamp_[q] == id_) return;
    stamp_[q] = id_;
    saved.push_back({q, c.film[q], c.relief[q], c.wet[q]});
  }
  void restore(Canvas& c) const {
    for (const Saved& s : saved) c.wet[s.q] = s.wet, c.film[s.q] = s.film, c.relief[s.q] = s.relief;
  }

 private:
  std::vector<uint32_t> stamp_;
  uint32_t id_ = 0;
};

// Points at equal steps (pixels) along a smooth (Catmull-Rom) curve through the control points.
std::vector<Point> smoothPath(const std::vector<Point>& control, float step);

// Makes the stroke. Returns the paint left by the tool minus the paint picked up, in m * pixel (volume / pixel area).
double apply(Canvas& canvas, const Stroke& stroke, Undo& undo);
