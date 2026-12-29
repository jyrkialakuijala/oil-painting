// What to paint with which brush. A brush gets a goal without the features that are too thin for it: a median takes them
// away and leaves what surrounds them, while the edges of larger forms stay sharp. (A blur would smear a spectacle frame
// into the skin beside it.) Which places a brush works on is the solution of an optimization: error against strokes.
#pragma once
#include <cstdint>
#include <vector>

#include "image.h"

// Median by channel over a disc of `diameter` pixels. A pixel counts only for places of its own group; group 255 counts
// nowhere. `ask`: the group whose median is wanted at each place. Where none is in reach the result has x = -1.
// A line much thinner than 0.4 diameters disappears.
ColorImage medianWithin(const ColorImage& in, const Image<uint8_t>& group, const Image<uint8_t>& ask, float diameter);

struct Brush {
  float width;   // pixels
  float length;  // of its longest stroke, in widths
};
struct ScalePlan {
  static constexpr int kCell = 4;      // pixels
  Image<uint16_t> brushes;             // for each cell, bit j: brush j paints there
  std::vector<double> strokes;         // how many strokes each brush needs
  Image<float> demand[16];             // the same by cell
};
// state[0] is the painting as it is, state[j + 1] the goal of brush j (from large to small). For each cell the
// cheapest sequence of brushes is a shortest path: going from state i to state j + 1 costs the strokes that cover what differs.
// It ends where the cost of the strokes and `price` times the error that stays are least; the price is found by bisection so that
// all of it takes `budget` strokes. `available`: for each cell, which brushes may come there. `weight`: importance of the errors at each pixel, 0: not to be painted.
ScalePlan decideScales(const ColorImage& target, const std::vector<ColorImage>& state, const std::vector<Brush>& brushes, const Image<uint16_t>& available, const Plane& weight, double budget);
