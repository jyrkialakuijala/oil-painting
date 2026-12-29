// The palette: finds which tube colours to mix, and how much of each, for a colour seen on the canvas.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "paint.h"

struct Request {
  Color target;           // Oklab
  float thickness;        // m, of the film as it will lie
  float medium;           // fraction of medium in the paint
  uint32_t allowed;       // bit mask of pigments
  Spectrum backing;       // reflectance under the film
};
struct Pile {
  Mixture recipe;
  Color got;              // Oklab, of that film over that backing
  float error;            // Oklab distance to the target
};

class Mixer {
 public:
  explicit Mixer(const PaintSet& paints, int most = 4);
  // Regularized Gauss-Newton in the fractions, then no more than `most` pigments: painters do not mix ten tubes.
  Pile mix(const Request& r) const;
  uint32_t allPigments() const { return (1u << paints_.count()) - 1; }
  uint32_t transparentPigments() const;
  uint32_t only(const std::vector<std::string>& names) const;  // those of the names that are on the palette

 private:
  Color colorOf(const Mixture& m, const Request& r) const;
  Pile refine(Mixture m, const Request& r, uint32_t allowed, int steps) const;
  const PaintSet& paints_;
  int most_;
  struct Known {
    Mixture recipe;
    Color masstone;
    uint32_t uses;
  };
  std::vector<Known> known_;
};
