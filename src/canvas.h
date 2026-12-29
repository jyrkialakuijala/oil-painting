// The painting as an object: the support, the dry paint (relief and reflectance) and the wet film on top.
#pragma once
#include <string>
#include <vector>

#include "image.h"
#include "paint.h"

struct Canvas {
  int w, h;
  float pixel;                  // pixel pitch, m
  const PaintSet& paints;
  std::vector<Mixture> wet;     // wet film, thickness of each component, m
  std::vector<float> film;      // its total thickness, m
  std::vector<float> relief;    // height of the dry surface, m
  std::vector<float> support;   // height of the primed support alone, m: no scraper goes below it
  std::vector<Spectrum> base;   // reflectance of all that is dry, inside the binder
  std::vector<float> oil;       // oil richness of the dry surface, 0 lean (matte) .. 1 fat (glossy)

  Canvas(int w, int h, float pixel, const PaintSet& paints);
  size_t index(int x, int y) const { return size_t(y) * w + x; }
  Color colorAt(size_t q) const {  // appearance in Oklab in even light
    return oklab(filmColor(paints, wet[q].v, base[q].v, colorWeights()));
  }
  // linen, cotton or board, with its priming. `primed` false leaves sized raw cloth (or wood) in view.
  void prepareSupport(const std::string& kind, bool primed, uint64_t seed);
  // Levelling of the wet paint: flow down the surface slope above the yield slope; oil makes it fluid.
  void settle(int steps);
  // The wet film dries: its light, with lateral scattering inside the film, goes to `base`, its body to `relief`.
  void level(int steps);     // settle for a time: `steps` steps of a pixel of 2e-4 m, more on a finer grid
  void dry(bool solvent = false);
  double wetVolume() const;  // m^3
};
