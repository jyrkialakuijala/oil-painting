// The painting as an object: the support, the dry paint (relief and reflectance) and the wet film on top.
#pragma once
#include <string>
#include <vector>

#include "image.h"
#include "paint.h"

// Estimates, set by eye and not measured. tests/test_painting.cpp holds the behaviour that follows from them.
constexpr float kYieldLean = 0.35f, kYieldFat = 0.02f;  // slope that stiff and fluid paint hold
constexpr float kStiffMedium = 0.15f, kFluidMedium = 0.75f;  // share of medium where paint begins to flow, and where it is fluid
constexpr float kFatMedium = 0.6f;                      // share of medium of a surface that is as fat as can be (oil = 1)
constexpr float kWashLoss = 0.4f;                       // share of the medium of a wash that is solvent and evaporates
constexpr float kWashOil = 0.2f;                        // oil richness that a wash leaves
constexpr float kHidingFilm = 1.5e-5f;                  // m: a film of this thickness decides 1 - 1/e of the gloss
constexpr float kThirst = 3e-5f;                        // m of oil that raw cloth or wood soaks up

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
  std::vector<float> thirst;    // oil that an unprimed support can still soak up, m; empty when it is primed

  Canvas(int w, int h, float pixel, const PaintSet& paints);
  size_t index(int x, int y) const { return size_t(y) * w + x; }
  Color colorAt(size_t q) const {  // appearance in Oklab in even light
    return oklab(filmColor(paints, wet[q].v, base[q].v, colorWeights()));
  }
  // linen, cotton or board, with its priming. `primed` false leaves sized raw cloth (or wood) in view.
  void prepareSupport(const std::string& kind, bool primed, uint64_t seed);
  // Levelling of the wet paint: flow down the surface slope above the yield slope; oil makes it fluid.
  void settle(int steps);
  void level(int steps);     // settle for a time: `steps` steps of a pixel of 2e-4 m, more on a finer grid
  // The wet film dries: its light, with lateral scattering inside the film, goes to `base`, its body to `relief`. Linseed oil
  // hardens by taking up oxygen and keeps its volume. `solvent`: a wash, of whose medium a part evaporates, and it stays lean.
  void dry(bool solvent = false);
  double wetVolume() const;  // m^3
};
