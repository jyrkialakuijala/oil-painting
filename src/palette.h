// The palette as matter: tubes squeeze beads of paint on the rim of a board, the knife cuts lumps from them and folds
// them into piles, and brushes take paint off the top of the piles. Every lump is a block of columns with layers, so a
// pile that is folded only a few times has lamellae of its tube colours, and a brush picks up what lies where it touches.
#pragma once
#include <algorithm>
#include <array>
#include <string>
#include <vector>

#include "canvas.h"
#include "mixing.h"
#include "tools.h"

class Lump {
 public:
  static constexpr int kSide = 20, kLayers = 8;
  float cell = 1.5e-3f;                       // m
  std::vector<Mixture> part;                  // thickness of each component in a voxel, m; layer 0 lies on the board
  Lump() : part(size_t(kSide) * kSide * kLayers) { clear(); }
  void clear() { std::fill(part.begin(), part.end(), Mixture{}); }
  Mixture& at(int x, int y, int z) { return part[(size_t(y) * kSide + x) * kLayers + z]; }
  const Mixture& at(int x, int y, int z) const { return part[(size_t(y) * kSide + x) * kLayers + z]; }
  Mixture volumes() const;                    // of each component, m^3
  // Baker's map: the knife presses the pile to twice its length and half its height, and folds one half over the other.
  // It takes only the strip under the blade, rows `from` .. `to`: what lies beside it stays as it is.
  void fold(bool alongX, bool flip, int from = 0, int to = kSide);
  void mound(uint64_t seed);                  // the finished pile is heaped up: high in the middle, with marks of the knife
  // Takes up to `volume` (m^3) from the top around a place; adds it to `into`. Returns the volume taken.
  double take(float x, float y, float radius, double volume, Mixture& into);
};

class Palette {
 public:
  static constexpr int kColumns = 6, kRows = 8, kPiles = kColumns * kRows;
  Palette(const PaintSet& paints, uint64_t seed);
  struct Spot {                               // a pile and which of its fillings it was
    int pile = -1;
    uint32_t filling = 0;
  };
  // A pile of nearly this colour (Oklab, within `tolerance`) and medium, if there is one on the board.
  int find(const Color& target, float medium, float tolerance, bool transparent) const;
  // Mixes a pile with the knife, in place of the one that was not used for the longest time.
  int mix(const Color& target, const Mixture& recipe, double volume, int folds, bool transparent);
  // Loads a tool of `width` (m) with `volume` (m^3): the paint found at kLoadSamples places across it, as fractions.
  std::array<Mixture, kLoadSamples> load(int pile, float width, double volume, uint64_t seed, Spot& from);
  void putBack(const Spot& to, const std::array<Mixture, kLoadSamples>& paint, double volume);  // a try that was wiped off
  void draw(Canvas& board) const;             // the board with all that lies on it, 0.30 m x 0.40 m
  static Canvas emptyBoard(const PaintSet& paints, uint64_t seed);

  size_t mixed = 0, topped = 0, squeezed = 0;  // piles mixed, piles added to, times that a tube was squeezed
  Mixture fromTubes{}, onBrushes{}, scrapedOff{};  // volumes of each component, m^3
  Mixture onBoard() const;

 private:
  struct Heap {
    Lump lump;
    Color target;
    Mixture recipe{};
    int folds = 6;
    bool transparent = false, used = false;
    uint32_t filling = 0;
    uint64_t last = 0;
  };
  void add(Heap& h, double volume);
  void cut(int tube, double volume, Lump& to, int corner);
  const PaintSet& paints_;
  std::vector<Heap> heaps_;
  std::vector<Lump> beads_;                   // one for each tube
  uint64_t clock_ = 0, seed_;
};
