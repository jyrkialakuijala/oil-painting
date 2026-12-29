// The painter: looks at the photograph, plans one stroke at a time, tries it, and wipes it off if it does not help.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "canvas.h"
#include "judge.h"
#include "mixing.h"
#include "palette.h"
#include "scales.h"
#include "style.h"
#include "tools.h"

struct Scene {
  ColorImage target;    // Oklab, already seen as a painter sees it (paintable range, quiet background)
  Plane importance;     // 0..1: how much finish a place gets
  Plane subject;        // 0 background .. 1 sitter
  Image<uint8_t> order; // which thing lies before which: 0 the farthest; painted from far to near
  int layers = 1;
  Plane cover;          // 0..1: thin things of the sitter that stand before the background (single hairs, a spectacle frame, an earring, glints)
  ColorImage over;      // and their colours
  ColorImage whole;     // the target with them on it
};
// photo: encoded sRGB; masks: importance, subject (r, g), order (b, as number / 255). `depth` 0..1: strength of the pictorial means of depth.
Scene lookAt(const ColorImage& photo, const ColorImage& masks, const PaintSet& paints, float depth, const Style& style, const Plane& lamp = Plane(),
             const ColorImage& over = ColorImage(), const Plane& cover = Plane());

struct Pass {
  std::string name;
  Tool tool = Tool::flat;
  float width = 0.01f;         // m
  float length = 6;            // longest stroke, in widths
  float thickness = 1e-4f;     // m
  float medium = 0.2f;         // fraction
  float threshold = 0.03f;     // Oklab error that calls for a stroke
  float finish = 0;            // places of less importance are left alone
  int rounds = 1;
  uint32_t pigments = 0;       // 0: all
  enum Kind { opaque, value, glaze, light, draw, smooth, scrape } kind = opaque;
  float background = 1;        // probability of a stroke in the background
  float sitter = 1;            // and on the sitter
  int layer = -1;              // only this thing, over all that is farther; -1: everything
  bool under = false;          // the nearer things are not there yet: strokes may run on under them
  bool wet = false;            // a smoothing pass follows before this coat sets
  bool coat = false;           // a first coat: goes wherever the ground is still bare, and stays
  bool over = false;           // only the thin things that stand before the finished background, each along its own middle
  float share = 1;             // of the strokes that are paid for
  int scale = -1;              // number of its brush in the plan of scales; -1: it goes everywhere
};

struct Record {
  int pass;
  Stroke stroke;
};

class Painter {
 public:
  Painter(Canvas& canvas, const Scene& scene, const Mixer& mixer, const Style& style, uint64_t seed);
  std::vector<Pass> layers(const std::string& knife) const;
  void tone(const std::vector<std::pair<std::string, float>>& recipe, float thickness, float medium);
  // Before the pass `next`: decides again, from what is on the canvas now and with the `paid` strokes that are left, which of
  // the coming brushes works where on the sitter, and sets the shares of their passes by that (their sum stays).
  void decide(std::vector<Pass>& passes, size_t next, size_t paid);
  const ScalePlan& scales() const { return scales_; }
  void run(const Pass& pass, size_t quota);  // makes at most `quota` strokes
  // Called after about every `every` strokes (between strokes), and after each pass.
  std::function<void(const std::string& pass, size_t strokes)> watch;
  size_t every = 0;
  float eye = 0.1f;    // weight of the layered judge (judge.h) against the plain colour difference; 0 turns it off
  float patience = 0.05f;  // a brush is put away when fewer than this share of the tries help
  float lamp = 0.5f;  // how much of the shading of its own relief the painter sees while it judges

  std::vector<Record> records;
  size_t tried = 0;
  float error() const;  // 3-norm of the Oklab distance to the target, weighted by importance
  const Palette& palette() const { return palette_; }
  const std::map<uint64_t, Pile>& piles() const { return piles_; }

 private:
  struct Plan {
    bool good = false;
    Palette::Spot spot, secondSpot, lightSpot;  // where the paint of the brush was taken
    std::array<Mixture, kLoadSamples> taken, secondTaken, lightTaken;
    double volume = 0, secondVolume = 0;  // m^3
    int folds = 6;
    Stroke stroke[5];
    int candidates = 0;
    uint64_t pile = 0, light = 0, second = 0;  // light, second: the paints of a double-loaded brush, 0 if none
    Request request, lightRequest, secondRequest;
    Judge::Taste taste;
    int x0, y0, x1, y1;
    std::vector<std::pair<size_t, Color>> changed;  // what is seen after the stroke
  };
  float promise(const Pass& pass, int cx, int cy, int cell) const;  // what a stroke in this cell may gain
  Plan plan(const Pass& pass, int passIndex, int cx, int cy, int cell, uint64_t seed) const;
  void execute(const Pass& pass, Plan& p, Undo& undo, int& used);
  void refreshSeen();
  Color seenAt(int x, int y) const;  // Oklab of the painting as it stands on the easel, relief included
  Canvas& canvas_;
  const Scene& scene_;
  const Mixer& mixer_;
  const Judge judge_;
  const Style style_;
  uint64_t seed_;
  Palette palette_;
  int passes_ = 0;
  ColorImage seen_;   // the painting now, Oklab in even light
  ColorImage goal_;   // the target at the scale of the brush
  Plane angle_;       // stroke direction
  // The background is painted once, dilated into the place of the sitter, and is finished when the first thing before it
  // begins: from then on no stroke starts on it or crosses it, and what lies there is what the painter wants there.
  enum Zone : uint8_t { finished, work, hidden };  // hidden: will be covered, not judged
  bool bare(const Pass& pass, int x, int y) const { return canvas_.film[canvas_.index(x, y)] < 0.25f * pass.thickness; }
  void measure();
  std::vector<Image<uint8_t>> area_;  // for each thing, its zones: measured once, before any colour
  void layOut(const Pass& pass, float width);
  Image<uint8_t> zone_;
  ColorImage target_;  // the scene's target; on the finished background the painting itself
  Plane ridges_;       // for scraping: how far dry paint stands above its neighbourhood, m
  ColorImage wish_;    // what strokes are judged by in this pass
  bool backgroundDone_ = false;
  float lightsFrom_ = 0.70f;  // Oklab lightness from which thick lights are set
  ColorImage goalFor(const Pass& pass, float width) const;
  ScalePlan scales_;
  std::vector<double> reserved_;       // strokes by pass
  std::map<float, ColorImage> goals_;  // of the sitter, by width of the brush
  bool wanted(const Pass& pass, int x, int y) const {  // by the plan of scales
    return pass.scale < 0 || scales_.brushes.at(x / ScalePlan::kCell, y / ScalePlan::kCell) >> pass.scale & 1;
  }
  Plane texture_;     // strength of lightness texture finer than the brush
  std::map<uint64_t, Pile> piles_;  // recipes that are known, by colour
};
