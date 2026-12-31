// The painter: looks at the photograph, plans one stroke at a time, tries it, and wipes it off if it does not help.
#pragma once
#include <array>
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

// A stroke that was thought out beforehand: a hair from its root to its tip, a touch in an eye. It is made as it is.
struct DrawnStroke {
  int group = 1;           // strokes of a group are made in one pass
  Tool tool = Tool::rigger;
  float width = 2;         // pixels
  float thickness = 4e-5f; // m
  float medium = 0.35f;
  float cover = 1;         // below 1 the colour is mixed towards what is there
  bool own = true;         // false: the colour of the target under it
  float shift = 0;         // lighter or darker than that, Oklab
  Color colour;            // encoded sRGB of the photograph; in a scene Oklab as the painter sees it
  std::vector<Point> path; // pixels
};
enum DrawnGroup { kHeadHair = 1, kEyes, kLooseHair, kGlow, kDrawnGroups };

struct Scene {
  ColorImage target;    // Oklab, already seen as a painter sees it (paintable range, quiet background)
  Plane importance;     // 0..1: how much finish a place gets
  Plane subject;        // 0 background .. 1 sitter
  Image<uint8_t> order; // which thing lies before which: 0 the farthest; painted from far to near
  int layers = 1;
  Plane cover;          // 0..1: thin things of the sitter that stand before the background (single hairs, a spectacle frame, an earring, glints)
  ColorImage over;      // and their colours
  ColorImage whole;     // the target with them on it
  Plane loose;          // the part of the cover that has no drawn strokes: brushes look for their own way there
  std::vector<DrawnStroke> drawn;
  Plane form{}, detail{};   // m: how high the paint shall stand, in stiff paste under the colour, and as details in their own colour; may be empty
  Plane weave{};        // 0..1: painted so thinly that the cloth stays in view; may be empty
};
// photo: encoded sRGB; masks: importance, subject (r, g), order (b, as number / 255). `depth` 0..1: strength of the pictorial means of depth.
Scene lookAt(const ColorImage& photo, const ColorImage& masks, const PaintSet& paints, float depth, const Style& style, const Plane& lamp = Plane(),
             const ColorImage& over = ColorImage(), const Plane& cover = Plane(),
             const Plane& loose = Plane(), const std::vector<DrawnStroke>& drawn = {});

struct Pass {
  std::string name;
  Tool tool = Tool::flat;
  float width = 0.01f;         // m
  float length = 6;            // longest stroke, in widths
  float thickness = 1e-4f;     // m
  float medium = 0.2f;         // fraction
  float threshold = 0.03f;     // Oklab error that calls for a stroke
  float finish = 0;            // places of less importance are left alone
  float least = 0;             // the same, whatever the style: for the eyes, the nose and the mouth alone
  int rounds = 1;
  uint32_t pigments = 0;       // 0: all
  enum Kind { opaque, value, glaze, light, draw, smooth, scrape, build } kind = opaque;
  float background = 1;        // probability of a stroke in the background
  float sitter = 1;            // and on the sitter
  int layer = -1;              // only this thing, over all that is farther; -1: everything
  bool under = false;          // the nearer things are not there yet: strokes may run on under them
  bool wet = false;            // a smoothing pass follows before this coat sets
  bool coat = false;           // a first coat: goes wherever the ground is still bare, and stays
  bool over = false;           // only the thin things that stand before the finished background, each along its own middle
  bool across = false;         // smudging: over the bands of a gradient, not along them
  bool detail = false;         // build: the details, in the colours of the picture; else the form, in the colours of the dead colour
  bool fill = false;           // build: a knife with little paint fills the hollows up to the form
  bool dabs = false;           // touches side by side over all, off in hue by the style; not only where something is wrong
  bool contour = false;        // draw: lines of one colour along the edges, on top
  int drawn = 0;               // the strokes of this DrawnGroup, as they are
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
  float side = -1;    // the lamp is at the upper left (-1) or the upper right (+1)
  float lamp = 0.5f;  // how much of the shading of its own relief the painter sees while it judges

  std::vector<Record> records;
  size_t tried = 0;
  // m^3, without the toned ground: what the strokes that stayed laid down of each component, and the oil that their brushes
  // took from the dipper. The rest of what the brushes took is wiped out of them after the stroke.
  std::array<double, kComponents> onCanvas{};
  double fromDipper = 0;
  float lacking() const;  // m: 3-norm of what the form lacks in height or has too much, over the places where it shall rise
  float error() const;  // 3-norm of the Oklab distance to the target, weighted by importance
  const Palette& palette() const { return palette_; }
  const std::map<uint64_t, Pile>& piles() const { return piles_; }

 private:
  struct Plan {
    bool good = false;
    Palette::Spot spot, secondSpot, lightSpot;  // where the paint of the brush was taken
    std::array<Mixture, kLoadSamples> taken, secondTaken, lightTaken;
    double volume = 0, secondVolume = 0;  // m^3
    double dipper[5] = {};                // m^3 of oil from the dipper, for each way to make the stroke
    std::array<double, kComponents> laid{};  // m^3 of each component that the canvas gained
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
  Plan planDrawn(int passIndex, const DrawnStroke& d, uint64_t seed) const;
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
  ColorImage bare_;  // the canvas as it was before the first thin thing was set on the background
  ColorImage goal_;   // the target at the scale of the brush
  Plane angle_;       // stroke direction
  // The background is painted once, dilated into the place of the sitter, and is finished when the first thing before it
  // begins: from then on no stroke starts on it or crosses it, and what lies there is what the painter wants there.
  enum Zone : uint8_t { finished, work, hidden };  // hidden: will be covered, not judged
  float thinned(int x, int y) const { return scene_.weave.d.empty() ? 0.f : scene_.weave.clamped(x, y); }
  bool bare(const Pass& pass, int x, int y) const { return canvas_.film[canvas_.index(x, y)] < 0.25f * (1 - 0.88f * thinned(x, y)) * pass.thickness; }
  void measure();
  std::vector<Image<uint8_t>> area_;  // for each thing, its zones: measured once, before any colour
  void layOut(const Pass& pass, float width);
  Image<uint8_t> zone_;
  Image<uint8_t> outside_;  // 1: background, farther from the contour than an edge may be soft
  ColorImage target_;  // the scene's target; on the finished background the painting itself
  Plane form_;         // for building: the height wanted, m, over all; start_ is what lay there before
  Plane start_, builtForm_, built_, lack_;
  bool builtDetail_ = false;
  void findLack(float width);
  ColorImage tint_;    // and the colour of the paste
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
