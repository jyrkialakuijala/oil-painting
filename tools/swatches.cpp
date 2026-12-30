// swatches: the same strokes with each brush, to judge the model of the brushes by eye. swatches data/pigments.csv out.png [raking]
#include <cstdio>
#include <cstdlib>

#include "canvas.h"
#include "render.h"
#include "rng.h"
#include "tools.h"

int main(int argc, char** argv) {
  if (argc < 3) return std::puts("swatches data/pigments.csv out.png [raking]"), 1;
  const PaintSet paints = loadPaints(argv[1], paletteByName("full"));
  const int row = 250, w = 1900;
  const Tool tools[] = {Tool::flat, Tool::filbert, Tool::round, Tool::soft, Tool::knife, Tool::rigger, Tool::fan};
  const int rows = sizeof tools / sizeof *tools;
  Canvas canvas(w, row * rows, 2e-4f, paints);
  canvas.prepareSupport("linen", true, 3);
  auto paint = [&](const char* a, float x, const char* b, float oil) {
    Mixture m{};
    m[paints.find(a)] = (1 - oil) * x, m[paints.find(b)] += (1 - oil) * (1 - x), m[kMedium] = oil;
    return m;
  };
  Undo undo;
  auto stroke = [&](Tool t, std::vector<Point> c, float width, float thickness, const Mixture& m, float load = 1.3f) {
    Stroke s;
    s.tool = t, s.path = smoothPath(c, 0.5f), s.width = width, s.thickness = thickness, s.recipe = m;
    s.reach = std::max(2 * width, load * 0.5f * s.path.size()), s.seed = uint64_t(c[0].x * 7 + c[0].y * 131 + width);
    undo.begin(canvas.wet.size());
    apply(canvas, s, undo);
  };
  for (int i = 0; i < rows; ++i) {
    const Tool t = tools[i];
    const float y = i * row, k = t == Tool::round ? 0.5f : 1.f;
    const float wide = t == Tool::rigger ? 0.12f : k;
    const Mixture blue = paint("Ultramarine Blue", 0.5f, "Titanium White", 0.2f), red = paint("Pyrrole Red", 0.6f, "Titanium White", 0.2f), pale = paint("Yellow Ochre", 0.3f, "Titanium White", 0.18f);
    stroke(t, {{40, y + 50}, {150, y + 48}, {330, y + 52}}, 46 * wide, 9e-5f, blue);                                            // straight
    stroke(t, {{40, y + 120}, {110, y + 100}, {180, y + 170}, {260, y + 190}, {330, y + 110}}, 40 * wide, 9e-5f, blue);          // a bend
    stroke(t, {{40, y + 215}, {90, y + 214}}, 34 * wide, 9e-5f, red), stroke(t, {{130, y + 215}, {150, y + 214}}, 34 * wide, 9e-5f, red);  // touches
    stroke(t, {{200, y + 222}, {330, y + 214}}, 12 * wide, 6e-5f, red);
    stroke(t, {{380, y + 40}, {640, y + 44}, {900, y + 38}}, 40 * wide, 7e-5f, red, 0.35f);                                      // runs dry
    for (int j = 0; j < 4; ++j) stroke(t, {{400, y + 95 + 24 * j}, {520, y + 90 + 24 * j}, {640, y + 97 + 24 * j}}, 34 * wide, 9e-5f, j & 1 ? pale : blue);  // wet in wet
    for (int j = 0; j < 7; ++j) stroke(t, {{700.f + 28 * j, y + 90}, {706.f + 28 * j, y + 150}, {690.f + 28 * j, y + 225}}, 7 * std::max(0.35f, wide), 4e-5f, blue);  // lines
    stroke(t, {{950, y + 50}, {1010, y + 160}, {1070, y + 60}, {1130, y + 170}, {1190, y + 60}, {1250, y + 180}}, 26 * wide, 9e-5f, pale);  // zigzag
    stroke(t, {{950, y + 215}, {1100, y + 205}, {1260, y + 222}}, 30 * wide, 2.4e-4f, pale);                                    // thick
    for (int j = 0; j < 12; ++j) stroke(t, {{1330.f + 11 * j, y + 40}, {1350.f + 13 * j, y + 110}, {1322.f + 15 * j, y + 225}}, 2.5f, 4e-5f, paint("Burnt Umber", 1, "Titanium White", 0.4f));  // hairs
    stroke(t, {{1580, y + 60}, {1700, y + 50}, {1860, y + 70}}, 70 * wide, 3e-5f, paint("Burnt Umber", 1, "Titanium White", 0.65f));  // fluid and thin
    stroke(t, {{1580, y + 170}, {1700, y + 160}, {1860, y + 180}}, 70 * wide, 1.3e-4f, paint("Phthalo Green", 0.15f, "Titanium White", 0.1f));  // stiff
  }
  canvas.level(2), canvas.dry();
  Light light;
  light.varnish = 0;
  if (argc > 3) light.elevation = 0.45f, light.ambient = 0.3f;
  writePng(argv[2], render(canvas, light));
}
