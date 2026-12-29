#include "paint.h"

#include <fstream>
#include <sstream>
#include <stdexcept>

int PaintSet::find(const std::string& name) const {
  for (int i = 0; i < count(); ++i)
    if (names[i] == name) return i;
  return -1;
}
float PaintSet::opacity(int i) const {
  float s = 0;
  for (float f : S[i].v) s += f;
  return s / kBands / kWhiteScattering;
}

std::vector<std::string> paletteByName(const std::string& palette) {
  if (palette == "zorn") return {"Titanium White", "Yellow Ochre", "Pyrrole Red", "Carbon Black"};
  if (palette == "earth")
    return {"Titanium White", "Yellow Ochre", "Raw Sienna", "Burnt Sienna", "Red Oxide", "Raw Umber", "Burnt Umber",
            "Ultramarine Blue", "Carbon Black"};
  if (palette == "full")
    return {"Titanium White", "Hansa Yellow Opaque", "Yellow Ochre", "Raw Sienna", "Burnt Sienna", "Red Oxide",
            "Pyrrole Red", "Quinacridone Crimson", "Ultramarine Blue", "Cerulean Blue", "Chromium Oxide Green",
            "Phthalo Green (Blue Shade)", "Raw Umber", "Burnt Umber", "Carbon Black"};
  // Period palettes. Not measured, so replaced: red lake by quinacridone crimson, lead-tin yellow by opaque Hansa yellow.
  if (palette == "rembrandt")
    return {"Titanium White", "Yellow Ochre", "Raw Sienna", "Burnt Sienna", "Red Oxide", "Quinacridone Crimson", "Raw Umber",
            "Burnt Umber", "Carbon Black"};
  if (palette == "vermeer")
    return {"Titanium White", "Hansa Yellow Opaque", "Yellow Ochre", "Raw Sienna", "Burnt Sienna", "Red Oxide", "Pyrrole Red",
            "Quinacridone Crimson", "Ultramarine Blue", "Chromium Oxide Green", "Raw Umber", "Burnt Umber", "Carbon Black"};
  throw std::runtime_error("unknown palette: " + palette + " (full, earth, zorn, rembrandt, vermeer)");
}

PaintSet loadPaints(const std::string& csv, const std::vector<std::string>& names) {
  if (names.empty() || int(names.size()) > kMedium) throw std::runtime_error("a palette holds 1 to 15 pigments");
  std::ifstream in(csv);
  if (!in) throw std::runtime_error("cannot read " + csv);
  PaintSet p;
  p.names = names;
  for (int c = 0; c < kComponents; ++c) p.K[c] = p.S[c] = flatSpectrum(0);
  std::vector<bool> found(names.size());
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream s(line);
    std::string cell;
    std::getline(s, cell, ',');
    for (size_t n = 0; n < names.size(); ++n) {
      if (names[n] != cell) continue;
      for (int i = 0; i < 2 * kBands; ++i) {
        if (!std::getline(s, cell, ',')) throw std::runtime_error("short row for " + names[n] + " in " + csv);
        (i < kBands ? p.K[n][i] : p.S[n][i - kBands]) = std::max(0.f, std::stof(cell)) * kWhiteScattering;
      }
      found[n] = true;
      break;
    }
  }
  for (size_t n = 0; n < names.size(); ++n)
    if (!found[n]) throw std::runtime_error("no pigment named " + names[n] + " in " + csv);
  // Linseed oil: nearly clear, yellow by absorption in the blue (an Urbach tail), almost no scattering.
  for (int i = 0; i < kBands; ++i) {
    p.K[kMedium][i] = 900.f * std::exp(-float(20 * i) / 45.f);
    p.S[kMedium][i] = 10.f;
  }
  return p;
}
