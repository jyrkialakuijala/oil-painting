#include "paint.h"

#include <algorithm>
#include <cstdlib>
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
  if (palette.find(',') != std::string::npos) {  // the tubes themselves
    std::vector<std::string> names;
    std::istringstream list(palette);
    for (std::string n; std::getline(list, n, ',');) {
      const size_t from = n.find_first_not_of(' ');
      if (from != std::string::npos) names.push_back(n.substr(from, n.find_last_not_of(' ') + 1 - from));
    }
    return names;
  }
  if (palette == "zorn") return {"Titanium White", "Yellow Ochre", "Pyrrole Red", "Carbon Black"};
  if (palette == "earth")
    return {"Titanium White", "Yellow Ochre", "Raw Sienna", "Burnt Sienna", "Red Oxide", "Raw Umber", "Burnt Umber",
            "Ultramarine Blue", "Carbon Black"};
  if (palette == "full")
    return {"Titanium White", "Hansa Yellow Opaque", "Yellow Ochre", "Raw Sienna", "Burnt Sienna", "Red Oxide",
            "Pyrrole Red", "Quinacridone Crimson", "Ultramarine Blue", "Cerulean Blue", "Chromium Oxide Green",
            "Phthalo Green (Blue Shade)", "Raw Umber", "Burnt Umber", "Carbon Black"};
  // Period palettes, in the order in which Honthorst's palette of 1648 has them: white, ochre, vermilion, red ochre, lake,
  // umber, black. Lead white, lead-tin yellow, vermilion, red lake, smalt and bone black are estimates, not measurements.
  if (palette == "rembrandt")
    return {"Lead White", "Lead-Tin Yellow", "Yellow Ochre", "Vermilion", "Red Oxide", "Burnt Sienna", "Red Lake", "Raw Umber",
            "Burnt Umber", "Smalt", "Bone Black"};
  if (palette == "vermeer")
    return {"Lead White", "Lead-Tin Yellow", "Yellow Ochre", "Raw Sienna", "Vermilion", "Red Oxide", "Burnt Sienna", "Red Lake",
            "Ultramarine Blue", "Raw Umber", "Burnt Umber", "Bone Black"};
  throw std::runtime_error("unknown palette: " + palette + " (full, earth, zorn, rembrandt, vermeer, or tubes with commas between them)");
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
  bool headed = false;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<std::string> cells;
    std::stringstream s(line);
    for (std::string cell; std::getline(s, cell, ',');) cells.push_back(cell);
    if (!headed) {  // the bands of the table must be those of the engine
      bool good = cells.size() == 1 + 2 * kBands && cells[0] == "name";
      for (int i = 0; good && i < 2 * kBands; ++i) good = cells[size_t(i) + 1] == (i < kBands ? "K" : "S") + std::to_string(400 + 20 * (i % kBands));
      if (!good) throw std::runtime_error(csv + ": the head must be name,K400,K420..K700,S400..S700");
      headed = true;
      continue;
    }
    const auto place = std::find(names.begin(), names.end(), cells[0]);
    if (place == names.end()) continue;
    const size_t n = size_t(place - names.begin());
    if (found[n] || cells.size() != 1 + 2 * kBands) throw std::runtime_error(csv + ": " + cells[0] + (found[n] ? " is there twice" : " does not have 32 values"));
    for (int i = 0; i < 2 * kBands; ++i) {
      const std::string& cell = cells[size_t(i) + 1];
      char* end = nullptr;
      const float v = std::strtof(cell.c_str(), &end);
      // By value and not with isfinite: the build uses -ffast-math. A little below 0 is noise of the measurement.
      if (cell.empty() || *end || !(v > -1.f && v < 1e4f)) throw std::runtime_error(csv + ": bad number '" + cell + "' for " + cells[0]);
      (i < kBands ? p.K[n][i] : p.S[n][i - kBands]) = std::max(0.f, v) * kWhiteScattering;
    }
    found[n] = true;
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
