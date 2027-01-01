// What kind of painting it shall be: the look of the goal, the freedom from the photograph, and the hand.
#pragma once
#include <stdexcept>
#include <string>

struct Style {
  std::string name = "classical";
  float freedom = 0.15f;    // 0: the photograph rules .. 1: it is a guideline; lines and textures stay, the rest is free
  float finest = 0.0f;      // no brush smaller than this, in widths of the canvas
  float brush = 1;          // scale of the brushes of the middle passes
  float body = 1;           // thickness of the paint
  float length = 1;         // length of the strokes
  float swirl = 0;          // 0: strokes follow the form .. 1: they flow in eddies
  float broken = 0;         // Oklab scatter of colour from stroke to stroke (broken colour)
  float chroma = 1;
  float contrast = 1;       // of lightness, about the middle
  float darkness = 0;       // sinks the background and the shadows (chiaroscuro)
  float wild = 0;           // 0: local colour .. 1: the hue follows the light (fauve)
  float skinSmooth = 1;     // finish of the face
  float relief = 0.5f;      // 0: one thickness .. 1: thin transparent shadows and sculptural lights
  float cool = 0;           // daylight: cooler lights and shadows
  bool dots = false;        // lights as small round dots (pointilles) and not as strokes
  bool glaze = true;
  float abstraction = 0.5f;  // how much more freely the background is painted than the sitter
  float modelling = 0.3f;    // 0: the light of the photograph .. 1: one lamp from the side models the form
  float warmth = 0;         // Oklab b added in the lights of the sitter: ochre in the flesh, and old varnish
  float unity = 0;          // 0: broken colour may go anywhere .. 1: the background has one hue, and only its tone varies
  float varnish = 0.35f;    // 0 none .. 1 a full gloss: deepens the darks
  int tubes = 4;            // most pigments in one mixture
  std::string palette = "full";
  // Ground: raw umber, burnt sienna, yellow ochre, white in the imprimatura, and its thickness in m.
  float ground[4] = {0.5f, 0.4f, 0.4f, 0};
  float groundThickness = 1.6e-5f;
  float groundBlack = 0;    // with white: a grey ground

  // Colour, Oklab. Added in the shadows and in the lights; a tint that everything is drawn towards; the key.
  float shadowA = 0, shadowB = 0, lightA = 0, lightB = 0;
  float tintA = 0, tintB = 0, tint = 0;
  float key = 0;            // added to the lightness
  // A background of its own instead of that of the photograph.
  float backL = 0.3f, backA = 0, backB = 0, back = 0;  // colour, and how far it takes over (0..1)
  float tiles = 0;          // 0..1: an ornament of tiles and rings on it
  // The hand.
  std::string tool;         // the brush that models: flat, filbert, round, soft or knife; empty: each where it is usual
  float slope = -0.8f;      // rad, direction of the hand at rest
  float parallel = 0;       // 0: strokes follow the form .. 1: all of them have the slope of the hand
  float halo = 0;           // 0..1: the strokes of the background run in rings around the head
  float oil = 0;            // more (or less) oil in the body colour, as a fraction
  float glazing = 1;        // share of the glazes
  float contour = 0;        // width of dark lines around the forms, in widths of the canvas; 0: none
  float contourFace = 1;    // how much finer they are in the face: 1 in a large face, less in a small one
  float contourL = 0.25f, contourA = 0, contourB = -0.03f;
  float dab = 0;            // width of touches that are set side by side over all, in widths of the canvas; 0: none
  float dabLength = 1.5f;   // in widths of the touch
  float touches = 1;        // share of the strokes that goes to them
  float divided = 0;        // Oklab: how far the colours of neighbouring touches lie apart; the eye mixes them
  float backBrush = 0;      // width of a last, smaller brush for the background, in widths of the canvas; 0: none
  bool deadColour = true;

  // Sets a value by its name; throws std::runtime_error for an unknown name or a bad value.
  void set(const std::string& key, const std::string& value);
};

inline void Style::set(const std::string& name_, const std::string& value) {
  if (name_ == "tool") {
    if (value != "flat" && value != "filbert" && value != "round" && value != "soft" && value != "knife") throw std::runtime_error("style: no such tool: " + value);
    tool = value;
    return;
  }
  if (name_ == "palette") {
    palette = value;
    return;
  }
  struct Item {
    const char* name;
    float* at;
    float least, most;
  };
  float dotted = dots, glazed = glaze, dead = deadColour, most = float(tubes);
  const Item items[] = {
      {"freedom", &freedom, 0, 1}, {"finest", &finest, 0, 0.05f}, {"brush", &brush, 0.2f, 4}, {"body", &body, 0.1f, 4}, {"length", &length, 0.1f, 4},
      {"swirl", &swirl, 0, 1}, {"broken", &broken, 0, 0.2f}, {"chroma", &chroma, 0, 3}, {"contrast", &contrast, 0.2f, 2}, {"darkness", &darkness, 0, 1},
      {"wild", &wild, 0, 1}, {"skin_smooth", &skinSmooth, 0, 1.7f}, {"relief_of_tone", &relief, 0, 1}, {"cool", &cool, -1, 3}, {"dots", &dotted, 0, 1}, {"glaze", &glazed, 0, 1},
      {"abstraction", &abstraction, 0, 1}, {"modelling", &modelling, 0, 1.2f}, {"warmth", &warmth, -0.05f, 0.08f}, {"unity", &unity, 0, 1}, {"varnish", &varnish, 0, 1}, {"tubes", &most, 1, 6},
      {"ground_umber", &ground[0], 0, 3}, {"ground_sienna", &ground[1], 0, 3}, {"ground_ochre", &ground[2], 0, 3}, {"ground_white", &ground[3], 0, 3}, {"ground_black", &groundBlack, 0, 3},
      {"ground_thickness", &groundThickness, 1e-6f, 1e-4f}, {"shadow_a", &shadowA, -0.1f, 0.1f}, {"shadow_b", &shadowB, -0.1f, 0.1f}, {"light_a", &lightA, -0.1f, 0.1f}, {"light_b", &lightB, -0.1f, 0.1f},
      {"tint_a", &tintA, -0.2f, 0.2f}, {"tint_b", &tintB, -0.2f, 0.2f}, {"tint", &tint, 0, 1}, {"key", &key, -0.4f, 0.4f}, {"back_l", &backL, 0, 1}, {"back_a", &backA, -0.2f, 0.2f}, {"back_b", &backB, -0.2f, 0.2f},
      {"back", &back, 0, 1}, {"tiles", &tiles, 0, 1}, {"slope", &slope, -1.6f, 1.6f}, {"parallel", &parallel, 0, 1}, {"halo", &halo, 0, 1}, {"oil", &oil, -0.2f, 0.3f}, {"glazing", &glazing, 0, 5},
      {"contour", &contour, 0, 0.03f}, {"contour_face", &contourFace, 0.3f, 1}, {"contour_l", &contourL, 0, 1}, {"contour_a", &contourA, -0.2f, 0.2f}, {"contour_b", &contourB, -0.2f, 0.2f}, {"dab", &dab, 0, 0.1f}, {"dab_length", &dabLength, 0.3f, 12}, {"touches", &touches, 0, 40},
      {"divided", &divided, 0, 0.15f}, {"back_brush", &backBrush, 0, 0.1f}, {"dead_colour", &dead, 0, 1}};
  for (const Item& i : items) {
    if (name_ != i.name) continue;
    size_t used = 0;
    float v = 0;
    try {
      v = std::stof(value, &used);
    } catch (const std::exception&) {
    }
    if (used == 0 || used != value.size() || !(v >= i.least && v <= i.most)) throw std::runtime_error("style: bad value for " + name_ + ": " + value);
    *i.at = v;
    dots = dotted != 0, glaze = glazed != 0, deadColour = dead != 0, tubes = int(most);
    return;
  }
  throw std::runtime_error("style: no such property: " + name_);
}

inline Style styleByName(const std::string& name) {
  Style s;
  s.name = name;
  if (name == "classical") return s;
  if (name == "loose") {
    s.abstraction = 0.8f, s.freedom = 0.5f, s.finest = 0.0045f, s.brush = 1.5f, s.body = 1.5f, s.length = 1.2f, s.broken = 0.015f, s.skinSmooth = 0.4f;
  } else if (name == "expressive") {
    s.freedom = 0.6f, s.finest = 0.0042f, s.brush = 1.0f, s.body = 2.0f, s.length = 1.5f, s.swirl = 0.8f, s.broken = 0.035f;
    s.chroma = 1.55f, s.contrast = 1.12f, s.skinSmooth = 0, s.glaze = false;
  } else if (name == "fauve") {
    s.freedom = 0.7f, s.finest = 0.0042f, s.brush = 1.7f, s.body = 1.4f, s.length = 1.2f, s.broken = 0.03f, s.chroma = 1.3f;
    s.contrast = 1.15f, s.wild = 0.8f, s.skinSmooth = 0, s.glaze = false;
  } else if (name == "rembrandt") {
    // Chiaroscuro out of a brown ground: shadows thin, lights in thick ridges, few colours.
    s.palette = "rembrandt", s.freedom = 0.35f, s.finest = 0.0028f, s.brush = 1.15f, s.body = 1.25f, s.relief = 1, s.contrast = 1.05f;
    s.abstraction = 0.8f, s.darkness = 0.9f, s.chroma = 0.95f, s.skinSmooth = 0.9f, s.broken = 0.006f;
    s.modelling = 1, s.warmth = 0.024f, s.unity = 0.85f, s.tubes = 3, s.varnish = 0.75f;
    s.ground[0] = 0.6f, s.ground[1] = 0.6f, s.ground[2] = 0.3f, s.ground[3] = 0.05f, s.groundThickness = 3e-5f;
  } else if (name == "vermeer") {
    // Even daylight from the side: smooth passages, clear colours, dots of thick paint for the sparkle.
    s.palette = "vermeer", s.freedom = 0.08f, s.body = 0.7f, s.relief = 0.3f, s.cool = 1, s.dots = true, s.modelling = 0.5f, s.warmth = 0.006f, s.unity = 0.6f, s.tubes = 3, s.skinSmooth = 1.3f, s.chroma = 1.08f;
    s.ground[0] = 0.25f, s.ground[1] = 0.05f, s.ground[2] = 0.5f, s.ground[3] = 0.4f;
  } else {
    throw std::runtime_error("unknown style: " + name + " (classical, loose, expressive, fauve, rembrandt, vermeer)");
  }
  return s;
}
