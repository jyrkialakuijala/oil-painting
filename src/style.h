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
};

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
