// A still of the painting under a lamp: relief shading, cast shadows, gloss of oil and varnish.
#pragma once
#include "canvas.h"

struct Light {
  float azimuth = 2.2f;     // rad, from +x (right) towards the top; 2.2 is the upper left
  float elevation = 0.85f;  // rad, above the plane of the canvas
  float ambient = 0.45f;    // share of the light that comes from all around
  float varnish = 0;        // 0 none .. 1 a full gloss varnish
};
ColorImage render(const Canvas& canvas, const Light& light);           // encoded sRGB, one pixel for each grid point
ColorImage reduce(const ColorImage& encoded, int factor);               // box average in linear light
