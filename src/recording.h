// The strokes of a painting in a file, so that the same engine can paint it again (src/replay.cpp, in the viewer).
// Little endian, words of 4 bytes unless said otherwise:
//   magic, bands, components, load samples, width, height (pixels), pixel (float, m), support (0 linen, 1 cotton, 2 board), primed, seed (2 words), passes, strokes,
//   K and S of the 16 components in 16 bands (float, 1/m); for each pass: wet (1: it does not dry at its end), name (32 bytes);
//   for each stroke: pass, tool, flags (1 streaked, 2 clean, 4 scrape, 8 load), points of the path, width, thickness, reach (floats), seed (2 words),
//   recipe and second recipe (16 floats each), with flag 8 the load across the tool (8 x 16 uint16, fractions of 65535), then every sixth point of the path and the last one, as pairs of int16 in 1/8 pixel.
#pragma once
#include <string>
#include <vector>

#include "tools.h"

constexpr uint32_t kRecordingMagic = 0x344c494f;  // "OIL4"; to be changed with the format or with what a stroke does (tools/make_viewer.py reads it here)
constexpr int kPointStep = 6;
constexpr float kPointScale = 8;
inline const char* const kSupports[] = {"linen", "cotton", "board", "jute", "panel", "copper", "cardboard"};  // new ones at the end
