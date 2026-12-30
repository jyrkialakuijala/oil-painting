// Files for the viewer and for the replay of the strokes. They throw std::runtime_error when a file cannot be written.
#pragma once
#include <string>
#include <vector>

#include "painter.h"

// Size, then height (m), oil, and the reflectance of the dry paint in 16 bands.
void saveObject(const std::string& path, const Canvas& canvas);
// The strokes, in the format of recording.h. `layers`: the passes in the order in which they were run.
void saveRecording(const std::string& path, const Painter& painter, const Canvas& canvas, const std::vector<Pass>& layers,
                   const std::string& support, bool primed, uint64_t seed);
