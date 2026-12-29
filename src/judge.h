// The painter's eye. It looks at a place through the layers of butteraugli (UHF, HF, MF, LF: differences of Gaussians
// with butteraugli's sigmas 1.56, 3.22, 7.16) in a scale space tied to the brush, for lightness and the two opponent
// colours. The upper layers of lightness are split by angle (log-polar Gabor filters). Contrast masking by the goal;
// pooling by the 3-norm. It is a judge in the manner of butteraugli, fast enough for each stroke, not butteraugli itself.
//
// A difference can be judged point by point, or as texture: only the envelopes of the responses are compared, as complex
// cells do. Streaks in the right direction, of the right scale and strength then count as hair, wherever each streak lies.
#pragma once
#include <cstdint>
#include <vector>

#include "image.h"
#include "tools.h"

class Judge {
 public:
  static constexpr int kSize = 64, kLayers = 4, kAngles = 6, kOriented = 3 * kAngles;
  Judge();
  struct Taste {
    float texture = 0;   // 0: point by point .. 1: texture only
    float fine = 1;      // weight of the two finest layers: low while the work is broad
    float colour = 1;    // weight of the opponent colours
  };
  // One place: the patch spans the stroke with a margin, reduced to kSize samples a side: fixed cost for any brush.
  struct View {
    int x0, y0, step;
    Taste taste;
    const Image<uint8_t>* order = nullptr;  // which things lie before which; pixels of things nearer than `layer`
    int layer = 255;                        // will be painted over later and do not count
    std::vector<float> before[3], after[3];             // windowed difference to the goal
    std::vector<float> goalRe[kOriented], goalIm[kOriented];  // responses of the goal
    double costBefore = 0;
  };
  void look(View& v, const Taste& taste, const ColorImage& goal, const ColorImage& seen, int x0, int y0, int x1, int y1) const;
  // Cost of the place after the touched pixels got the colours `now`; in pixels * Oklab^3, like a plain 3-norm sum.
  double cost(View& v, const ColorImage& seen, const std::vector<Undo::Saved>& touched, const std::vector<Color>& now) const;

 private:
  double pooled(const View& v, const std::vector<float>* d) const;
  std::vector<float> half_[kOriented], layer_[kLayers], window_;
};
