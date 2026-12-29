#include "render.h"

#include <cmath>

ColorImage render(const Canvas& c, const Light& light) {
  const int w = c.w, h = c.h;
  Plane z(w, h);
  for (size_t q = 0; q < z.d.size(); ++q) z.d[q] = (c.relief[q] + c.film[q]) / c.pixel;  // in pixels
  const Plane level = blur(z, 1 + 5 * light.varnish);  // the varnish surface is smoother than the paint
  const Plane broad = blur(z, 6);
  const float lx = std::cos(light.elevation) * std::cos(light.azimuth), ly = -std::cos(light.elevation) * std::sin(light.azimuth),
              lz = std::sin(light.elevation);
  const float flat = std::hypot(lx, ly) + 1e-6f, rise = lz / flat;
  const float hx = lx, hy = ly, hz = lz + 1, hn = std::sqrt(hx * hx + hy * hy + hz * hz);  // half vector, viewer in front
  ColorImage out(w, h);
#pragma omp parallel for
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const size_t q = c.index(x, y);
      auto normal = [&](const Plane& p, float* n) {
        n[0] = -0.5f * (p.clamped(x + 1, y) - p.clamped(x - 1, y)), n[1] = -0.5f * (p.clamped(x, y + 1) - p.clamped(x, y - 1)), n[2] = 1;
        const float s = 1 / std::sqrt(n[0] * n[0] + n[1] * n[1] + 1);
        for (int i = 0; i < 3; ++i) n[i] *= s;
      };
      float n[3], s[3];
      normal(z, n), normal(level, s);
      float shade = 1;  // penumbra of a lamp of some size
      for (int k = 1; k <= 16; ++k) {
        const float over = z.clamped(int(x + lx / flat * k + 0.5f), int(y + ly / flat * k + 0.5f)) - z.at(x, y) - rise * k;
        shade = std::min(shade, 1 - std::clamp(over / (0.12f * k + 0.05f) + 0.5f, 0.f, 1.f));
        if (k == 1 && over < -1.5f * rise * 16) break;
      }
      const float direct = std::max(0.f, n[0] * lx + n[1] * ly + n[2] * lz) / lz * shade;
      const float open = std::clamp(1 + 0.25f * (z.at(x, y) - broad.at(x, y)), 0.6f, 1.1f);  // valleys see less of the room
      const float lit = (1 - light.ambient) * direct + light.ambient * open;
      const Color d = linearRgb([&] {
        Spectrum r, o;
        filmReflectance(c.paints, c.wet[q].v, c.base[q].v, r.v);
        throughSurface(r.v, o.v);
        return o;
      }(), colorWeights());
      const float rich = c.film[q] > 1e-6f ? 0.8f : c.oil[q];
      const float rough = std::clamp((0.52f - 0.22f * rich) * (1 - light.varnish) + 0.16f * light.varnish, 0.1f, 0.9f);
      const float a2 = rough * rough * rough * rough;
      const float nh = std::max(0.f, (s[0] * hx + s[1] * hy + s[2] * hz) / hn), den = nh * nh * (a2 - 1) + 1;
      const float gloss = 0.04f * a2 / (4 * den * den) * shade / lz * (1 - light.ambient);
      Color e = d * lit + Color{1, 1, 1} * (gloss * 0.9f + 0.004f * (1 - 0.7f * light.varnish));
      out.at(x, y) = {srgbEncode(e.x), srgbEncode(e.y), srgbEncode(e.z)};
    }
  return out;
}

ColorImage reduce(const ColorImage& in, int f) {
  if (f <= 1) return in;
  ColorImage out(in.w / f, in.h / f);
#pragma omp parallel for
  for (int y = 0; y < out.h; ++y)
    for (int x = 0; x < out.w; ++x) {
      Color s{0, 0, 0};
      for (int j = 0; j < f; ++j)
        for (int i = 0; i < f; ++i) {
          const Color c = in.at(x * f + i, y * f + j);
          s = s + Color{srgbDecode(c.x), srgbDecode(c.y), srgbDecode(c.z)};
        }
      s = s * (1.f / (f * f));
      out.at(x, y) = {srgbEncode(s.x), srgbEncode(s.y), srgbEncode(s.z)};
    }
  return out;
}
