#include "painter.h"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <cstdio>

#include "rng.h"

namespace {
constexpr float kPi = 3.14159265f;
inline float smooth(float a, float b, float x) {
  x = std::clamp((x - a) / (b - a), 0.f, 1.f);
  return x * x * (3 - 2 * x);
}
}  // namespace

Scene lookAt(const ColorImage& photo, const ColorImage& masks, const PaintSet& paints, float depth, const Style& style, const Plane& lamp,
             const ColorImage& over, const Plane& cover, const Plane& loose, const std::vector<DrawnStroke>& drawn) {
  const int w = photo.w, h = photo.h;
  ColorImage linear(w, h);
  for (size_t i = 0; i < photo.d.size(); ++i)
    linear.d[i] = {srgbDecode(photo.d[i].x), srgbDecode(photo.d[i].y), srgbDecode(photo.d[i].z)};
  Scene s{ColorImage(w, h), Plane(w, h), Plane(w, h), Image<uint8_t>(w, h), 1, {}, {}, {}, {}, drawn};
  for (size_t i = 0; i < photo.d.size(); ++i) s.importance.d[i] = masks.d[i].x, s.subject.d[i] = masks.d[i].y;
  for (size_t i = 0; i < photo.d.size(); ++i) {
    s.order.d[i] = uint8_t(std::lround(masks.d[i].z * 255));
    s.layers = std::max(s.layers, s.order.d[i] + 1);
  }
  s.cover = cover.d.size() == photo.d.size() ? cover : Plane(w, h);
  s.loose = loose.d.size() == photo.d.size() ? loose : s.cover;
  const Plane veil = blur(s.cover, 1.5f);  // the background is painted without them
  // One lamp models the form: `lamp` is how much of its light each place of the sitter gets, by the depth map.
  const bool lit = lamp.d.size() == linear.d.size();
  if (lit)
    for (size_t i = 0; i < linear.d.size(); ++i)
      linear.d[i] = linear.d[i] * std::pow((0.10f + 0.90f * lamp.d[i]) / 0.72f, 1.f * style.modelling * s.subject.d[i]);
  // Against a dark ground the pale fringe that the old background left on the contour would shine: there the sitter
  // takes no more light than a little further in.
  const Plane soft = blur(s.subject, 0.004f * h);
  if (style.darkness > 0) {
    ColorImage in(w, h);
    Plane share(w, h);
    for (size_t i = 0; i < linear.d.size(); ++i) share.d[i] = soft.d[i] > 0.86f, in.d[i] = linear.d[i] * share.d[i];
    in = blur(in, 0.005f * h), share = blur(share, 0.005f * h);
    for (size_t i = 0; i < linear.d.size(); ++i) {
      if (soft.d[i] > 0.86f || share.d[i] < 1e-3f) continue;
      const Color c = in.d[i] * (1 / share.d[i]);
      linear.d[i] = {std::min(linear.d[i].x, c.x), std::min(linear.d[i].y, c.y), std::min(linear.d[i].z, c.z)};
    }
  }
  // Distance: the background loses detail, by blur weighted so that the sitter does not bleed into it.
  const float sigma = (0.004f + 0.022f * style.abstraction) * std::min(w, h) * depth;
  ColorImage far(w, h);
  Plane weight(w, h);
  for (size_t i = 0; i < linear.d.size(); ++i) weight.d[i] = (1.001f - s.subject.d[i]) * std::max(1e-3f, 1 - 4 * veil.d[i]), far.d[i] = linear.d[i] * weight.d[i];
  far = blur(far, sigma), weight = blur(weight, sigma);
  // The range that paint can reach in even light.
  auto lightness = [&](const char* name) {
    const int i = paints.find(name);
    if (i < 0) return -1.f;
    Mixture m{};
    m[i] = 1e-3f;
    const Spectrum grey = flatSpectrum(0.5f);
    return oklab(filmColor(paints, m.v, grey.v, colorWeights())).x;
  };
  float dark = std::max(lightness("Carbon Black"), lightness("Bone Black")), white = std::max(lightness("Titanium White"), lightness("Lead White"));
  if (dark < 0) dark = lightness("Burnt Umber");
  if (dark < 0) dark = 0.3f;
  if (white < 0) white = 0.93f;
  std::vector<float> l;
  for (size_t i = 0; i < linear.d.size(); i += 7)
    if (style.darkness <= 0 || s.subject.d[i] > 0.9f) l.push_back(oklab(linear.d[i]).x);  // out of the dark only the sitter shines
  if (l.empty()) l.push_back(0.5f);
  std::sort(l.begin(), l.end());
  const float lo = std::min(l[l.size() / 200], 0.35f), hi = std::max(l[l.size() - 1 - l.size() / 500], 0.75f);
  s.over = s.whole = ColorImage(w, h);
  auto tone = [&](Color c, int x, int y, float bg, float importance, bool thin) {
    c.x = dark + 0.02f + (white - 0.01f - dark - 0.02f) * std::clamp((c.x - lo) / (hi - lo), -0.02f, 1.02f);
    // Aerial perspective and a lit centre: the background is quieter, cooler, and falls off to the corners.
    const float dx = (x - 0.5f * w) / w, dy = (y - 0.42f * h) / h, r2 = dx * dx + dy * dy;
    const float mid = 0.55f;
    c.x += bg * depth * (0.12f * (mid - c.x) - 0.05f);
    c.y *= 1 - 0.25f * bg * depth, c.z *= 1 - 0.25f * bg * depth;
    c.z -= 0.006f * bg * depth;
    c.x -= depth * 0.10f * smooth(0.10f, 0.55f, r2) * (0.4f + 0.6f * bg);
    // Warm lights and cooler shadows on the sitter, in proportion to how light the place is.
    c.z += (1 - bg) * depth * 0.012f * (c.x - 0.55f) * 2;
    c.z -= style.cool * 0.012f * (1 - 0.5f * bg), c.y -= style.cool * 0.004f;
    // The style. Lightness carries the likeness; colour may go its own way.
    c.x += style.key;
    c.x = mid + (c.x - mid) * style.contrast;
    c.z += (1 - bg) * style.warmth * smooth(0.25f, 0.6f, c.x) * smooth(1.f, 0.75f, c.x);
    if (style.darkness > 0) {  // the light falls on what matters; the rest sinks towards the brown of the ground
      const float bright = smooth(0.25f, 0.6f, importance);
      const float sink = style.darkness * 0.45f * (1 - bright);
      c.x -= (1 - bg) * sink * (c.x - dark);
      // The ground of 39 portraits of the time: lightness 0.27 (quartiles 0.22 and 0.36), brown, and lighter behind the
      // shaded side of the head, so that the light side stands against the dark and the dark side against the light.
      const float glow = lit ? lamp.at(x, y) : 0.4f, t = bg * style.darkness;
      const Color ground{0.185f + 0.17f * glow + 0.10f * (c.x - mid), 0.006f + 0.15f * c.y, 0.024f + 0.012f * glow + 0.15f * c.z};
      c = c * (1 - t) + ground * t;
      // Lost edges: where the sitter turns away from the light, the contour sinks into the ground.
      const float edge = 1 - smooth(0.5f, 1.f, soft.at(x, y)), shade = lit ? 1 - smooth(0.05f, 0.45f, lamp.at(x, y)) : 0.f;
      if (!thin) c = c + (Color{0.28f, 0.010f, 0.026f} - c) * (style.darkness * (1 - bg) * edge * (0.25f + 0.4f * shade));
    }
    if (style.wild > 0) {  // the hue turns with the light: violet-blue shadows, green and red halftones, yellow lights
      const float t = std::clamp((c.x - dark) / (white - dark), 0.f, 1.f);
      const float hue = -1.6f + 3.1f * smooth(0.05f, 0.95f, t) + 1.1f * std::sin(9.f * t + 2.f * bg);
      const float strength = 0.13f * (0.35f + std::sin(kPi * std::clamp(t, 0.08f, 0.92f)));
      c.y += style.wild * (strength * std::cos(hue) - 0.5f * c.y), c.z += style.wild * (strength * std::sin(hue) - 0.5f * c.z);
    }
    c.y *= style.chroma, c.z *= style.chroma;
    {  // coloured shadows and lights, and a tint that holds all together
      const float lights = smooth(0.35f, 0.8f, c.x);
      c.y += style.shadowA + (style.lightA - style.shadowA) * lights, c.z += style.shadowB + (style.lightB - style.shadowB) * lights;
      c.y += style.tint * (style.tintA - c.y), c.z += style.tint * (style.tintB - c.z);
    }
    if (style.back > 0 && bg > 0) {  // a ground behind the sitter that is the painter's own
      Color b{style.backL + 0.25f * (c.x - mid), style.backA, style.backB};
      if (style.tiles > 0) {  // tiles in rows, some dark, some with rings
        const float size = 0.055f * std::min(w, h), u = x / size, v = y / size + 0.5f * (int(u) & 1);
        uint64_t key = (uint64_t(int(u)) * 0x9e3779b97f4a7c15ull) ^ (uint64_t(int(v) + 7) * 0xc2b2ae3d27d4eb4full);
        const float one = Rng(key).unit(), other = Rng(key + 1).unit();
        const float r = std::hypot(u - int(u) - 0.5f, v - int(v) - 0.5f);
        float step = 0.20f * (one - 0.5f);
        if (other < 0.35f) step += 0.16f * std::sin(19.f * r);
        else if (other < 0.50f) step -= 0.25f * (r < 0.3f);
        b.x += style.tiles * step, b.y += style.tiles * 0.03f * (other - 0.5f), b.z += style.tiles * 0.05f * step;
      }
      c = c + (b - c) * (style.back * bg);
    }
    c.x = std::clamp(c.x, dark, white);
    return c;
  };
#pragma omp parallel for
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const float bg = 1 - s.subject.at(x, y), k = 1 / (weight.at(x, y) + 1e-6f);
      const float use = bg * std::max(std::min(1.f, 4 * depth), std::min(1.f, 4 * veil.at(x, y)));
      s.target.at(x, y) = tone(oklab(linear.at(x, y) * (1 - use) + far.at(x, y) * (k * use)), x, y, bg, s.importance.at(x, y), false);
      const float covered = s.cover.at(x, y);
      s.over.at(x, y) = s.whole.at(x, y) = s.target.at(x, y);
      if (covered <= 0) continue;
      const Color& o = over.at(x, y);
      Color c = tone(oklab({srgbDecode(o.x), srgbDecode(o.y), srgbDecode(o.z)}), x, y, 0, std::max(0.5f, s.importance.at(x, y)), true);
      // Before a dark ground they catch the lamp, or nobody would see them.
      if (std::max(c.x, dark) > s.target.at(x, y).x - 0.09f) c.x = std::max(c.x, s.target.at(x, y).x + 0.12f * style.darkness);
      s.over.at(x, y) = c;
      s.whole.at(x, y) = s.target.at(x, y) + (c - s.target.at(x, y)) * std::min(1.f, 1.3f * covered);
    }
  for (DrawnStroke& d : s.drawn) {
    if (!d.own || d.path.empty()) continue;
    const Point m = d.path[d.path.size() / 2];
    const int x = std::clamp(int(m.x), 0, w - 1), y = std::clamp(int(m.y), 0, h - 1);
    d.colour = tone(oklab({srgbDecode(d.colour.x), srgbDecode(d.colour.y), srgbDecode(d.colour.z)}), x, y, 0, std::max(0.5f, s.importance.at(x, y)), true);
    float under = 0;
    int n = 0;
    for (const Point& c : d.path) {
      const int i = std::clamp(int(c.x), 0, w - 1), j = std::clamp(int(c.y), 0, h - 1);
      if (s.subject.at(i, j) < 0.5f) under += s.target.at(i, j).x, ++n;
    }
    if (n && d.colour.x > under / n - 0.09f) d.colour.x = std::max(d.colour.x, under / n + (d.group == kGlow ? 0.24f : 0.13f) * style.darkness);
  }
  return s;
}

Painter::Painter(Canvas& c, const Scene& s, const Mixer& m, const Style& style, uint64_t seed)
    : canvas_(c), scene_(s), mixer_(m), style_(style), seed_(seed), palette_(c.paints, seed + 11), seen_(c.w, c.h) {
  refreshSeen();
  // The lights are the top tenth of the sitter, whatever the skin and the key of the picture.
  std::vector<float> l;
  for (size_t q = 0; q < s.target.d.size(); q += 5)
    if (s.subject.d[q] > 0.5f) l.push_back(s.target.d[q].x);
  std::sort(l.begin(), l.end());
  if (!l.empty()) lightsFrom_ = std::min(0.70f, l[l.size() * 9 / 10]);
}

Color Painter::seenAt(int x, int y) const {
  const Canvas& c = canvas_;
  const size_t q = c.index(x, y);
  Color o = c.colorAt(q);
  if (lamp > 0 && x > 0 && y > 0 && x + 1 < c.w && y + 1 < c.h) {
    // The lamp is at the upper left. Lightness goes with the cube root of the light, hence the third.
    auto z = [&](size_t p) { return c.relief[p] + c.film[p]; };
    const float slope = 0.5f * (-side * (z(q + 1) - z(q - 1)) + (z(q + c.w) - z(q - c.w))) / c.pixel;
    o.x *= 1 + lamp * std::clamp(0.35f * slope, -0.4f, 0.3f) / 3;
  }
  return o;
}
void Painter::refreshSeen() {
#pragma omp parallel for
  for (int y = 0; y < seen_.h; ++y)
    for (int x = 0; x < seen_.w; ++x) seen_.at(x, y) = seenAt(x, y);
}

float Painter::lacking() const {
  if (builtForm_.d.empty()) return 0;
  double sum = 0, n = 0;
  for (size_t q = 0; q < builtForm_.d.size(); ++q)
    if (scene_.form.d[q] > 2e-4f) {
      const double e = std::fabs(canvas_.relief[q] + canvas_.film[q] - builtForm_.d[q]);
      sum += e * e * e, ++n;
    }
  return n ? float(std::cbrt(sum / n)) : 0.f;
}

float Painter::error() const {
  // Summed by rows and then in order, so that decisions do not depend on the number of threads.
  std::vector<double> sums(size_t(seen_.h), 0), weights(size_t(seen_.h), 0);
#pragma omp parallel for
  for (int y = 0; y < seen_.h; ++y) {
    double s = 0, k = 0;
    for (int x = 0; x < seen_.w; ++x) {
      const float e = norm(seen_.at(x, y) - scene_.whole.at(x, y)), w = 0.1f + scene_.importance.at(x, y);
      s += double(w) * e * e * e, k += w;
    }
    sums[size_t(y)] = s, weights[size_t(y)] = k;
  }
  double sum = 0, weight = 0;
  for (size_t y = 0; y < sums.size(); ++y) sum += sums[y], weight += weights[y];
  return float(std::cbrt(sum / weight));
}

std::vector<Pass> Painter::layers(const std::string& knife) const {
  const float side = std::min(canvas_.w, canvas_.h) * canvas_.pixel;  // m; brushes go with the format
  const uint32_t umbers = mixer_.only({"Burnt Umber", "Raw Umber", "Yellow Ochre", "Titanium White", "Lead White", "Carbon Black", "Bone Black"});
  const bool glazes = style_.glaze && mixer_.transparentPigments();  // body colours alone make no glaze
  std::vector<Pass> p;
  // Fresh paint can be smoothed with a clean knife or a soft brush, until its coat sets.
  auto smoothing = [](const std::string& name, Tool tool, float width, int layer, bool under, float much, float share) {
    return Pass{.name = name, .tool = tool, .width = width, .length = 4, .thickness = 2e-5f, .kind = Pass::smooth, .background = much, .sitter = much,
                .layer = layer, .under = under, .share = share};
  };
  auto add = [&](Pass q) {
    if (q.width < style_.finest && !q.over && !q.contour && !q.dabs) return;
    if (q.kind == Pass::glaze && !glazes) return;
    if (q.kind == Pass::value && !style_.deadColour) return;
    if (q.width < 0.03f && q.width > 0.0058f && !q.dabs) q.width *= style_.brush;
    if (q.kind == Pass::glaze) q.share *= style_.glazing;
    if (q.kind == Pass::opaque) {
      q.medium = std::clamp(q.medium + style_.oil, 0.03f, 0.6f);
      if (!style_.tool.empty() && !q.coat && q.least <= 0 && (q.tool == Tool::flat || q.tool == Tool::filbert || (q.tool == Tool::round && q.dabs))) {
        q.tool = style_.tool == "flat" ? Tool::flat : style_.tool == "round" ? Tool::round : style_.tool == "soft" ? Tool::soft : style_.tool == "knife" ? Tool::knife : Tool::filbert;
        if (q.tool == Tool::knife) q.length = std::min(q.length, 3.f), q.thickness *= 1.5f;  // it is laid on, not drawn along
      }
    }
    if (q.kind == Pass::opaque || q.kind == Pass::light) q.thickness *= style_.body, q.length *= style_.length;
    if (style_.dots && q.kind == Pass::light) q.width *= 0.55f, q.length = 0.8f, q.share *= 1.5f;
    q.width *= side;
    if (q.width < 2.2f * canvas_.pixel) return;  // finer than the grid can show
    p.push_back(q);
  };
  // How the work divides between the things of the picture: by area and importance; the background gets little.
  std::vector<float> part(scene_.layers, 0.f);
  double all = 0;
  for (size_t q = 0; q < scene_.order.d.size(); ++q) {
    const float v = (0.15f + scene_.importance.d[q]) * (0.4f + 0.6f * scene_.subject.d[q]);
    part[scene_.order.d[q]] += v, all += v;
  }
  for (float& f : part) f /= float(all);

  // The composition in thin brown lines, then dead colouring: the values alone, in umber, black and white, thin and lean.
  const uint32_t browns = mixer_.only({"Burnt Umber", "Raw Umber"});
  add({.name = "underdrawing", .tool = Tool::round, .width = 0.0065f, .length = 40, .thickness = 2.2e-5f, .medium = 0.25f,
       .pigments = browns ? browns : mixer_.only({"Carbon Black", "Bone Black", "Pyrrole Red", "Yellow Ochre"}), .kind = Pass::draw, .background = 0.4f, .share = 2.5f});
  add({.name = "dead colour, broad", .tool = Tool::flat, .width = 0.060f, .thickness = 4e-5f, .medium = 0.10f, .threshold = 0.05f,
       .pigments = umbers, .kind = Pass::value, .share = 3.5f});
  add({.name = "dead colour, drawing", .tool = Tool::filbert, .width = 0.022f, .length = 7, .thickness = 3.5e-5f, .medium = 0.12f,
       .threshold = 0.05f, .finish = 0.15f, .pigments = umbers, .kind = Pass::value, .background = 0.3f, .share = 2.5f});
  // Body colour from far to near, each thing from large tools to smaller ones. What is far runs on under what is nearer
  // and not yet there; what is nearer makes the edge, on top.
  for (int k = 0; k < scene_.layers; ++k) {
    const std::string thing = " " + std::to_string(k);
    const bool far = k == 0 && scene_.layers > 1;
    const float free = far ? 1 + 0.9f * style_.abstraction : 1.f, f = part[k];
    // Before the first colour of the sitter the knife takes down the ridges that the dead colour and the background left
    // in its place: broadly at first, then with a small knife where the finish will be, on the face.
    if (k == 1 && knife != "none") {
      add({.name = "scraping", .tool = Tool::knife, .width = 0.030f, .length = 5, .thickness = 1e-4f, .threshold = 5e-6f, .rounds = 3,
           .kind = Pass::scrape, .share = 4});
      add({.name = "scraping, face", .tool = Tool::knife, .width = 0.012f, .length = 6, .thickness = 1e-4f, .threshold = 3e-6f, .finish = 0.45f,
           .rounds = 3, .kind = Pass::scrape, .share = 4});
    }
    // The form is built in stiff, lean paste of the tones of the dead colour, from the large planes to the ridge of the
    // nose; the colour goes over it. Each coat is worked with the knife or a brush while wet, and sets.
    if (k == 1 && !scene_.form.d.empty()) {
      const uint32_t pastes = umbers;
      auto build = [&](const char* name, Tool tool, float width, float length, float thickness, int rounds, bool wet, float share) {
        add({.name = name, .tool = tool, .width = width, .length = length, .thickness = thickness, .medium = 0.06f, .threshold = 6e-5f, .rounds = rounds,
             .pigments = pastes, .kind = Pass::build, .background = 0, .wet = wet, .share = share});
      };
      auto shave = [&](const char* name, float width, int rounds, float share) {  // what stands above the form comes off
        add({.name = name, .tool = Tool::knife, .width = width, .length = 5, .thickness = 1e-4f, .threshold = 5e-6f, .rounds = rounds,
             .kind = Pass::scrape, .background = 0, .share = share});
      };
      auto fill = [&](const char* name, float width, float share) {
        add({.name = name, .tool = Tool::knife, .width = width, .length = 6, .thickness = 6e-5f, .medium = 0.08f, .threshold = 4e-5f,
             .rounds = 4, .pigments = pastes, .kind = Pass::build, .background = 0, .wet = true, .fill = true, .share = share});
      };
      build("building the form", Tool::knife, 0.034f, 3, 4e-4f, 4, false, 6);
      if (knife == "none") {
        build("building the form, brush", Tool::filbert, 0.016f, 5, 3e-4f, 4, true, 8);
        add(smoothing("smoothing the form", Tool::soft, 0.014f, -1, false, 0.9f, 3));
        build("building the form, small", Tool::filbert, 0.0090f, 6, 1.2e-4f, 4, true, 8);
        add(smoothing("smoothing the form, small", Tool::soft, 0.010f, -1, false, 0.9f, 3));
      } else {
        build("building the form, small knife", Tool::knife, 0.018f, 4, 3e-4f, 4, false, 8);
        shave("shaving the form", 0.016f, 2, 3);
        fill("filling the hollows", 0.016f, 7);
        add(smoothing("smoothing the form", Tool::soft, 0.012f, -1, false, 0.9f, 2));
        shave("shaving the form, small", 0.012f, 2, 4);
        fill("filling the hollows, small", 0.010f, 6);
        add(smoothing("smoothing the form, small", Tool::soft, 0.010f, -1, false, 0.9f, 2));
        shave("shaving the form, last", 0.010f, 2, 4);
      }
    }
    // Nothing corrects the background later: its first coat must cover it.
    add({.name = "masses" + thing, .tool = Tool::flat, .width = 0.062f * free, .length = 5, .thickness = 8e-5f, .medium = 0.15f,
         .threshold = 0.035f, .rounds = far ? 8 : 2, .layer = k, .under = true, .wet = true, .coat = far, .share = (far ? 18 : 6) * f});
    add(smoothing("smoothing" + thing, far && knife != "none" && style_.unity < 0.8f ? Tool::knife : Tool::soft, (far ? 0.036f : 0.028f) * free, k, true, 0.5f, 3 * f));
    if (knife == "all" || (knife == "background" && far && style_.unity < 0.8f))
      add({.name = "palette knife" + thing, .tool = Tool::knife, .width = 0.045f * free, .length = 2.6f, .thickness = 1.5e-4f, .medium = 0.15f,
           .threshold = 0.012f, .rounds = 2, .layer = k, .under = true, .share = 14 * f});
    if (!far || knife == "none" || style_.unity >= 0.8f)
      add({.name = "filberts" + thing, .tool = Tool::filbert, .width = 0.034f * free, .thickness = 9e-5f, .medium = 0.16f, .threshold = 0.032f,
           .rounds = 2, .layer = k, .under = true, .wet = far, .share = 9 * f});
    if (far && style_.unity >= 0.8f)  // an even, airy ground: worked together while it is wet
      add(smoothing("smoothing, air", Tool::soft, 0.030f, k, true, 1, 5 * f));
    if (far)  // the background is finished before anything stands in front of it
      add({.name = "planes" + thing, .tool = Tool::filbert, .width = 0.03f, .thickness = 7e-5f, .medium = 0.20f, .threshold = 0.028f,
           .rounds = 2, .background = 0.6f, .layer = k, .under = true, .share = 12 * f});
    if (far && style_.backBrush > 0)  // an ornament, a wallpaper, leaves: the background is worked out too
      add({.name = "background, small", .tool = Tool::filbert, .width = style_.backBrush, .thickness = 6e-5f, .medium = 0.20f, .threshold = 0.012f,
           .rounds = 3, .layer = k, .under = true, .share = 45});
    if (far && style_.dab > 0)
      add({.name = "touches" + thing, .tool = Tool::round, .width = style_.dab, .length = style_.dabLength, .thickness = 8e-5f, .medium = 0.15f, .threshold = 0,
           .rounds = 2, .layer = k, .under = true, .dabs = true, .share = 45 * style_.touches});
  }
  // The first coat of the face is scraped once more, so that the modelling starts from an even surface.
  if (scene_.layers > 1 && knife != "none")
    add({.name = "scraping, first coat", .tool = Tool::knife, .width = 0.012f, .length = 6, .thickness = 1e-4f, .threshold = 3e-6f, .finish = 0.45f,
         .rounds = 3, .kind = Pass::scrape, .share = 4});
  // Modelling: the planes of the form, still from far to near; thicker and sharper in what is near.
  for (int k = scene_.layers > 1; k < scene_.layers; ++k) {
    const std::string thing = " " + std::to_string(k);
    const float f = part[k];
    add({.name = "planes" + thing, .tool = Tool::filbert, .width = 0.022f, .thickness = 7e-5f, .medium = 0.20f, .threshold = 0.028f,
         .rounds = 2, .background = 0.35f, .layer = k, .share = 12 * f});
    add({.name = "turns of the form" + thing, .tool = Tool::filbert, .width = 0.013f, .length = 7, .thickness = 6e-5f, .medium = 0.22f,
         .threshold = 0.025f, .finish = 0.2f, .rounds = 2, .background = 0, .layer = k, .wet = true, .share = 18 * f});
    add(smoothing("smoothing, form" + thing, Tool::soft, 0.014f, k, false, std::min(1.f, 0.6f * style_.skinSmooth), 3 * f));
  }
  // Soft passages are painted too, with a soft brush and thin paint: what lies there is never rubbed or blended once it has set.
  add({.name = "soft passages", .tool = Tool::soft, .width = 0.013f, .length = 5, .thickness = 3e-5f, .medium = 0.30f, .threshold = 0.018f, .finish = 0.3f,
       .rounds = 2, .background = 0, .sitter = 0.9f, .wet = true, .share = 5 * style_.skinSmooth});
  // Smudging: a clean soft brush goes through the wet paint across the steps between strokes, and they become a gradient.
  auto smudging = [&](const std::string& name, float width, float share) {
    Pass q = smoothing(name, Tool::soft, width, -1, false, std::min(1.f, 0.9f * style_.skinSmooth), share);
    q.across = true, q.background = 0, q.length = 5;
    return q;
  };
  add(smudging("smudging", 0.016f, 4));
  // Touches of unmixed colours side by side, which the eye mixes.
  if (style_.dab > 0)
    add({.name = "touches", .tool = Tool::round, .width = style_.dab, .length = style_.dabLength, .thickness = 8e-5f, .medium = 0.15f, .threshold = 0,
         .rounds = 2, .background = 0, .dabs = true, .share = 45 * style_.touches});
  // Drawing with the brush: features, hair, cloth. Smaller and smaller as the work gets near to being ready.
  add({.name = "drawing, small filbert", .tool = Tool::filbert, .width = 0.0080f, .length = 8, .thickness = 4.5e-5f, .medium = 0.25f, .threshold = 0.024f,
       .finish = 0.25f, .rounds = 3, .background = 0, .wet = true, .share = 18});
  add(smudging("smudging, small", 0.0085f, 4));
  // Rims of spectacles, lips, lids, creases of cloth: raised in their own colour, thick, in single touches.
  if (!scene_.detail.d.empty()) {
    add({.name = "raised details", .tool = Tool::filbert, .width = 0.0062f, .length = 9, .thickness = 1.6e-4f, .medium = 0.12f, .threshold = 4e-5f, .rounds = 2,
         .kind = Pass::build, .background = 0, .detail = true, .share = 4});
    add({.name = "raised details, fine", .tool = Tool::round, .width = 0.0034f, .length = 14, .thickness = 1.4e-4f, .medium = 0.14f, .threshold = 4e-5f, .rounds = 3,
         .kind = Pass::build, .background = 0, .detail = true, .share = 5});
  }
  add({.name = "drawing, round", .tool = Tool::round, .width = 0.0048f, .length = 10, .thickness = 4e-5f, .medium = 0.28f, .threshold = 0.022f,
       .finish = 0.33f, .rounds = 3, .background = 0, .share = 14});
  add({.name = "drawing, fine round", .tool = Tool::round, .width = 0.0030f, .length = 12, .thickness = 3.5e-5f, .medium = 0.30f, .threshold = 0.022f,
       .finish = 0.45f, .rounds = 3, .background = 0, .share = 12});
  // Eyes, nose and mouth once more, with a fine pointed brush: there a likeness is lost or won.
  for (const auto& [name, width, share] : {std::tuple{"features", 0.0042f, 8.f}, std::tuple{"features, fine", 0.0028f, 10.f}})
    add({.name = name, .tool = Tool::round, .width = std::max({width, style_.dab > 0 ? std::min(style_.dab, style_.finest) : style_.finest, 2.3f * canvas_.pixel / side}), .length = 9, .thickness = 3e-5f, .medium = 0.30f, .threshold = 0.012f, .least = 0.78f,
         .rounds = 3, .background = 0, .share = share});
  // Finer touches over the brows, lids and lips, so that they are of one make with the rest; the irises are painted after them.
  if (style_.dab > 0 && style_.dabLength < 1)
    add({.name = "touches, fine", .tool = Tool::round, .width = std::max(0.5f * style_.dab, 2.3f * canvas_.pixel / side), .length = style_.dabLength, .thickness = 5e-5f,
         .medium = 0.15f, .threshold = 0, .least = 0.80f, .rounds = 2, .background = 0, .dabs = true, .share = 4 * style_.touches});
  // Glazes: transparent colour in much oil over the dry paint deepens shadows and warms the flesh.
  add({.name = "glazes", .tool = Tool::soft, .width = 0.030f, .length = 5, .thickness = 1.6e-5f, .medium = 0.72f, .threshold = 0.016f, .rounds = 2,
       .pigments = mixer_.transparentPigments(), .kind = Pass::glaze, .background = 0, .wet = true, .share = 4});
  // The glaze is wiped while it is wet: it stays in the hollows of the paint and comes off the ridges.
  if (glazes) add(smoothing("wiping the glaze", Tool::soft, 0.022f, -1, false, 0.9f, 2));
  // Last: accents over the glaze, then the lights, thick, on top of everything and left alone.
  add({.name = "accents", .tool = Tool::round, .width = 0.0030f, .length = 10, .thickness = 3e-5f, .medium = 0.33f, .threshold = 0.024f, .finish = 0.45f,
       .rounds = 3, .background = 0, .share = 5});
  add({.name = "accents, rigger", .tool = Tool::round, .width = 0.0019f, .length = 14, .thickness = 2.8e-5f, .medium = 0.35f, .threshold = 0.022f,
       .finish = 0.55f, .rounds = 3, .background = 0, .share = 6});
  // Contours: the forms are held together by lines of one colour.
  if (style_.contour > 0)
    add({.name = "contours", .tool = Tool::round, .width = std::max(style_.contour, 2.3f * canvas_.pixel / side), .length = 45, .thickness = 5e-5f * style_.body, .medium = 0.28f, .rounds = 2,
         .kind = Pass::draw, .background = 0, .contour = true, .share = 14});
  const auto drawn = [&](const char* name, int group, Tool tool) {
    float widest = 0;
    for (const DrawnStroke& d : scene_.drawn)
      if (d.group == group) widest = std::max(widest, d.width);
    if (widest > 0) p.push_back({.name = name, .tool = tool, .width = widest * canvas_.pixel, .drawn = group, .share = 0});
  };
  drawn("hair on the head", kHeadHair, Tool::rigger);
  drawn("eyes", kEyes, Tool::round);
  // What stands out before the background is set down last, in single touches: earrings, spectacle frames, locks of hair, glints.
  size_t thin = 0;
  for (float c : scene_.loose.d) thin += c > 0.3f;
  if (thin) {
    const float part = std::min(8.f, 1500.f * thin / scene_.loose.d.size());
    add({.name = "before the background", .tool = Tool::round, .width = std::max(0.0034f, 2.3f * canvas_.pixel / side), .length = 22, .thickness = 5e-5f, .medium = 0.36f, .threshold = 0.03f,
         .rounds = 2, .over = true, .share = 0.4f * part});
    add({.name = "before the background, rigger", .tool = Tool::round, .width = 0.0019f, .length = 40, .thickness = 4e-5f, .medium = 0.40f, .threshold = 0.02f,
         .rounds = 3, .over = true, .share = part});
  }
  drawn("loose hair", kLooseHair, Tool::rigger);
  drawn("light in the hair", kGlow, Tool::rigger);
  add({.name = "lights", .tool = Tool::round, .width = 0.0060f, .length = 8, .thickness = 1.0e-4f, .medium = 0.18f, .threshold = 0.014f, .finish = 0.2f,
       .kind = Pass::light, .background = 0, .share = 1.5f});
  return p;
}

// The goal at the scale of a brush: what is too thin for it is taken away and its surroundings go on in its place, for a
// finer brush will paint it on top. For one thing of the picture only its own colours count: nothing from its neighbours,
// and a continuation under what will lie over it.
constexpr float kReach = 1.3f;  // diameter of the median in widths of the brush: lines thinner than half a width go away
ColorImage Painter::goalFor(const Pass& pass, float width) const {
  const int w = canvas_.w, h = canvas_.h;
  // Nobody comes after the finest brush: what is left out here would never be painted.
  if (pass.least > 0) return blur(target_, 0.22f * width);
  if (pass.scale >= 0 && pass.scale == int(scales_.strokes.size()) - 1) return blur(target_, 0.22f * width);  // not single points
  if (pass.kind == Pass::glaze || pass.kind == Pass::draw) return blur(target_, pass.kind == Pass::glaze ? 1.f : 0.22f * width);
  Image<uint8_t> group(w, h);
  if (pass.layer < 0) {
    for (size_t q = 0; q < group.d.size(); ++q) group.d[q] = scene_.order.d[q] > 0;
    ColorImage goal = medianWithin(target_, group, group, kReach * width);
    if (backgroundDone_)
      for (size_t q = 0; q < group.d.size(); ++q)
        if (!group.d[q]) goal.d[q] = target_.d[q];
    return goal;
  }
  // Colours of a thing are taken from its inside: at its very edge the photograph is mixed with its neighbour.
  Plane inside(w, h);
  for (size_t q = 0; q < inside.d.size(); ++q) inside.d[q] = scene_.order.d[q] == pass.layer;
  if (pass.under) inside = blur(inside, std::max(1.f, 0.004f * std::min(w, h)));
  Plane weight(w, h);
  ColorImage wide(w, h);
  for (size_t q = 0; q < group.d.size(); ++q) {
    const bool good = scene_.order.d[q] == pass.layer && inside.d[q] > 0.97f;
    group.d[q] = good ? 0 : 255, weight.d[q] = good;
    if (good) wide.d[q] = target_.d[q];
  }
  ColorImage near = medianWithin(target_, group, Image<uint8_t>(w, h, 0), kReach * width);
  if (pass.under && pass.layer > 0) {
    // At its outline a thing gets the colour of what is nearest, also where that is thin (hair over a forehead): once the
    // edge is painted no later brush comes there without touching what lies behind.
    ColorImage edge(w, h, Color{-1, 0, 0});
    for (float d = 0.25f * width; d < 5 * width; d *= 2) {
      const ColorImage m = medianWithin(target_, group, Image<uint8_t>(w, h, 0), std::max(3.f, d));
      for (size_t q = 0; q < edge.d.size(); ++q)
        if (edge.d[q].x < -0.9f) edge.d[q] = m.d[q];
    }
    Plane member(w, h);
    for (size_t q = 0; q < member.d.size(); ++q) member.d[q] = scene_.order.d[q] >= pass.layer;
    member = blur(member, 0.5f * width);
    for (size_t q = 0; q < near.d.size(); ++q) {
      const float t = smooth(0.97f, 0.8f, member.d[q]);
      if (edge.d[q].x < -0.9f) continue;
      near.d[q] = near.d[q].x < -0.9f ? edge.d[q] : near.d[q] + (edge.d[q] - near.d[q]) * t;
    }
  }
  const float far = std::max(2 * width, 3.f);  // where nothing of it is near enough
  wide = blur(wide, far), weight = blur(weight, far);
  for (size_t q = 0; q < near.d.size(); ++q) {
    if (scene_.order.d[q] < pass.layer || (!pass.under && scene_.order.d[q] != pass.layer)) near.d[q] = target_.d[q];
    else if (near.d[q].x < -0.9f) near.d[q] = weight.d[q] > 1e-3f ? wide.d[q] * (1 / weight.d[q]) : target_.d[q];
  }
  return near;
}

void Painter::decide(std::vector<Pass>& passes, size_t next, size_t paid) {
  // The brushes that model and draw the sitter; the first coats go everywhere, and glazes, lights and smoothing have rules of their own.
  auto counts = [&](const Pass& p) {
    return p.kind == Pass::opaque && !p.drawn && !p.over && !p.dabs && p.least <= 0 && !p.under && !p.coat && p.tool != Tool::soft && p.tool != Tool::knife && (p.layer != 0 || scene_.layers == 1);
  };
  if (next >= passes.size() || !counts(passes[next])) return;
  if (target_.d.empty()) target_ = scene_.target, measure();
  auto same = [](float a, float b) { return std::fabs(a / b - 1) < 0.05f; };
  std::vector<Brush> brushes;
  float shares = 0, own = 0;
  for (size_t i = next; i < passes.size(); ++i) {
    const Pass& p = passes[i];
    shares += p.share;
    if (counts(p)) own += p.share, brushes.push_back({p.width / canvas_.pixel, p.length});
  }
  std::sort(brushes.begin(), brushes.end(), [](const Brush& a, const Brush& b) { return a.width > b.width; });
  brushes.erase(std::unique(brushes.begin(), brushes.end(), [&](const Brush& a, const Brush& b) { return same(a.width, b.width); }), brushes.end());
  if (brushes.size() > 15 || shares <= 0) return;
  Image<uint8_t> group(canvas_.w, canvas_.h);
  Plane weight(canvas_.w, canvas_.h);
  uint16_t offered[256] = {};  // for each thing, the brushes that still come to it
  for (size_t i = next; i < passes.size(); ++i) {
    Pass& p = passes[i];
    p.scale = -1;
    if (!counts(p)) continue;
    for (size_t j = 0; j < brushes.size(); ++j)
      if (same(p.width / canvas_.pixel, brushes[j].width)) p.scale = int(j);
    for (int k = 0; k < 256; ++k)
      if (p.scale >= 0 && (p.layer < 0 || p.layer == k)) offered[k] = uint16_t(offered[k] | 1u << p.scale);
    p.finish = 0;  // the plan knows it better than a limit
  }
  for (size_t q = 0; q < group.d.size(); ++q) {
    group.d[q] = scene_.order.d[q] > 0 || scene_.layers == 1;
    const float i = scene_.importance.d[q];
    weight.d[q] = group.d[q] * (0.2f + i * i + 1.5f * smooth(0.65f, 0.95f, i));  // eyes, nose and mouth: a likeness is lost or won there
  }
  std::vector<ColorImage> state{seen_};  // what is really there, with all that went wrong
  for (const Brush& b : brushes) {
    if (&b == &brushes.back()) {
      state.push_back(target_);
      continue;
    }
    auto known = goals_.find(b.width);
    if (known == goals_.end()) known = goals_.emplace(b.width, medianWithin(target_, group, group, kReach * b.width)).first;
    state.push_back(known->second);
  }
  Image<uint16_t> available((canvas_.w + ScalePlan::kCell - 1) / ScalePlan::kCell, (canvas_.h + ScalePlan::kCell - 1) / ScalePlan::kCell);
  for (int y = 0; y < available.h; ++y)
    for (int x = 0; x < available.w; ++x) available.at(x, y) = offered[scene_.order.at(x * ScalePlan::kCell, y * ScalePlan::kCell)];
  scales_ = decideScales(target_, state, brushes, available, weight, double(paid) * own / shares);
  // The strokes of a brush are divided between its passes: by the things they are for, and as before between drawing and accents.
  std::vector<double> need(passes.size(), 0);
  double all = 0;
  for (size_t i = next; i < passes.size(); ++i) {
    const Pass& p = passes[i];
    if (p.scale < 0) continue;
    double sum = 0;
    const Plane& demand = scales_.demand[p.scale];
    for (int y = 0; y < demand.h; ++y)
      for (int x = 0; x < demand.w; ++x)
        if (p.layer < 0 || scene_.order.at(x * ScalePlan::kCell, y * ScalePlan::kCell) == p.layer) sum += demand.at(x, y);
    float together = 0;
    for (size_t o = next; o < passes.size(); ++o)
      if (passes[o].scale == p.scale && passes[o].layer == p.layer) together += passes[o].share;
    need[i] = sum * p.share / together;
    // What an earlier plan kept for a finer brush stays kept: else each brush in turn would spend it on its own remains.
    reserved_.resize(passes.size(), 0);
    if (i > next) need[i] = reserved_[i] = std::max(need[i], reserved_[i]);
    all += need[i];
  }
  std::printf("scales:");
  for (size_t j = 0; j < brushes.size(); ++j) {
    size_t cells = 0;
    for (uint16_t b : scales_.brushes.d) cells += b >> j & 1;
    std::printf("  %.4f m: %.0f strokes on %.1f %%", brushes[j].width * canvas_.pixel, scales_.strokes[j], 100. * cells / scales_.brushes.d.size());
  }
  std::printf("\n");
  if (all > 0)
    for (size_t i = next; i < passes.size(); ++i)
      if (passes[i].scale >= 0) passes[i].share = std::max(1e-3f, float(own * need[i] / all));
}

// Before any colour: how far each thing reaches, with its continuation under what will stand before it. Fixed from then on.
void Painter::measure() {
  area_.assign(scene_.layers, Image<uint8_t>(canvas_.w, canvas_.h, hidden));
  for (int k = 0; k < scene_.layers; ++k) {
    Plane reach(canvas_.w, canvas_.h);
    for (size_t q = 0; q < reach.d.size(); ++q) reach.d[q] = scene_.order.d[q] == k;
    // 0.16 of a blurred straight edge lies one sigma outside it.
    reach = blur(reach, (k == 0 ? 0.05f : 0.015f) * std::min(canvas_.w, canvas_.h));
    size_t own = 0, all = 0;
    for (size_t q = 0; q < reach.d.size(); ++q) {
      const int o = scene_.order.d[q];
      area_[k].d[q] = o == k ? work : o < k ? finished : reach.d[q] > 0.16f ? work : hidden;
      own += o == k, all += area_[k].d[q] == work;
    }
    std::printf("thing %d: %.1f %% of the picture, painted on %.1f %%\n", k, 100. * own / reach.d.size(), 100. * all / reach.d.size());
  }
}

void Painter::layOut(const Pass& pass, float width) {
  const size_t n = scene_.order.d.size();
  const bool body = pass.kind != Pass::value && pass.kind != Pass::draw;  // the drawing and the dead colour are for all
  if (target_.d.empty()) target_ = scene_.target, measure();
  if (body && scene_.layers > 1 && pass.layer != 0 && !backgroundDone_) {
    backgroundDone_ = true;
    const int w = canvas_.w, h = canvas_.h;
    const float r = std::max(1.5f, 0.0015f * h);
    outside_ = Image<uint8_t>(w, h, 1);
#pragma omp parallel for
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x)
        for (int j = std::max(0, y - int(r)); j <= std::min(h - 1, y + int(r)); ++j)
          for (int i = std::max(0, x - int(r)); i <= std::min(w - 1, x + int(r)); ++i)
            if (scene_.order.at(i, j) && (i - x) * (i - x) + (j - y) * (j - y) <= r * r) outside_.at(x, y) = 0;
    for (size_t q = 0; q < n; ++q)
      if (scene_.order.d[q] == 0) target_.d[q] = seen_.d[q];
  }
  if (pass.drawn) {
    if (bare_.d.empty()) bare_ = seen_;
    goal_ = wish_ = seen_, texture_ = Plane(canvas_.w, canvas_.h), zone_ = Image<uint8_t>(canvas_.w, canvas_.h, work);
    return;
  }
  if (pass.kind == Pass::build) {
    // The height that is wanted is measured from what lies there when the building begins.
    const Plane& rise = pass.detail ? scene_.detail : scene_.form;
    if (start_.d.empty() || pass.detail != builtDetail_) {
      start_ = Plane(canvas_.w, canvas_.h), builtDetail_ = pass.detail;
      for (size_t q = 0; q < n; ++q) start_.d[q] = canvas_.relief[q] + canvas_.film[q];
      start_ = blur(start_, 0.0025f * canvas_.h), form_ = start_;  // over the threads and the furrows
      for (size_t q = 0; q < n; ++q) form_.d[q] += rise.d[q];
      if (!pass.detail) builtForm_ = form_;
    }
    tint_ = pass.detail ? blur(target_, 0.15f * width) : blur(target_, 0.5f * width);
    if (!pass.detail)
      for (Color& c : tint_.d) c = {0.20f + 0.72f * c.x, 0.012f, 0.040f};
    // The hand goes along the form: directions come from the lines of equal height.
    const Plane smoothRise = blur(rise, 0.3f * width);
    goal_ = ColorImage(canvas_.w, canvas_.h);
    for (size_t q = 0; q < n; ++q) goal_.d[q] = {smoothRise.d[q] * (pass.detail ? 2000.f : 500.f), 0, 0};
    wish_ = target_, texture_ = Plane(canvas_.w, canvas_.h), zone_ = Image<uint8_t>(canvas_.w, canvas_.h, work);
    for (size_t q = 0; q < n; ++q)
      if (scene_.order.d[q] == 0 && scene_.layers > 1) zone_.d[q] = finished;
    findLack(width);
    return;
  }
  goal_ = goalFor(pass, width);
  if (pass.kind == Pass::value)
    for (Color& c : goal_.d) c = {0.20f + 0.72f * c.x, 0.012f, 0.040f};  // warm monochrome, lights kept high for the colour to come
  zone_ = Image<uint8_t>(canvas_.w, canvas_.h, work);
  if (pass.over) {  // the background stays as it is but for the thin things themselves, painted on top of it
    if (bare_.d.empty()) bare_ = seen_;  // measured from there: else each round would add to the one before
    goal_ = seen_, texture_ = Plane(canvas_.w, canvas_.h);
    Plane room = blur(scene_.loose, std::max(1.f, 0.5f * width));
    for (size_t q = 0; q < n; ++q) {
      if (scene_.loose.d[q] > 0) goal_.d[q] = bare_.d[q] + (scene_.over.d[q] - bare_.d[q]) * std::min(1.f, 1.3f * scene_.loose.d[q]);
      if (scene_.order.d[q] == 0 && scene_.layers > 1 && room.d[q] < 0.06f) zone_.d[q] = finished;
    }
    wish_ = goal_;
    return;
  }
  // Texture finer than the brush lies on both sides of the goal (hair, cloth): streaks may stand for it, so it is wished
  // for. A single feature lies on one side only (a spectacle frame): this brush leaves it alone, a finer one will paint it.
  // What comes over the finished drawing (glazes, lights) has to respect all of it.
  const bool over = pass.kind == Pass::glaze || pass.kind == Pass::light;
  wish_ = over ? target_ : goal_;
  texture_ = Plane(canvas_.w, canvas_.h);
  if (pass.kind != Pass::value && !over) {
    Plane above(canvas_.w, canvas_.h), below(canvas_.w, canvas_.h);
    for (size_t q = 0; q < n; ++q) {
      const float d = target_.d[q].x - goal_.d[q].x;
      (d > 0 ? above : below).d[q] = std::fabs(d);
    }
    above = blur(above, 0.5f * width), below = blur(below, 0.5f * width);
    for (size_t q = 0; q < n; ++q) {
      texture_.d[q] = 2 * std::min(above.d[q], below.d[q]);
      wish_.d[q] = goal_.d[q] + (target_.d[q] - goal_.d[q]) * smooth(0.004f, 0.015f, texture_.d[q]);
    }
  }
  if (pass.kind == Pass::light)  // thin features are finished: a thick light between them must not touch them
    for (int y = 0; y < canvas_.h; ++y)
      for (int x = 0; x < canvas_.w; ++x)
        if (target_.at(x, y).x < goal_.at(x, y).x - 0.06f) {
          const int r = int(0.5f * width + 1);
          for (int j = std::max(0, y - r); j <= std::min(canvas_.h - 1, y + r); ++j)
            for (int i = std::max(0, x - r); i <= std::min(canvas_.w - 1, x + r); ++i)
              if ((i - x) * (i - x) + (j - y) * (j - y) <= r * r) zone_.at(i, j) = finished;
        }
  if (!body) return;
  if (pass.layer < 0) {
    for (size_t q = 0; q < n; ++q)
      if (backgroundDone_ && scene_.order.d[q] == 0) zone_.d[q] = finished;
    return;
  }
  if (pass.under) zone_ = area_[pass.layer];
  for (size_t q = 0; q < n; ++q) {
    const int o = scene_.order.d[q];
    if (!pass.under) zone_.d[q] = o == pass.layer ? work : finished;
    if (pass.under && zone_.d[q] == work && (o != pass.layer || pass.layer == 0)) wish_.d[q] = goal_.d[q];
  }
}

// How much height a place still lacks, as the brush can give it: furrows finer than the brush are not its business.
void Painter::findLack(float width) {
  Plane z(canvas_.w, canvas_.h);
#pragma omp parallel for
  for (size_t q = 0; q < z.d.size(); ++q) z.d[q] = form_.d[q] - canvas_.relief[q] - canvas_.film[q];
  lack_ = blur(z, std::max(0.7f, 0.12f * width));
}

void Painter::tone(const std::vector<std::pair<std::string, float>>& recipe, float thickness, float medium) {
  // Imprimatura: a thin, uneven, transparent colour rubbed over the whole ground, against its glare.
  Mixture m{};
  float sum = 0;
  for (const auto& r : recipe)
    if (canvas_.paints.find(r.first) >= 0) m[canvas_.paints.find(r.first)] += r.second, sum += r.second;
  if (sum <= 0) return;
  for (int c = 0; c < kMedium; ++c) m[c] *= (1 - medium) / sum;
  m[kMedium] = medium;
  Rng rng(seed_ ^ 0x70e);
  Undo undo;
  const float width = 0.11f * std::min(canvas_.w, canvas_.h);
  for (int layer = 0; layer < 2; ++layer)
    for (float y = -0.3f * width; y < canvas_.h * 1.25f; y += 0.55f * width) {
      Stroke s;
      s.tool = Tool::soft;
      s.width = width, s.thickness = 0.5f * thickness, s.recipe = m, s.seed = rng.next(), s.reach = 1.5f * canvas_.w;
      const float slope = (layer ? -0.25f : 0.2f) + 0.1f * rng.uniform();
      const float y0 = y - (layer ? 0 : 0.2f * canvas_.w);
      s.path = smoothPath({{-0.1f * canvas_.w, y0}, {0.5f * canvas_.w, y0 + 0.5f * slope * canvas_.w + 0.2f * width * rng.uniform()},
                           {1.1f * canvas_.w, y0 + 1.1f * slope * canvas_.w}}, 0.5f);
      undo.begin(canvas_.wet.size());
      apply(canvas_, s, undo);
      records.push_back({0, s});
    }
  canvas_.level(12);
  canvas_.dry(true);
  refreshSeen();
  if (watch) watch("toned ground", records.size());
}

float Painter::promise(const Pass& pass, int cx, int cy, int cell) const {
  const int w = canvas_.w, h = canvas_.h, step = std::max(1, cell / 4);
  double sum = 0;
  int n = 0;
  for (int y = std::max(0, cy); y < std::min(h, cy + cell); y += step)
    for (int x = std::max(0, cx); x < std::min(w, cx + cell); x += step) {
      if (zone_.at(x, y) != work || !wanted(pass, x, y) || scene_.importance.at(x, y) < pass.least) {
        ++n;
        continue;
      }
      const float i = scene_.importance.at(x, y);
      float e = norm(goal_.at(x, y) - seen_.at(x, y));
      if (pass.coat) e = bare(pass, x, y);
      if (pass.dabs) e = 0.05f * bare(pass, x, y);  // evenly over all, not in heaps where the error is
      if (pass.kind == Pass::scrape) e = ridges_.at(x, y) * 1e4f;
      if (pass.kind == Pass::build) e = std::max(0.f, lack_.at(x, y)) * 1e3f;
      if (pass.kind == Pass::smooth) e = canvas_.film[canvas_.index(x, y)] > 1e-6f ? 0.05f : 0;
      if (pass.kind == Pass::draw) e = norm(goal_.clamped(x + step, y) - goal_.clamped(x - step, y)) + norm(goal_.clamped(x, y + step) - goal_.clamped(x, y - step));
      sum += double(e) * e * e * (0.25f + 1.5f * i), ++n;
    }
  return n ? float(sum / n) : 0;
}

Painter::Plan Painter::plan(const Pass& pass, int passIndex, int cx, int cy, int cell, uint64_t seed) const {
  Plan p;
  Rng rng(seed);
  const int w = canvas_.w, h = canvas_.h;
  const float width0 = pass.width / canvas_.pixel;
  // Where in this cell does the painting differ most from the goal, at the scale of the brush?
  const int probe = std::max(1, int(width0 * 0.25f));
  float worst = -1, mean = 0;
  int bx = 0, by = 0, count = 0;
  for (int y = cy; y < std::min(h, cy + cell); y += probe)
    for (int x = cx; x < std::min(w, cx + cell); x += probe) {
      const int jx = std::clamp(x + int(rng.next() % probe), 0, w - 1), jy = std::clamp(y + int(rng.next() % probe), 0, h - 1);
      if (zone_.at(jx, jy) != work || !wanted(pass, jx, jy) || scene_.importance.at(jx, jy) < pass.least) continue;
      const Color d = goal_.at(jx, jy) - seen_.at(jx, jy);
      const float e = pass.kind == Pass::build ? std::max(0.f, lack_.at(jx, jy)) : pass.kind == Pass::scrape ? ridges_.at(jx, jy) : pass.kind == Pass::smooth ? (canvas_.film[canvas_.index(jx, jy)] > 1e-6f) * (0.05f + 0.05f * rng.unit()) : pass.coat ? bare(pass, jx, jy) * (0.5f + rng.unit()) : pass.dabs ? bare(pass, jx, jy) * (0.05f + 0.05f * rng.unit()) + norm(d) : norm(d);
      mean += e * e * e, ++count;
      if (e > worst) worst = e, bx = jx, by = jy;
    }
  if (!count) return p;
  mean = std::cbrt(mean / count);
  // The part of the background that runs under the sitter is still background.
  const bool behind = pass.layer == 0 && scene_.layers > 1;
  const float importance = pass.over ? 0.7f : behind ? 0.06f : scene_.importance.at(bx, by), subject = behind ? 0.f : scene_.subject.at(bx, by);
  if (importance < pass.finish * (1 - 0.5f * style_.freedom)) return p;
  if (pass.dabs && pass.least <= 0 && importance > 0.88f) return p;  // eyes and mouth get finer touches
  if (rng.unit() > pass.background + (pass.sitter - pass.background) * subject) return p;
  if (pass.kind == Pass::build ? worst < pass.threshold : pass.kind != Pass::draw && mean < pass.threshold / (0.45f + 0.9f * importance)) return p;
  // Where the cloth shall stay in view there is the first coat, no knife and no second thought.
  const float thinly = thinned(bx, by);
  if (thinly > 0.3f && !pass.coat && pass.kind != Pass::draw && pass.kind != Pass::value) return p;
  const Color want0 = goal_.at(bx, by);
  if (pass.kind == Pass::light) {  // only the lights that stand out from their neighbourhood
    float around = 0;
    for (int i = 0; i < 8; ++i) {
      const float r = 4 * width0, a = i * kPi / 4;
      around += goal_.clamped(int(bx + r * std::cos(a)), int(by + r * std::sin(a))).x / 8;
    }
    if (canvas_.film[canvas_.index(bx, by)] > 0.5f * pass.thickness) return p;  // one touch, left alone
    if (want0.x < lightsFrom_ || want0.x < around + 0.035f) return p;
  }
  if (pass.kind == Pass::draw) {  // start on a contour: the steepest place of the cell
    float steep = 0;
    for (int y = cy; y < std::min(h, cy + cell); y += probe)
      for (int x = cx; x < std::min(w, cx + cell); x += probe) {
        const float g = norm(goal_.clamped(x + 2, y) - goal_.clamped(x - 2, y)) + norm(goal_.clamped(x, y + 2) - goal_.clamped(x, y - 2));
        if (g > steep) steep = g, bx = x, by = y;
      }
    if (steep * width0 < 0.10f) return p;
    if (pass.contour) {  // beside the edge, on the sitter; one line for each edge
      const float r = 0.5f * width0, a = angle_.at(bx, by);
      for (const float t : {0.f, r, -r, 2 * r, -2 * r}) {
        const int x = int(bx - t * std::sin(a)), y = int(by + t * std::cos(a));
        if (zone_.clamped(x, y) != work || zone_.clamped(int(x - r * std::sin(a)), int(y + r * std::cos(a))) == finished ||
            zone_.clamped(int(x + r * std::sin(a)), int(y - r * std::cos(a))) == finished) continue;
        const float g = norm(goal_.clamped(int(x + r), y) - goal_.clamped(int(x - r), y)) + norm(goal_.clamped(x, int(y + r)) - goal_.clamped(x, int(y - r)));
        if (g < 0.13f || canvas_.film[canvas_.index(x, y)] > 0.2f * pass.thickness) return p;
        bx = x, by = y, steep = -1;
        break;
      }
      if (steep >= 0) return p;
      if (importance > 0.6f) {  // in the face only where it is dark already: lids, nostrils, between the lips; not along teeth
        float around = 0;
        for (int i = 0; i < 8; ++i) around += goal_.clamped(int(bx + 2 * width0 * std::cos(i * kPi / 4)), int(by + 2 * width0 * std::sin(i * kPi / 4))).x / 8;
        if (goal_.clamped(bx, by).x > around - 0.03f) return p;
      }
    }
  }
  if (thinly > 0.3f && pass.coat && mean < 0.60f) return p;  // rubbed over, not until every hollow is full (0.60: a sixth of it bare)
  // The path follows the form (along edges), until the colour is no longer right.
  const Color want = goal_.at(bx, by);
  const float step = std::max(1.5f, 0.45f * width0);
  const float slant = 0.10f * rng.gaussian();
  std::vector<Point> path[2];
  const float most = pass.length * width0 * (0.6f + 0.4f * rng.unit()) * (1.2f - 0.5f * importance);
  for (int way = 0; way < 2; ++way) {
    float x = bx, y = by, dx = 0, dy = 0;
    for (float gone = 0; gone < 0.5f * most; gone += step) {
      const int ix = std::clamp(int(x), 0, w - 1), iy = std::clamp(int(y), 0, h - 1);
      const float a = angle_.at(ix, iy) + slant + (pass.across ? 0.5f * kPi : 0.f);
      float ux = std::cos(a), uy = std::sin(a);
      if (gone == 0 ? way == 1 : ux * dx + uy * dy < 0) ux = -ux, uy = -uy;
      if (gone > 0) {  // the hand has inertia
        ux = 0.55f * dx + 0.45f * ux, uy = 0.55f * dy + 0.45f * uy;
        const float n = std::hypot(ux, uy) + 1e-9f;
        ux /= n, uy /= n;
      }
      dx = ux, dy = uy, x += ux * step, y += uy * step;
      if (x < -width0 || y < -width0 || x > w + width0 || y > h + width0) break;
      // Not out over what is finished: neither the middle of the brush nor its sides.
      const float sx = -dy * 0.4f * width0, sy = dx * 0.4f * width0;
      if (zone_.clamped(int(x), int(y)) == finished || zone_.clamped(int(x + sx), int(y + sy)) == finished ||
          zone_.clamped(int(x - sx), int(y - sy)) == finished)
        break;
      if (std::fabs(thinned(int(x), int(y)) - thinly) > 0.5f) break;  // thick paint stops where the cloth shall show
      const Color g = goal_.clamped(int(x), int(y));
      if (pass.over) {  // along the middle of the hair or the frame, to its end
        float best = -1, at = 0;
        for (float t = -1.5f; t <= 1.5f; t += 0.5f) {
          const float c = scene_.loose.clamped(int(x - dy * t), int(y + dx * t)) - 0.02f * std::fabs(t);
          if (c > best) best = c, at = t;
        }
        x -= dy * 0.7f * at, y += dx * 0.7f * at;
        if (best < 0.12f) break;
      } else if (pass.kind == Pass::draw) {
        const int ax = int(x), ay = int(y);
        const int far = pass.contour ? std::max(2, int(0.5f * width0)) : 2;
        const float g2 = norm(goal_.clamped(ax + far, ay) - goal_.clamped(ax - far, ay)) + norm(goal_.clamped(ax, ay + far) - goal_.clamped(ax, ay - far));
        if (pass.contour ? g2 < 0.07f || canvas_.film[canvas_.index(std::clamp(ax, 0, w - 1), std::clamp(ay, 0, h - 1))] > 0.2f * pass.thickness : g2 * width0 < 0.05f) break;
      } else if (pass.kind == Pass::build) {  // as far as about as much is lacking
        const float l = lack_.clamped(int(x), int(y));
        if (pass.fill ? scene_.form.clamped(int(x), int(y)) < 1e-4f : l < 0.45f * worst || l > 2.2f * worst) break;
      } else if (pass.across) {  // through the bands, but not over an edge
        if (norm(g - goal_.clamped(ix, iy)) > 0.012f * step || texture_.clamped(int(x), int(y)) > 0.02f) break;
      } else if (pass.kind != Pass::scrape && norm(g - want) > std::max(0.022f, 0.8f * norm(g - seen_.clamped(int(x), int(y))))) break;
      path[way].push_back({x, y});
    }
  }
  std::vector<Point> control(path[1].rbegin(), path[1].rend());
  control.push_back({float(bx), float(by)});
  control.insert(control.end(), path[0].begin(), path[0].end());
  if (control.size() < 3 || (pass.dabs && pass.length < 1)) {  // a dab
    const float a = angle_.at(bx, by) + slant, l = (pass.dabs && pass.length < 1 ? 0.5f * pass.length : 0.6f) * width0;  // a dot is set down, not drawn
    control = {{bx - l * std::cos(a), by - l * std::sin(a)}, {float(bx), float(by)}, {bx + l * std::cos(a), by + l * std::sin(a)}};
  }
  if (rng.next() & 1) std::reverse(control.begin(), control.end());
  // The colour for the whole stroke, and a little more than that against what is already there.
  Color sum{0, 0, 0}, under{0, 0, 0};
  float oil = 0;
  Spectrum backing = flatSpectrum(0);
  for (const Point& c : control) {
    const int ix = std::clamp(int(c.x), 0, w - 1), iy = std::clamp(int(c.y), 0, h - 1);
    sum = sum + (pass.over ? scene_.over.at(ix, iy) : pass.kind == Pass::build ? tint_.at(ix, iy) : goal_.at(ix, iy)), under = under + (pass.over ? bare_ : seen_).at(ix, iy);
    oil = std::max(oil, canvas_.oil[canvas_.index(ix, iy)]);
    const Spectrum& b = canvas_.base[canvas_.index(ix, iy)];
    for (int i = 0; i < kBands; ++i) backing[i] += b[i] / control.size();
  }
  sum = sum * (1.f / control.size()), under = under * (1.f / control.size());
  float covered = 0;  // what hides the background only in part: a paler mixture, thinned with oil, in one fluid line
  if (pass.over) {
    for (const Point& c : control) covered += scene_.loose.clamped(int(c.x), int(c.y)) / control.size();
    sum = under + (sum - under) * std::min(1.f, 0.15f + 1.3f * covered);
  }
  Color target = sum;
  if (pass.kind == Pass::opaque)
    target = target + Color{0.6f * rng.gaussian(), (1 - style_.unity) * rng.gaussian(), (1 - style_.unity) * rng.gaussian()} * ((style_.broken + 0.012f * style_.abstraction * (1 - subject)) * (1.1f - 0.7f * importance));
  if (pass.kind == Pass::opaque || pass.kind == Pass::light) target = target + (target - under) * 0.12f;
  if (pass.kind == Pass::light) target.x += 0.02f;
  if (pass.dabs && style_.divided > 0) {  // the touch is off to one side in hue, and what is there already pulls it back
    const float hue = 0.5f * kPi * int(rng.unit() * 4) + 0.5f, far = style_.divided * (1.15f - 0.75f * importance);
    target = target + (sum - under) * 0.4f + Color{0.35f * far * rng.gaussian(), far * std::cos(hue), far * std::sin(hue)};
  }

  Stroke s;
  s.tool = pass.tool;
  s.width = width0 * (0.8f + 0.4f * rng.unit());
  // Thin in the shadows, thick in the lights.
  const float body = pass.kind == Pass::glaze || pass.kind == Pass::value || pass.kind == Pass::draw
                         ? 1.f
                         : 1 - 0.8f * style_.relief + 1.7f * style_.relief * smooth(0.35f, 0.85f, sum.x);
  // Skin is finished smoother than cloth and background.
  s.thickness = pass.thickness * body * (pass.kind == Pass::opaque ? 1.15f - 0.6f * importance * style_.skinSmooth : 1.f);
  if (pass.kind == Pass::build && !pass.fill) s.width = width0 * (0.8f + 0.2f * rng.unit()), s.thickness = std::clamp(1.1f * worst, 0.3f * pass.thickness, pass.thickness);
  if (thinly > 0) {  // the brush is rubbed out: little paint, which the high threads take
    float t = 0;
    for (const Point& c : control) t += thinned(int(c.x), int(c.y)) / control.size();
    s.thickness *= 1 - 0.88f * t;
  }
  s.path = smoothPath(control, 0.5f);
  s.reach = std::max(1.3f * 0.5f * s.path.size(), 2.f * s.width);
  // Fat over lean: at least as much oil as in the dry paint below (oil richness is medium / 0.6). Added to the pile's.
  s.scrape = pass.kind == Pass::scrape, s.clean = pass.kind == Pass::smooth || s.scrape;
  if (s.scrape) s.thickness = pass.thickness;
  // The thick lights and the paste of the form are the exception: stiff lead white, which dries fast, is set lean on top of everything.
  if (!s.clean && pass.kind != Pass::light && pass.kind != Pass::build) s.recipe[kMedium] = std::max(0.f, 0.6f * oil - pass.medium) + (pass.over ? 0.15f * smooth(1.f, 0.4f, covered) : 0.f);
  s.seed = rng.next();
  if (pass.kind == Pass::draw) target = pass.contour ? Color{style_.contourL, style_.contourA, style_.contourB} : Color{0.32f, 0.02f, 0.03f};
  if (pass.contour) {  // finer lines in the face, and not quite as dark
    const float in = smooth(0.5f, 0.9f, importance);
    s.width = std::max(std::min(s.width, 2.f), s.width * (1 - 0.5f * in) * (1 + in * (style_.contourFace - 1)));
    target = target + (sum - target) * (0.3f * in);
  }
  p.stroke[0] = s;
  p.candidates = 1;
  // Freedom from the points of the photograph: by style, and where the goal is texture and not a feature.
  const float textured = pass.kind == Pass::value ? 0 : smooth(0.008f, 0.03f, texture_.at(bx, by)) * smooth(0.95f, 0.55f, importance);
  p.taste.texture = std::clamp(style_.freedom * (1.15f - 0.8f * importance) + 0.75f * textured + 0.5f * style_.abstraction * (1 - subject), 0.f, 0.95f);
  p.taste.fine = smooth(0.035f, 0.006f, pass.width / (std::min(w, h) * canvas_.pixel));
  p.taste.colour = pass.kind == Pass::value ? 0.f : 1 - 0.6f * style_.freedom;
  for (float part : {0.5f, 0.25f})  // beside the contour only a narrower blade fits
    if (s.scrape) p.stroke[p.candidates] = s, p.stroke[p.candidates++].width = std::max(2.f, part * s.width);
  if (pass.kind != Pass::draw && !s.clean) {
    // Other ways to make the same stroke: a smaller touch; another body; more oil; a brush loaded with two tones.
    Stroke narrow = s;
    narrow.width = std::max(2.f, 0.6f * s.width), narrow.seed = rng.next();
    const size_t cut = s.path.size() / 5;
    narrow.path.assign(s.path.begin() + cut, s.path.end() - cut);
    if (narrow.path.size() < 4) narrow.path = s.path;
    p.stroke[p.candidates++] = narrow;
    Stroke other = s;
    other.thickness *= pass.kind == Pass::glaze ? 0.5f : 1.5f, other.seed = rng.next();
    p.stroke[p.candidates++] = other;
    if (pass.kind == Pass::build) p.stroke[p.candidates - 1].thickness = std::max(0.5f * s.thickness, 5e-5f);
    if (pass.kind == Pass::opaque && s.tool != Tool::knife) {
      Stroke oily = s;
      oily.seed = rng.next();
      oily.recipe[kMedium] += 0.18f;
      p.stroke[p.candidates++] = oily;
      if (textured > 0.25f && s.width >= 5) {
        // Dark and light of the texture under the brush, from samples across the path.
        std::vector<Color> sample;
        for (size_t i = 0; i < s.path.size(); i += std::max<size_t>(1, s.path.size() / 24))
          for (int k = 0; k < 6; ++k)
            sample.push_back(wish_.clamped(int(s.path[i].x + 0.45f * s.width * rng.uniform()), int(s.path[i].y + 0.45f * s.width * rng.uniform())));
        std::sort(sample.begin(), sample.end(), [](const Color& a, const Color& b) { return a.x < b.x; });
        Color low{0, 0, 0}, high{0, 0, 0};
        const size_t third = std::max<size_t>(1, sample.size() / 3);
        for (size_t i = 0; i < third; ++i) low = low + sample[i], high = high + sample[sample.size() - 1 - i];
        Stroke streaks = s;
        streaks.streaked = true, streaks.seed = rng.next();
        p.stroke[p.candidates++] = streaks;
        p.request.target = high * (1.f / third), p.secondRequest.target = low * (1.f / third);
        p.second = 1;
      }
    }
  }
  const float reach = 0.6f * s.width + 5;
  float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
  for (const Point& c : s.path) x0 = std::min(x0, c.x), y0 = std::min(y0, c.y), x1 = std::max(x1, c.x), y1 = std::max(y1, c.y);
  p.x0 = int(x0 - reach), p.y0 = int(y0 - reach), p.x1 = int(x1 + reach), p.y1 = int(y1 + reach);
  // Piles on the palette: colours closer than about one just noticeable difference share a pile.
  if (!s.clean) {
    const float grid = pass.kind == Pass::glaze ? 0.02f : 0.011f;
    auto pile = [&](Color c, Request& r) {
      const int ql = int(std::lround(c.x / grid)), qa = int(std::lround(c.y / grid)), qb = int(std::lround(c.z / grid));
      r.target = {ql * grid, qa * grid, qb * grid};
      r.medium = pass.medium;
      r.allowed = pass.pigments ? pass.pigments : mixer_.allPigments();
      if (pass.kind == Pass::glaze) {  // a glaze is judged by what it does to the paint under it: mixed for the place
        r.thickness = 1.5f * s.thickness, r.backing = backing;
        return uint64_t(1) << 63 | (seed & ~(uint64_t(1) << 63));
      }
      if (pass.kind == Pass::draw) r.target = c;
      r.thickness = 3 * pass.thickness;  // it will lie on paint of nearly its own colour
      r.backing = pass.kind == Pass::value ? canvas_.base[canvas_.index(w / 2, h / 2)] : flatSpectrum(std::clamp(r.target.x * r.target.x * r.target.x, 0.05f, 0.8f));
      return uint64_t(passIndex) << 48 | uint64_t(ql + 128) << 32 | uint64_t(qa + 128) << 16 | uint64_t(qb + 128);
    };
    if (p.second) {
      const Color high = p.request.target, low = p.secondRequest.target;
      Request lit;
      p.light = pile(high, lit), p.lightRequest = lit;
      p.second = pile(low, p.secondRequest);
    }
    p.pile = pile(target, p.request);
  }
  // Colours for the background are mixed with a few folds, those for the face to the end.
  p.folds = 8 + int(14 * importance + 0.5f);
  p.good = true;
  return p;
}

Painter::Plan Painter::planDrawn(int passIndex, const DrawnStroke& d, uint64_t seed) const {
  Plan p;
  if (d.path.size() < 2) return p;
  Stroke s;
  s.tool = d.tool, s.width = d.width, s.thickness = d.thickness, s.seed = seed, s.path = smoothPath(d.path, 0.5f);
  s.reach = std::max(1.3f * 0.5f * s.path.size(), 2.f * s.width);
  Color under{0, 0, 0}, there{0, 0, 0};
  float oil = 0, n = 0;
  for (const Point& c : d.path) {
    const int x = std::clamp(int(c.x), 0, canvas_.w - 1), y = std::clamp(int(c.y), 0, canvas_.h - 1);
    there = there + scene_.target.at(x, y);
    if (d.group != kLooseHair || scene_.order.at(x, y) == 0) under = under + bare_.at(x, y), ++n;  // before the background
    oil = std::max(oil, canvas_.oil[canvas_.index(x, y)]);
  }
  Color target = d.own ? d.colour : there * (1.f / d.path.size());
  target.x += d.shift;
  if (n > 0) target = under * (1 / n) + (target - under * (1 / n)) * d.cover;
  s.recipe[kMedium] = std::max(0.f, 0.6f * oil - d.medium);
  p.stroke[0] = s, p.candidates = 1;
  const float reach = 0.6f * s.width + 5;
  float x0 = 1e9f, y0 = 1e9f, x1 = -1e9f, y1 = -1e9f;
  for (const Point& c : s.path) x0 = std::min(x0, c.x), y0 = std::min(y0, c.y), x1 = std::max(x1, c.x), y1 = std::max(y1, c.y);
  p.x0 = int(x0 - reach), p.y0 = int(y0 - reach), p.x1 = int(x1 + reach), p.y1 = int(y1 + reach);
  const float grid = 0.008f;
  const int ql = int(std::lround(target.x / grid)), qa = int(std::lround(target.y / grid)), qb = int(std::lround(target.z / grid));
  p.request.target = {ql * grid, qa * grid, qb * grid};
  p.request.medium = d.medium, p.request.allowed = mixer_.allPigments(), p.request.thickness = 1.5f * d.thickness;
  p.request.backing = flatSpectrum(std::clamp(target.x * target.x * target.x, 0.05f, 0.8f));
  p.pile = uint64_t(passIndex) << 48 | uint64_t(ql + 128) << 32 | uint64_t(qa + 128) << 16 | uint64_t(qb + 128);
  p.folds = 22, p.good = true;  // mixed to the end: no streaks in so small a touch
  return p;
}

void Painter::execute(const Pass& pass, Plan& p, Undo& undo, int& used) {
  // Judge by the 3-norm over the touched pixels: large errors weigh most. A try that does not help is wiped off.
  static thread_local Judge::View view;
  view.order = &zone_, view.layer = work;  // hidden places do not count
  if (eye > 0 && pass.kind != Pass::scrape && pass.kind != Pass::build) judge_.look(view, p.taste, wish_, seen_, p.x0, p.y0, p.x1, p.y1);
  const double plain = pass.kind == Pass::build ? 1 : 1 - 0.75 * p.taste.texture;
  auto gain = [&](std::vector<Color>& keep) {
    double before = 0, after = 0;
    keep.resize(undo.saved.size());
    if (pass.kind == Pass::scrape) {  // judged by what it takes away; the colours stay
      for (size_t i = 0; i < undo.saved.size(); ++i) {
        const Undo::Saved& t = undo.saved[i];
        keep[i] = seen_.d[t.q];
        // What was built on purpose is no ridge: only what stands higher than the form beside it may go.
        const float gone = t.relief - canvas_.relief[t.q];
        before += built_.d.empty() ? gone : gone - 3 * std::max(0.f, built_.d[t.q] - canvas_.relief[t.q]);
      }
      return before - 2e-6 * undo.saved.size();
    }
    if (pass.kind == Pass::build) {  // judged by the height; what is too high counts twice. The details must also have their colour.
      double colour = 0;
      for (size_t i = 0; i < undo.saved.size(); ++i) {
        const Undo::Saved& t = undo.saved[i];
        const double a = 1e3 * (form_.d[t.q] - t.relief - t.film), b = 1e3 * (form_.d[t.q] - canvas_.relief[t.q] - canvas_.film[t.q]);
        auto cost = [](double e) { return e > 0 ? e * e : 2 * e * e; };
        before += cost(a), after += cost(b);
        const Color now = seenAt(int(t.q % canvas_.w), int(t.q / canvas_.w));
        keep[i] = now;
        const float c = norm(seen_.d[t.q] - target_.d[t.q]), d = norm(now - target_.d[t.q]);
        colour += double(d) * d * d - double(c) * c * c;
      }
      if (pass.detail && colour > 2e-5 * undo.saved.size()) return -1.0;
      return before * 0.98 - after;
    }
    for (size_t i = 0; i < undo.saved.size(); ++i) {
      const size_t q = undo.saved[i].q;
      const Color now = seenAt(int(q % canvas_.w), int(q / canvas_.w));
      keep[i] = now;
      if (zone_.d[q] == hidden) continue;
      const float a = norm(seen_.d[q] - goal_.d[q]), b = norm(now - goal_.d[q]);
      const float w = zone_.d[q] == finished ? 8.f : 1.f;  // it will not be corrected later
      before += w * a * a * a, after += w * b * b * b;
    }
    before *= plain, after *= plain;
    if (eye > 0) before += eye * view.costBefore, after += eye * judge_.cost(view, seen_, undo.saved, keep);
    const double least = 1e-9 * undo.saved.size();  // a stroke must be worth its paint
    if (pass.dabs) {  // it may be off by as much as was meant, and by nothing more
      const double off = 1.3 * style_.divided + 0.03;
      return before + off * off * off * undo.saved.size() * plain * (1 + 3 * eye) - after;
    }
    if (pass.kind == Pass::smooth) return before * 1.01 + least - after;  // smoother, and hardly worse
    // Thick lights stand on paint of nearly their colour: they are set for their body, if they do no harm.
    if (pass.kind == Pass::light) return before * 1.05 + 4 * least - after;
    return before * 0.97 - after - least;
  };
  std::vector<Color> colors, best;
  double top = 0;
  used = -1;
  int last = -1;
  for (int i = 0; i < p.candidates; ++i) {
    undo.begin(canvas_.wet.size());
    apply(canvas_, p.stroke[i], undo);
    double g = gain(colors);
    // Over the contour, onto the finished background: a soft edge is good, a spill is wiped off, for nobody corrects it.
    // A share of the area alone would let a broad brush paint a wide band there.
    size_t spilt = 0, deep = 0;
    if (backgroundDone_)
      for (const Undo::Saved& t : undo.saved) {
        spilt += pass.over ? zone_.d[t.q] == finished : scene_.order.d[t.q] == 0;
        deep += !pass.over && outside_.d[t.q];
      }
    if (!pass.drawn && spilt > (pass.kind == Pass::scrape ? 0 : 0.05 * undo.saved.size())) g = -1;
    if (!pass.drawn && deep > 0.002 * undo.saved.size()) g = -1;
    if (g > top || pass.kind == Pass::draw || pass.drawn || (pass.coat && (used < 0 || g > top))) top = g, used = i, best = colors;
    last = i;
    if (i + 1 < p.candidates || used != i) undo.restore(canvas_);
  }
  if (used < 0) return;
  if (used != last) {
    undo.begin(canvas_.wet.size());
    apply(canvas_, p.stroke[used], undo);
  }
  // Other strokes of the wave may look here at the same time: what is seen changes when all of them are done.
  p.changed.clear(), p.laid = {};
  const double cube = double(canvas_.pixel) * canvas_.pixel;
  for (const Undo::Saved& t : undo.saved)
    for (int c = 0; c < kComponents; ++c) p.laid[size_t(c)] += cube * (double(canvas_.wet[t.q][c]) - t.wet[c]);
  for (size_t i = 0; i < undo.saved.size(); ++i) p.changed.push_back({undo.saved[i].q, best[i]});
}

void Painter::run(const Pass& pass, size_t quota) {
  const int w = canvas_.w, h = canvas_.h, index = ++passes_;
  const float width = pass.width / canvas_.pixel;
  layOut(pass, width);
  // Directions: across the gradient (structure tensor of the goal), diffused from strong edges to flat places, where a
  // pink-noise direction field takes over.
  Plane xx(w, h), xy(w, h), yy(w, h);
#pragma omp parallel for
  for (int y = 0; y < h; ++y)
    for (int x = 0; x < w; ++x) {
      const Color gx = goal_.clamped(x + 1, y) - goal_.clamped(x - 1, y), gy = goal_.clamped(x, y + 1) - goal_.clamped(x, y - 1);
      xx.at(x, y) = norm2(gx), yy.at(x, y) = norm2(gy), xy.at(x, y) = gx.x * gy.x + gx.y * gy.y + gx.z * gy.z;
    }
  Plane near[3] = {blur(xx, 0.5f * width), blur(xy, 0.5f * width), blur(yy, 0.5f * width)};
  Plane wide[3] = {blur(xx, 3 * width), blur(xy, 3 * width), blur(yy, 3 * width)};
  float headX = 0, headY = 0;  // where the finish goes: the middle of the rings
  if (style_.halo > 0) {
    double sx = 0, sy = 0, sum = 0;
    for (int y = 0; y < h; y += 3)
      for (int x = 0; x < w; x += 3) {
        const double k = std::pow(scene_.importance.at(x, y), 4);
        sx += k * x, sy += k * y, sum += k;
      }
    if (sum > 0) headX = float(sx / sum), headY = float(sy / sum);
  }
  const Plane drift = pinkNoise(w, h, 0.5f * std::max(w, h), seed_ + 77 * index);
  auto findRidges = [&] {  // only what the blade can take: paint, not the weave
    Plane z(w, h);
    z.d = canvas_.relief;
    if (!builtForm_.d.empty()) {
      for (size_t q = 0; q < z.d.size(); ++q) z.d[q] -= scene_.form.d[q];
      built_ = blur(z, 0.25f * width);
      for (size_t q = 0; q < z.d.size(); ++q) built_.d[q] += scene_.form.d[q];
    }
    ridges_ = blur(z, 0.25f * width);
#pragma omp parallel for
    for (size_t q = 0; q < z.d.size(); ++q) ridges_.d[q] = std::max(0.f, std::min(z.d[q] - ridges_.d[q], canvas_.relief[q] - canvas_.support[q] - 1e-5f));
  };
  if (pass.kind == Pass::scrape) findRidges();
  angle_ = Plane(w, h);
#pragma omp parallel for
  for (size_t q = 0; q < angle_.d.size(); ++q) {
    const float flat = 0.02f / width;  // a gradient of 0.02 over the width of the brush is no form
    const float weak = flat * flat + 0.05f * (wide[0].d[q] + wide[2].d[q]);  // regularizes the direction where there is no gradient
    float a = style_.slope + (0.7f * (1 - 0.8f * style_.parallel) + 1.6f * style_.swirl) * drift.d[q];                        // direction of the hand at rest
    const float bg = pass.over ? 0.f : 1 - scene_.subject.d[q];
    float n = weak * (0.6f + 6 * bg) * (1 + 8 * style_.swirl);
    if (style_.parallel > 0 && !pass.over && !pass.contour && pass.kind != Pass::draw) n *= 1 + 60 * style_.parallel * (1 - 0.8f * smooth(0.6f, 0.95f, scene_.importance.d[q]));
    if (style_.halo > 0 && (pass.layer == 0 || bg > 0.5f)) a = std::atan2(float(q % w) - headX, headY - float(q / w)) + 0.25f * drift.d[q], n *= 1 + 60 * style_.halo;
    const float sxx = near[0].d[q] + 0.15f * wide[0].d[q] + n * std::sin(a) * std::sin(a);
    const float sxy = near[1].d[q] + 0.15f * wide[1].d[q] - n * std::sin(a) * std::cos(a);
    const float syy = near[2].d[q] + 0.15f * wide[2].d[q] + n * std::cos(a) * std::cos(a);
    angle_.d[q] = 0.5f * std::atan2(2 * sxy, sxx - syy) + 0.5f * kPi;
  }

  const int cell = std::max(2, int(width * 0.8f));
  size_t strokes = 0, triedHere = 0;
  // The film goes by painted area: large strokes appear nearly one by one, `every` small ones share a frame.
  float sinceFrame = 0;
  auto frameShare = [&](const Stroke& s) { return 1.f / every + s.width * 0.5f * s.path.size() / (0.01f * w * h); };
  const double started = omp_get_wtime();
  double told = started;
  std::vector<Undo> undo(omp_get_max_threads());
  float errorBefore = error();
  size_t strokesBefore = 0;
  for (int round = 0; round < pass.rounds; ++round) {
    if (round > 0) {  // on to a smaller brush when this one no longer brings the work forward
      const float e = error();
      if (strokes >= quota || strokes - strokesBefore < 1 + quota / 50 || (pass.kind != Pass::scrape && pass.kind != Pass::build && !pass.coat && width > 0.02f * std::min(w, h) && e > 0.985f * errorBefore)) break;
      if (pass.kind == Pass::scrape) findRidges();
      if (pass.kind == Pass::build) findLack(width);
      strokesBefore = strokes;
      errorBefore = e;
    }
    Rng rng(seed_ * 7919 + index * 104729 + round);
    const int ox = -int(rng.next() % cell), oy = -int(rng.next() % cell);
    std::vector<Point> cells;
    for (int y = oy; y < h; y += cell)
      for (int x = ox; x < w; x += cell) cells.push_back({float(x), float(y)});
    for (size_t i = cells.size(); i > 1; --i) std::swap(cells[i - 1], cells[rng.next() % i]);
    // The work is paid by the stroke: it goes first where it promises most, with a third of chance in the order.
    std::vector<std::pair<float, Point>> order(cells.size());
    std::vector<float> chance(cells.size());
    for (float& c : chance) c = std::exp(0.5f * rng.gaussian());
#pragma omp parallel for
    for (size_t i = 0; i < cells.size(); ++i) order[i] = {-chance[i] * promise(pass, int(cells[i].x), int(cells[i].y), cell), cells[i]};
    std::stable_sort(order.begin(), order.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    for (size_t i = 0; i < cells.size(); ++i) cells[i] = order[i].second;
    if (pass.drawn) {  // these are known, and their order too
      cells.clear();
      for (size_t i = 0; i < scene_.drawn.size(); ++i)
        if (scene_.drawn[i].group == pass.drawn) cells.push_back({float(i), 0});
    }
    size_t enough = pass.rounds > 1 && round + 1 < pass.rounds ? quota * (round + 2) / (pass.rounds + 1) : quota;
    if (!pass.drawn && (pass.kind == Pass::opaque || pass.kind == Pass::value)) {  // from shadow to light among the best places
      const size_t best = std::min(cells.size(), enough - std::min(enough, strokes));
      std::stable_sort(cells.begin(), cells.begin() + best, [&](const Point& a, const Point& b) {
        auto tone = [&](const Point& c) { return int(6 * goal_.clamped(int(c.x) + cell / 2, int(c.y) + cell / 2).x); };
        return tone(a) < tone(b);
      });
    }
    // Strokes that lie apart can be made at the same time with the same result as one after the other.
    const size_t chunk = 128;
    float yield = 0.5f;  // strokes that stay for each place tried, leaky: when it is too low the brush is put away
    for (size_t from = 0; from < cells.size() && strokes < enough && yield > patience; from += chunk) {
      const int n = int(std::min(chunk, cells.size() - from));
      std::vector<Plan> plans(n);
      const uint64_t base = rng.next();
#pragma omp parallel for schedule(dynamic, 4)
      for (int i = 0; i < n; ++i)
        plans[i] = pass.drawn ? planDrawn(index, scene_.drawn[size_t(cells[from + i].x)], base + i) : plan(pass, index, std::max(0, int(cells[from + i].x)), std::max(0, int(cells[from + i].y)), cell, base + i);
      // A pile of nearly the wanted colour that lies on the palette will do; else its recipe is looked for, and the knife
      // mixes it from the tubes.
      const bool glaze = pass.kind == Pass::glaze;
      const float tolerance = glaze ? 0.f : pass.kind == Pass::value || pass.kind == Pass::draw ? 0.02f : 0.014f - 0.007f * style_.unity;
      std::map<uint64_t, Request> wanted;
      auto want = [&](uint64_t key, const Request& r) {
        if (!piles_.count(key) && palette_.find(r.target, r.medium, tolerance, glaze) < 0) wanted.emplace(key, r);
      };
      for (const Plan& p : plans)
        if (p.good && !p.stroke[0].clean) {
          want(p.second ? p.light : p.pile, p.second ? p.lightRequest : p.request);
          if (p.second) want(p.pile, p.request), want(p.second, p.secondRequest);
        }
      std::vector<std::pair<uint64_t, Request>> list(wanted.begin(), wanted.end());
      std::vector<Pile> mixed(list.size());
#pragma omp parallel for schedule(dynamic, 1)
      for (size_t i = 0; i < list.size(); ++i) mixed[i] = mixer_.mix(list[i].second);
      for (size_t i = 0; i < list.size(); ++i) piles_.emplace(list[i].first, mixed[i]);
      auto fill = [&](uint64_t key, const Request& r, const Plan& p, float width, double volume, uint64_t seed, Palette::Spot& spot) {
        int pile = palette_.find(r.target, r.medium, tolerance, glaze);
        if (pile < 0) {
          if (!piles_.count(key)) piles_.emplace(key, mixer_.mix(r));  // its pile was scraped off a moment ago
          pile = palette_.mix(r.target, piles_.at(key).recipe, volume, p.folds, glaze);
        }
        return palette_.load(pile, width, volume, seed, spot);
      };
      auto meanOf = [](const std::array<Mixture, kLoadSamples>& a) {
        Mixture m{};
        for (const Mixture& s : a)
          for (int c = 0; c < kComponents; ++c) m[c] += s[c] / kLoadSamples;
        return m;
      };
      const double cube = double(canvas_.pixel) * canvas_.pixel;
      std::vector<int> waiting;
      for (int i = 0; i < n; ++i) {
        Plan& p = plans[i];
        if (!p.good) continue;
        waiting.push_back(i);
        if (p.stroke[0].clean) continue;
        // The brush is loaded once for all the ways to make the stroke: with as much as the one that needs most.
        for (int k = 0; k < p.candidates; ++k) p.volume = std::max(p.volume, double(p.stroke[k].thickness) * p.stroke[k].width * p.stroke[k].reach * cube);
        const float width = p.stroke[0].width * canvas_.pixel;
        p.taken = fill(p.pile, p.request, p, width, p.volume, p.stroke[0].seed, p.spot);
        const Mixture mean = meanOf(p.taken);
        Mixture light{}, dark{};
        if (p.second) {  // the two corners of a double-loaded brush
          std::array<Mixture, kLoadSamples> other;
          Palette::Spot spot;
          p.secondVolume = 0.5 * p.volume;
          p.secondTaken = fill(p.second, p.secondRequest, p, width, p.secondVolume, p.stroke[0].seed + 1, p.secondSpot);
          other = fill(p.light, p.lightRequest, p, width, p.secondVolume, p.stroke[0].seed + 2, spot);
          light = meanOf(other), dark = meanOf(p.secondTaken);
          p.lightSpot = spot, p.lightTaken = other;
        }
        for (int k = 0; k < p.candidates; ++k) {
          Stroke& s = p.stroke[k];
          const float oil = s.recipe[kMedium];
          s.recipe = s.streaked ? light : mean;
          if (s.streaked) s.second = dark;
          else s.load.assign(p.taken.begin(), p.taken.end());
          if (oil > 0) {  // oil from the dipper: the same pigments, further apart
            const double had = s.recipe[kMedium], gets = std::min(0.85, had + oil);
            p.dipper[k] = std::max(0., p.volume * (gets - had) / (1 - gets));
            auto thin = [&](Mixture& m) {
              const float medium = std::min(0.85f, m[kMedium] + oil), k = (1 - medium) / std::max(1e-6f, 1 - m[kMedium]);
              for (int c = 0; c < kMedium; ++c) m[c] *= k;
              m[kMedium] = medium;
            };
            thin(s.recipe);
            if (s.streaked) thin(s.second);  // the dark side of the brush goes into the dipper too
            for (Mixture& m : s.load) thin(m);
          }
        }
      }
      triedHere += waiting.size();
      const size_t places = waiting.size(), had = strokes;
      while (!waiting.empty()) {
        std::vector<int> wave, later;
        for (int i : waiting) {
          bool free = true;  // must not overlap this wave, nor an earlier stroke that had to wait
          for (const auto* v : {&wave, &later})
            for (int j : *v)
              if (plans[i].x0 <= plans[j].x1 && plans[j].x0 <= plans[i].x1 && plans[i].y0 <= plans[j].y1 && plans[j].y0 <= plans[i].y1) {
                free = false;
                break;
              }
          (free ? wave : later).push_back(i);
        }
        if (strokes >= enough) break;
        if (wave.size() > enough - strokes) wave.resize(enough - strokes);
        std::vector<int> used(wave.size());
#pragma omp parallel for schedule(dynamic, 1)
        for (size_t i = 0; i < wave.size(); ++i) execute(pass, plans[wave[i]], undo[omp_get_thread_num()], used[i]);
        for (int i : wave) {
          for (const auto& [q, c] : plans[i].changed) seen_.d[q] = c;
          plans[i].changed = {};
        }
        for (size_t i = 0; i < wave.size(); ++i) {  // paint of tries that were wiped off goes back to its pile
          Plan& p = plans[wave[i]];
          if (p.stroke[0].clean) continue;
          const bool streaked = used[i] >= 0 && p.stroke[used[i]].streaked;
          if (used[i] < 0 || streaked) palette_.putBack(p.spot, p.taken, p.volume);
          if (p.second && !streaked) palette_.putBack(p.secondSpot, p.secondTaken, p.secondVolume), palette_.putBack(p.lightSpot, p.lightTaken, p.secondVolume);
          p.volume = p.secondVolume = 0;
        }
        for (size_t i = 0; i < wave.size(); ++i)
          if (used[i] >= 0) {
            const Plan& p = plans[wave[i]];
            fromDipper += p.dipper[used[i]];
            for (size_t c = 0; c < p.laid.size(); ++c) onCanvas[c] += p.laid[c];
            records.push_back({index, plans[wave[i]].stroke[used[i]]}), ++strokes, sinceFrame += frameShare(plans[wave[i]].stroke[used[i]]);
          }
        waiting.swap(later);
        if (watch && every && sinceFrame >= 1) watch(pass.name, records.size()), sinceFrame = 0;
      }
      for (const Plan& p : plans)  // the money ran out before these
        if (p.volume > 0) {
          palette_.putBack(p.spot, p.taken, p.volume);
          if (p.second) palette_.putBack(p.secondSpot, p.secondTaken, p.secondVolume), palette_.putBack(p.lightSpot, p.lightTaken, p.secondVolume);
        }
      if (places >= 16) yield += 0.25f * (float(strokes - had) / places - yield);
      const double now = omp_get_wtime();
      if (now - told > 60) {
        const double done = (round + double(from + n) / cells.size()) / pass.rounds;
        std::printf("  %s: %.0f %% of the pass, %zu strokes, %.0f s spent, about %.0f s left in the pass\n", pass.name.c_str(),
                    100 * done, strokes, now - started, (now - started) * (1 - done) / done);
        std::fflush(stdout);
        told = now;
      }
    }
  }
  tried += triedHere;
  canvas_.level(2);
  if (!pass.wet) canvas_.dry();  // each coat sets before the next: from now on it can only be painted over or varnished; in the place of the sitter it may be scraped, before the first colour and after the first coat
  refreshSeen();
  std::printf("%-24s brush %5.4f m  %5zu strokes (%5zu paid for) of %5zu places  error %.4f  %.1f s\n", pass.name.c_str(), pass.width, strokes, quota,
              triedHere, error(), omp_get_wtime() - started);
  std::fflush(stdout);
  if (watch) watch(pass.name, records.size());
}
