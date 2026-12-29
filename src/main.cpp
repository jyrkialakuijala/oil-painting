// oilpaint: paints a photograph in oil. Normally started by paint.py, which prepares the photograph and the masks.
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>

#include "painter.h"
#include "recording.h"
#include "render.h"

namespace {
struct Options {
  std::map<std::string, std::string> v = {
      {"photo", ""},      {"masks", ""},   {"out", "out"},     {"data", "data/pigments.csv"}, {"support", "linen"},
      {"primed", "1"},    {"palette", "auto"}, {"knife", "background"}, {"height", "0.4"},    {"strokes", "10000"},
      {"depth", "0.6"},   {"seed", "1"},   {"varnish", "0.35"}, {"stages", "0"},              {"frames", "0"}, {"reduce", "1"}, {"eye", "0.1"}, {"patience", "0.05"}, {"lamp", "0.5"}, {"style", "classical"}, {"freedom", "-1"}, {"abstraction", "-1"}};
  const std::string& operator[](const std::string& k) const { return v.at(k); }
  float number(const std::string& k) const { return std::stof(v.at(k)); }
};

void savePiles(const std::string& path, const Painter& painter, const PaintSet& paints) {
  std::ofstream f(path);
  f << "pass,oklab_l,oklab_a,oklab_b,mixing_error,medium";
  for (const auto& n : paints.names) f << ',' << n;
  f << '\n';
  for (const auto& [key, p] : painter.piles()) {
    f << (key >> 63 ? std::string("glaze") : std::to_string(key >> 48)) << ',' << p.got.x << ',' << p.got.y << ',' << p.got.z << ',' << p.error << ',' << p.recipe[kMedium];
    for (int c = 0; c < paints.count(); ++c) f << ',' << p.recipe[c];
    f << '\n';
  }
}
template <class T>
void write(std::ofstream& f, const T* d, size_t n) {
  f.write(reinterpret_cast<const char*>(d), std::streamsize(n * sizeof(T)));
}
void saveRecording(const std::string& path, const Painter& painter, const Canvas& canvas, const std::vector<Pass>& layers,
                   const std::string& support, bool primed, uint64_t seed) {
  std::ofstream f(path, std::ios::binary);
  auto word = [&](int32_t v) { write(f, &v, 1); };
  int kind = 0;
  while (kind < 2 && support != kSupports[kind]) ++kind;
  word(int32_t(kRecordingMagic)), word(canvas.w), word(canvas.h), write(f, &canvas.pixel, 1), word(kind), word(primed), write(f, &seed, 1);
  word(int32_t(layers.size() + 1)), word(int32_t(painter.records.size()));
  write(f, canvas.paints.K, kComponents), write(f, canvas.paints.S, kComponents);
  for (size_t i = 0; i <= layers.size(); ++i) {  // pass 0 is the toned ground
    char name[32] = {};
    std::snprintf(name, sizeof name, "%s", i ? layers[i - 1].name.c_str() : "toned ground");
    word(i && layers[i - 1].wet), write(f, name, 32);
  }
  for (const auto& r : painter.records) {
    const Stroke& s = r.stroke;
    const int n = int(s.path.size());
    word(r.pass), word(int(s.tool)), word(s.streaked | s.clean << 1), word(n);
    write(f, &s.width, 1), write(f, &s.thickness, 1), write(f, &s.reach, 1), write(f, &s.seed, 1), write(f, s.recipe.v, kComponents), write(f, s.second.v, kComponents);
    for (int j = 0;; j += kPointStep) {
      const Point p = s.path[size_t(std::min(j, n - 1))];
      const int16_t v[2] = {int16_t(std::clamp(std::lround(p.x * kPointScale), -32768L, 32767L)), int16_t(std::clamp(std::lround(p.y * kPointScale), -32768L, 32767L))};
      write(f, v, 2);
      if (j >= n - 1) break;
    }
  }
  if (!f) throw std::runtime_error("cannot write " + path);
}
}  // namespace

int main(int argc, char** argv) try {
  Options o;
  for (int i = 1; i < argc; i += 2) {
    const std::string k = std::strncmp(argv[i], "--", 2) ? "" : argv[i] + 2;
    if (!o.v.count(k) || i + 1 >= argc) throw std::runtime_error(std::string("bad option: ") + argv[i]);
    o.v[k] = argv[i + 1];
  }
  const ColorImage photo = readPng(o["photo"]), masks = readPng(o["masks"]);
  if (photo.w != masks.w || photo.h != masks.h) throw std::runtime_error("the photo and the masks differ in size");
  const uint64_t seed = std::stoull(o["seed"]);
  Style style = styleByName(o["style"]);
  if (o.number("freedom") >= 0) style.freedom = std::min(1.f, o.number("freedom"));
  if (o.number("abstraction") >= 0) style.abstraction = std::min(1.f, o.number("abstraction"));
  const std::string palette = o["palette"] == "auto" ? style.palette : o["palette"];
  const PaintSet paints = loadPaints(o["data"], paletteByName(palette));
  Canvas canvas(photo.w, photo.h, o.number("height") / photo.h, paints);
  const bool primed = o["primed"] != "0";
  canvas.prepareSupport(o["support"], primed, seed + 100);
  std::printf("canvas %d x %d, %.3f m x %.3f m, %s%s, palette %s\n", canvas.w, canvas.h, canvas.w * canvas.pixel,
              canvas.h * canvas.pixel, o["support"].c_str(), primed ? ", primed" : ", raw", palette.c_str());
  const Scene scene = lookAt(photo, masks, paints, o.number("depth"), style);
  const std::string out = o["out"];
  {
    ColorImage t(photo.w, photo.h);
    for (size_t i = 0; i < t.d.size(); ++i) {
      const Color c = oklabToLinear(scene.target.d[i]);
      t.d[i] = {srgbEncode(c.x), srgbEncode(c.y), srgbEncode(c.z)};
    }
    writePng(out + "/target.png", t);
  }
  const Mixer mixer(paints);
  Painter painter(canvas, scene, mixer, style, seed);
  Light light;
  light.varnish = 0;
  const int shrink = std::max(1, int(o.number("reduce")));
  const bool stages = o["stages"] != "0";
  painter.eye = o.number("eye");
  painter.patience = o.number("patience");
  painter.lamp = o.number("lamp");
  painter.every = size_t(o.number("frames"));
  int stage = 0, frame = 0;
  painter.watch = [&](const std::string&, size_t) {
    char name[64];
    if (painter.every) {
      std::snprintf(name, sizeof name, "/frames/%05d.png", frame++);
      writePng(out + name, reduce(render(canvas, light), std::max(1, canvas.h / 1000)));
    }
  };
  auto saveStage = [&](const std::string& pass) {
    if (!stages) return;
    char name[32];
    std::snprintf(name, sizeof name, "/stages/%02d ", stage++);
    std::string file = name + pass + ".png";
    for (char& c : file)
      if (c == ' ' || c == ',') c = '_';
    writePng(out + file, reduce(render(canvas, light), shrink));
  };
  const float* g = style.ground;
  if (primed)
    painter.tone({{"Raw Umber", g[0]}, {"Burnt Sienna", g[1]}, {"Yellow Ochre", g[2]}, {"Titanium White", g[3]}}, style.groundThickness, 0.6f);
  saveStage("toned ground");
  // Payment is by the stroke. What a layer does not need goes on to the later ones.
  const std::vector<Pass> layers = painter.layers(o["knife"]);
  const size_t before = painter.records.size();
  const size_t paid = size_t(std::max(1.f, o.number("strokes")));
  float shares = 0;
  for (const Pass& p : layers) shares += p.share;
  for (const Pass& p : layers) {
    const size_t made = painter.records.size() - before;
    painter.run(p, size_t(double(paid - std::min(paid, made)) * std::min(1.f, p.share / shares) + 0.5));
    shares -= p.share;
    saveStage(p.name);
  }
  canvas.dry();
  {  // the painting in even light without relief: for the judges
    ColorImage flat(canvas.w, canvas.h);
#pragma omp parallel for
    for (size_t q = 0; q < flat.d.size(); ++q) {
      const Color c = filmColor(paints, canvas.wet[q].v, canvas.base[q].v, colorWeights());
      flat.d[q] = {srgbEncode(c.x), srgbEncode(c.y), srgbEncode(c.z)};
    }
    writePng(out + "/flat.png", flat);
  }
  light.varnish = o.number("varnish");
  writePng(out + "/painting.png", reduce(render(canvas, light), shrink));
  Light raking = light;
  raking.elevation = 0.25f, raking.ambient = 0.15f;
  writePng(out + "/raking_light.png", reduce(render(canvas, raking), shrink));
  Plane z(canvas.w, canvas.h);
  z.d = canvas.relief;
  std::vector<float> sorted = z.d;
  std::sort(sorted.begin(), sorted.end());
  const float lo = sorted[sorted.size() / 1000], hi = sorted[sorted.size() - 1 - sorted.size() / 1000];
  writePng16(out + "/height.png", z, lo, hi);
  std::printf("relief: %.2e m .. %.2e m (0.1 %% .. 99.9 %%)\n", lo, hi);
  savePiles(out + "/piles.csv", painter, paints);
  saveRecording(out + "/strokes.bin", painter, canvas, layers, o["support"], primed, seed);
  {
    std::ofstream f(out + "/strokes.csv");
    f << "number,pass,tool,width_m,thickness_m,medium,length_m,x_m,y_m\n";
    static const char* tools[] = {"flat", "filbert", "round", "soft", "knife"};
    for (size_t i = 0; i < painter.records.size(); ++i) {
      const auto& r = painter.records[i];
      f << i << ',' << r.pass << ',' << (r.stroke.clean ? "clean " : r.stroke.streaked ? "streaked " : "") << tools[int(r.stroke.tool)] << ',' << r.stroke.width * canvas.pixel << ','
        << r.stroke.thickness << ',' << r.stroke.recipe[kMedium] << ',' << 0.5f * r.stroke.path.size() * canvas.pixel << ',' << r.stroke.path[0].x * canvas.pixel << ','
        << r.stroke.path[0].y * canvas.pixel << '\n';
    }
  }
  {  // for the WebGPU viewer: size, then height (m), oil, and the reflectance of the dry paint in 16 bands
    std::ofstream f(out + "/object.bin", std::ios::binary);
    const float head[4] = {float(canvas.w), float(canvas.h), canvas.pixel, float(kBands)};
    write(f, head, 4), write(f, canvas.relief.data(), canvas.relief.size()), write(f, canvas.oil.data(), canvas.oil.size());
    write(f, canvas.base[0].v, canvas.base.size() * kBands);
    if (!f) throw std::runtime_error("cannot write " + out + "/object.bin");
  }
  std::printf("%zu strokes kept of %zu tried, %zu piles mixed, error %.4f\n", painter.records.size(), painter.tried,
              painter.piles().size(), painter.error());
} catch (const std::exception& e) {
  std::fprintf(stderr, "oilpaint: %s\n", e.what());
  return 1;
}
