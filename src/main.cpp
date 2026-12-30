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
      {"photo", ""},      {"masks", ""}, {"light", ""}, {"over", ""}, {"cover", ""}, {"drawn", ""}, {"relief", ""}, {"rise", "0.002"}, {"side", "-1"},   {"out", "out"},     {"data", "data/pigments.csv"}, {"support", "linen"},
      {"primed", "1"},    {"palette", "auto"}, {"knife", "background"}, {"height", "0.4"},    {"strokes", "10000"},
      {"depth", "0.6"},   {"seed", "1"},   {"varnish", "-1"}, {"stages", "0"},              {"frames", "0"}, {"reduce", "1"}, {"eye", "0.1"}, {"patience", "0.05"}, {"lamp", "0.5"}, {"goal", "0"}, {"scales", "1"}, {"style", "classical"}, {"freedom", "-1"}, {"abstraction", "-1"}};
  const std::string& operator[](const std::string& k) const { return v.at(k); }
  float number(const std::string& k) const { return std::stof(v.at(k)); }
};

// One stroke a line: group tool width_px thickness_m medium cover own shift r g b points x y x y ...
std::vector<DrawnStroke> readDrawn(const std::string& path) {
  std::vector<DrawnStroke> all;
  if (path.empty()) return all;
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  int group, tool, own, n;
  while (f >> group) {
    DrawnStroke d;
    f >> tool >> d.width >> d.thickness >> d.medium >> d.cover >> own >> d.shift >> d.colour.x >> d.colour.y >> d.colour.z >> n;
    if (!f || group < 1 || group >= kDrawnGroups || tool < 0 || tool > int(Tool::fan) || n < 2 || n > 100000) throw std::runtime_error("bad stroke in " + path);
    d.group = group, d.tool = Tool(tool), d.own = own != 0, d.path.resize(size_t(n));
    for (Point& p : d.path) f >> p.x >> p.y;
    if (!f) throw std::runtime_error("bad stroke in " + path);
    all.push_back(d);
  }
  return all;
}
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
// For the WebGPU viewer: size, then height (m), oil, and the reflectance of the dry paint in 16 bands.
void saveObject(const std::string& path, const Canvas& canvas) {
  std::ofstream f(path, std::ios::binary);
  const float head[4] = {float(canvas.w), float(canvas.h), canvas.pixel, float(kBands)};
  write(f, head, 4), write(f, canvas.relief.data(), canvas.relief.size()), write(f, canvas.oil.data(), canvas.oil.size());
  write(f, canvas.base[0].v, canvas.base.size() * kBands);
  if (!f) throw std::runtime_error("cannot write " + path);
}
void saveRecording(const std::string& path, const Painter& painter, const Canvas& canvas, const std::vector<Pass>& layers,
                   const std::string& support, bool primed, uint64_t seed) {
  std::ofstream f(path, std::ios::binary);
  auto word = [&](int32_t v) { write(f, &v, 1); };
  int kind = 0;
  while (kind < 2 && support != kSupports[kind]) ++kind;
  word(int32_t(kRecordingMagic)), word(kBands), word(kComponents), word(kLoadSamples), word(canvas.w), word(canvas.h), write(f, &canvas.pixel, 1), word(kind), word(primed), write(f, &seed, 1);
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
    word(r.pass), word(int(s.tool)), word(s.streaked | s.clean << 1 | s.scrape << 2 | !s.load.empty() << 3), word(n);
    write(f, &s.width, 1), write(f, &s.thickness, 1), write(f, &s.reach, 1), write(f, &s.seed, 1), write(f, s.recipe.v, kComponents), write(f, s.second.v, kComponents);
    for (const Mixture& m : s.load)
      for (float v : m.v) {
        const uint16_t u = uint16_t(std::lround(std::clamp(v, 0.f, 1.f) * 65535));
        write(f, &u, 1);
      }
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
  if (std::max(photo.w, photo.h) > 32767 / int(kPointScale)) throw std::runtime_error("the recording of the strokes holds at most 4095 points along a side");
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
  Plane lamp;
  if (!o["light"].empty()) {
    const ColorImage l = readPng(o["light"]);
    if (l.w != photo.w || l.h != photo.h) throw std::runtime_error("the photo and the map of the light differ in size");
    lamp = Plane(l.w, l.h);
    for (size_t i = 0; i < l.d.size(); ++i) lamp.d[i] = l.d[i].x;
  }
  ColorImage over;
  Plane cover, loose;
  if (!o["over"].empty() && !o["cover"].empty()) {
    over = readPng(o["over"]);
    const ColorImage c = readPng(o["cover"]);
    if (over.w != photo.w || over.h != photo.h || c.w != photo.w || c.h != photo.h) throw std::runtime_error("the photo and its thin things differ in size");
    cover = loose = Plane(c.w, c.h);  // red: all of it; green: without what the drawn strokes make
    for (size_t i = 0; i < c.d.size(); ++i) cover.d[i] = c.d[i].x, loose.d[i] = c.d[i].y;
  }
  const std::vector<DrawnStroke> drawn = readDrawn(o["drawn"]);
  Scene scene = lookAt(photo, masks, paints, o.number("depth"), style, lamp, over, cover, loose, drawn);
  if (!o["relief"].empty()) {  // red: the form, green: the details, both as a share of `rise` (m); blue: where the cloth stays in view
    const ColorImage r = readPng(o["relief"]);
    if (r.w != photo.w || r.h != photo.h) throw std::runtime_error("the photo and the map of the heights differ in size");
    scene.form = scene.detail = scene.weave = Plane(r.w, r.h);
    float most[3] = {};
    for (size_t i = 0; i < r.d.size(); ++i) {
      scene.form.d[i] = r.d[i].x * o.number("rise"), scene.detail.d[i] = r.d[i].y * o.number("rise"), scene.weave.d[i] = r.d[i].z;
      most[0] = std::max(most[0], r.d[i].x), most[1] = std::max(most[1], r.d[i].y), most[2] = std::max(most[2], r.d[i].z);
    }
    scene.form = blur(scene.form, 1.5f), scene.detail = blur(scene.detail, 0.7f);  // the file has steps of 1/255
    if (most[0] <= 0) scene.form = Plane();
    if (most[1] <= 0) scene.detail = Plane();
    if (most[2] <= 0) scene.weave = Plane();
  }
  const std::string out = o["out"];
  {
    ColorImage t(photo.w, photo.h);
    for (size_t i = 0; i < t.d.size(); ++i) {
      const Color c = oklabToLinear(scene.whole.d[i]);
      t.d[i] = {srgbEncode(c.x), srgbEncode(c.y), srgbEncode(c.z)};
    }
    writePng(out + "/target.png", t);
  }
  if (o["goal"] != "0") return 0;
  const Mixer mixer(paints, style.tubes);
  Painter painter(canvas, scene, mixer, style, seed);
  Light light;
  light.varnish = 0;
  if (o.number("side") > 0) light.azimuth = 3.14159265f - light.azimuth;  // hung so that the lamp comes from where the painted light comes from
  const int shrink = std::max(1, int(o.number("reduce")));
  const bool stages = o["stages"] != "0";
  painter.eye = o.number("eye");
  painter.patience = std::clamp(o.number("patience"), 0.f, 0.49f);  // from 0.5 on no brush would start
  painter.lamp = o.number("lamp"), painter.side = o.number("side") > 0 ? 1.f : -1.f;
  painter.every = size_t(o.number("frames"));
  int stage = 0, frame = 0;
  const Canvas wood = Palette::emptyBoard(paints, seed + 5);
  painter.watch = [&](const std::string&, size_t) {
    char name[64];
    if (painter.every) {
      std::snprintf(name, sizeof name, "/frames/%05d.png", frame++);
      // The painting and beside it the palette.
      const ColorImage left = reduce(render(canvas, light), std::max(1, canvas.h / 1000));
      Canvas board = wood;
      painter.palette().draw(board);
      const ColorImage right = render(board, light);
      ColorImage both((left.w + 16 + right.w + 1) & ~1, (std::max(left.h, right.h) + 1) & ~1, Color{0.14f, 0.137f, 0.122f});
      for (int y = 0; y < both.h; ++y)
        for (int x = 0; x < both.w; ++x) {
          if (x < left.w && y < left.h) both.at(x, y) = left.at(x, y);
          else if (x >= left.w + 16 && x - left.w - 16 < right.w && y < right.h) both.at(x, y) = right.at(x - left.w - 16, y);
        }
      writePng(out + name, both);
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
    {
    // Without umber or sienna on the palette the ground is mixed from black, red and ochre.
    const float u = paints.find("Raw Umber") < 0 ? g[0] : 0.f, s = paints.find("Burnt Sienna") < 0 ? g[1] : 0.f;
    painter.tone({{"Carbon Black", 0.25f * u}, {"Yellow Ochre", 0.75f * u + 0.7f * s}, {"Pyrrole Red", 0.3f * s}, {"Raw Umber", g[0]}, {"Burnt Sienna", g[1]}, {"Yellow Ochre", g[2]}, {"Titanium White", g[3]}, {"Lead White", g[3]}}, style.groundThickness, 0.6f);
  }
  saveStage("toned ground");
  // Payment is by the stroke. What a layer does not need goes on to the later ones.
  std::vector<Pass> layers = painter.layers(o["knife"]);
  const size_t before = painter.records.size();
  size_t paid = size_t(std::max(1.f, o.number("strokes"))), kept = std::min(scene.drawn.size(), paid);  // kept for the drawn strokes
  paid -= kept;
  float shares = 0;
  for (const Pass& p : layers) shares += p.share;
  for (size_t i = 0; i < layers.size(); ++i) {
    if (layers[i].drawn) {
      const size_t had = painter.records.size();
      painter.run(layers[i], scene.drawn.size());
      paid += painter.records.size() - had;
      saveStage(layers[i].name);
      continue;
    }
    const size_t made = painter.records.size() - before;
    if (o["scales"] != "0") painter.decide(layers, i, paid - std::min(paid, made));
    const Pass& p = layers[i];
    size_t quota = size_t(double(paid - std::min(paid, made)) * std::min(1.f, p.share / shares) + 0.5);
    if (p.coat) quota = std::max(quota, (paid - std::min(paid, made)) / 20);  // the background must be covered: nobody corrects it later. It stops when it is
    painter.run(p, quota);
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
  light.varnish = o.number("varnish") >= 0 ? std::min(1.f, o.number("varnish")) : style.varnish;
  writePng(out + "/painting.png", reduce(render(canvas, light), shrink));
  Light raking = light;
  raking.elevation = 0.25f, raking.ambient = 0.15f;
  writePng(out + "/raking_light.png", reduce(render(canvas, raking), shrink));
  Plane z(canvas.w, canvas.h);
  z.d = canvas.relief;
  std::vector<float> sorted = z.d;
  std::sort(sorted.begin(), sorted.end());
  if (!scene.form.d.empty()) std::printf("form: %.2e m off the wanted height (3-norm)\n", painter.lacking());
  const float lo = sorted[sorted.size() / 1000], hi = sorted[sorted.size() - 1 - sorted.size() / 1000];
  writePng16(out + "/height.png", z, lo, hi);
  std::printf("relief: %.2e m .. %.2e m (0.1 %% .. 99.9 %%)\n", lo, hi);
  std::ofstream(out + "/height.csv") << "black_m,white_m\n" << lo << ',' << hi << '\n';  // the scale of height.png
  savePiles(out + "/piles.csv", painter, paints);
  saveRecording(out + "/strokes.bin", painter, canvas, layers, o["support"], primed, seed);
  {
    std::ofstream f(out + "/strokes.csv");
    f << "number,pass,tool,width_m,thickness_m,medium,length_m,x_m,y_m\n";
    static const char* tools[] = {"flat", "filbert", "round", "soft", "knife", "rigger", "fan"};
    for (size_t i = 0; i < painter.records.size(); ++i) {
      const auto& r = painter.records[i];
      f << i << ',' << r.pass << ',' << (r.stroke.scrape ? "scraping " : r.stroke.clean ? "clean " : r.stroke.streaked ? "streaked " : "") << tools[int(r.stroke.tool)] << ',' << r.stroke.width * canvas.pixel << ','
        << r.stroke.thickness << ',' << r.stroke.recipe[kMedium] << ',' << 0.5f * r.stroke.path.size() * canvas.pixel << ',' << r.stroke.path[0].x * canvas.pixel << ','
        << r.stroke.path[0].y * canvas.pixel << '\n';
    }
  }
  {  // the palette at the end of the work: a picture, and what each tube gave
    Canvas board = wood;
    const Palette& palette = painter.palette();
    palette.draw(board);
    writePng(out + "/palette.png", render(board, light));
    saveObject(out + "/palette.bin", board);
    std::ofstream f(out + "/paint_used.csv");
    f << "tube,from_tube_m3,on_brushes_m3,scraped_off_m3,on_palette_m3\n";
    const Mixture rest = palette.onBoard();
    for (int c = 0; c < kComponents; ++c)
      if (c < paints.count() || c == kMedium)
        f << (c == kMedium ? "oil" : paints.names[size_t(c)]) << ',' << palette.fromTubes[c] << ',' << palette.onBrushes[c] << ',' << palette.scrapedOff[c] << ',' << rest[c] << '\n';
    std::printf("palette: %zu piles mixed, %zu times paint added to a pile, %zu squeezes of the tubes\n", palette.mixed, palette.topped, palette.squeezed);
  }
  saveObject(out + "/object.bin", canvas);
  std::printf("%zu strokes kept of %zu tried, %zu recipes, error %.4f\n", painter.records.size(), painter.tried,
              painter.piles().size(), painter.error());
} catch (const std::exception& e) {
  std::fprintf(stderr, "oilpaint: %s\n", e.what());
  return 1;
}
