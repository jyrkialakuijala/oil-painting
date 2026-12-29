#include <png.h>

#include <cstring>
#include <stdexcept>

#include "image.h"

ColorImage readPng(const std::string& path) {
  png_image img;
  std::memset(&img, 0, sizeof img);
  img.version = PNG_IMAGE_VERSION;
  if (!png_image_begin_read_from_file(&img, path.c_str())) throw std::runtime_error("cannot read " + path);
  img.format = PNG_FORMAT_RGB;
  std::vector<uint8_t> b(PNG_IMAGE_SIZE(img));
  if (!png_image_finish_read(&img, nullptr, b.data(), 0, nullptr)) throw std::runtime_error("bad png " + path);
  ColorImage out(img.width, img.height);
  for (size_t i = 0; i < out.d.size(); ++i) out.d[i] = {b[3 * i] / 255.f, b[3 * i + 1] / 255.f, b[3 * i + 2] / 255.f};
  return out;
}

void writePng(const std::string& path, const ColorImage& c) {
  png_image img;
  std::memset(&img, 0, sizeof img);
  img.version = PNG_IMAGE_VERSION;
  img.width = c.w, img.height = c.h, img.format = PNG_FORMAT_RGB;
  std::vector<uint8_t> b(c.d.size() * 3);
  auto q = [](float v) { return uint8_t(std::clamp(v, 0.f, 1.f) * 255 + 0.5f); };
  for (size_t i = 0; i < c.d.size(); ++i) b[3 * i] = q(c.d[i].x), b[3 * i + 1] = q(c.d[i].y), b[3 * i + 2] = q(c.d[i].z);
  if (!png_image_write_to_file(&img, path.c_str(), 0, b.data(), 0, nullptr)) throw std::runtime_error("cannot write " + path);
}

void writePng16(const std::string& path, const Plane& p, float lo, float hi) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path);
  png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  png_infop info = png_create_info_struct(png);
  if (setjmp(png_jmpbuf(png))) {
    std::fclose(f);
    throw std::runtime_error("cannot write " + path);
  }
  png_init_io(png, f);
  png_set_IHDR(png, info, p.w, p.h, 16, PNG_COLOR_TYPE_GRAY, PNG_INTERLACE_NONE, PNG_COMPRESSION_TYPE_DEFAULT,
               PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png, info);
  std::vector<uint8_t> row(size_t(p.w) * 2);
  for (int y = 0; y < p.h; ++y) {
    for (int x = 0; x < p.w; ++x) {
      const int v = int(std::clamp((p.at(x, y) - lo) / (hi - lo), 0.f, 1.f) * 65535 + 0.5f);
      row[2 * x] = uint8_t(v >> 8), row[2 * x + 1] = uint8_t(v);
    }
    png_write_row(png, row.data());
  }
  png_write_end(png, nullptr);
  png_destroy_write_struct(&png, &info);
  std::fclose(f);
}
