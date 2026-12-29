// The one random number generator of the project: xoshiro256** (Blackman & Vigna, 2018), seeded through splitmix64.
#pragma once
#include <cmath>
#include <cstdint>

class Rng {
 public:
  explicit Rng(uint64_t seed) {
    for (uint64_t& w : s_) {
      seed += 0x9E3779B97F4A7C15ull;
      uint64_t x = seed;
      x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
      x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
      w = x ^ (x >> 31);
    }
  }
  uint64_t next() {
    const uint64_t r = rotl(s_[1] * 5, 7) * 9, t = s_[1] << 17;
    s_[2] ^= s_[0];
    s_[3] ^= s_[1];
    s_[1] ^= s_[2];
    s_[0] ^= s_[3];
    s_[2] ^= t;
    s_[3] = rotl(s_[3], 45);
    return r;
  }
  float unit() { return float(next() >> 40) * (1.0f / 16777216.0f); }  // [0, 1)
  float uniform() { return 2 * unit() - 1; }                           // [-1, 1)
  float gaussian() {                                                   // Box and Muller
    const double u = 1.0 - double(next() >> 11) * (1.0 / 9007199254740992.0);
    return float(std::sqrt(-2 * std::log(u)) * std::cos(6.283185307179586 * unit()));
  }

 private:
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t s_[4];
};
