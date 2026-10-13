// Copyright 2026 Pride Leong.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "pilotnet.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <functional>
#include <utility>

namespace e2e {

namespace {

using StageSink = std::function<void(const char*, const std::vector<float>&)>;

float elu(float v) { return v > 0.0F ? v : std::expm1(v); }

DriveOut forward_staged(const DriveTensor& in, const std::vector<float>& w, const StageSink& sink) {
  // Input assembly: 3 YUV planes + 3 one-hot command planes + 1 ego-speed
  // plane. Blobs from older layouts carry zeroed taps for the added
  // planes, so those planes are inert there.
  constexpr std::size_t plane = static_cast<std::size_t>(kInH) * kInW;
  std::vector<float> cur;
  cur.reserve(kFrameElems * 2);
  cur.insert(cur.end(), in.x.begin(), in.x.end());
  for (int c = 0; c < 3; ++c) {
    const float v = (in.cmd <= 2 && static_cast<int>(in.cmd) == c) ? 1.0F : 0.0F;
    cur.insert(cur.end(), plane, v);
  }
  cur.insert(cur.end(), plane,
             static_cast<float>(in.v) / 255.0F);  // byte/255 == v/SPEED_SCALE
  int h = kInH;
  int wdim = kInW;
  std::size_t off = 0;
  std::vector<float> next;

  int ci = 0;
  for (const ConvSpec& cs : kConvSpec) {
    const int oh = (h - cs.k) / cs.stride + 1;
    const int ow = (wdim - cs.k) / cs.stride + 1;
    const std::size_t ww = static_cast<std::size_t>(cs.out_c) * static_cast<std::size_t>(cs.in_c) *
                           static_cast<std::size_t>(cs.k) * static_cast<std::size_t>(cs.k);
    next.assign(static_cast<std::size_t>(cs.out_c) * static_cast<std::size_t>(oh) * ow, 0.0F);
    for (int oc = 0; oc < cs.out_c; ++oc) {
      const std::size_t bias_idx = off + ww + static_cast<std::size_t>(oc);
      const std::size_t oc_base = static_cast<std::size_t>(oc) * static_cast<std::size_t>(cs.in_c) *
                                  cs.k * cs.k;
      for (int oy = 0; oy < oh; ++oy) {
        for (int ox = 0; ox < ow; ++ox) {
          float acc = w[bias_idx];
          for (int ic = 0; ic < cs.in_c; ++ic) {
            const std::size_t ic_base =
                oc_base + static_cast<std::size_t>(ic) * cs.k * cs.k;
            const std::size_t in_plane =
                static_cast<std::size_t>(ic) * static_cast<std::size_t>(h) * wdim;
            for (int ky = 0; ky < cs.k; ++ky) {
              const std::size_t row_base =
                  in_plane + static_cast<std::size_t>(oy * cs.stride + ky) * wdim;
              const std::size_t krow = ic_base + static_cast<std::size_t>(ky) * cs.k;
              for (int kx = 0; kx < cs.k; ++kx) {
                acc += w[off + krow + static_cast<std::size_t>(kx)] *
                       cur[row_base + static_cast<std::size_t>(ox * cs.stride + kx)];
              }
            }
          }
          next[(static_cast<std::size_t>(oc) * oh + oy) * ow + ox] = elu(acc);
        }
      }
    }
    cur = std::move(next);
    h = oh;
    wdim = ow;
    off += ww + static_cast<std::size_t>(cs.out_c);
    if (sink) {
      char name[16];
      static_cast<void>(std::snprintf(name, sizeof(name), "conv%d", ++ci));
      sink(name, cur);
    }
  }

  int prev = kFlat;
  constexpr std::size_t kFcCount = sizeof(kFcSpec) / sizeof(kFcSpec[0]);
  for (std::size_t li = 0; li < kFcCount; ++li) {
    const int out = kFcSpec[li];
    const std::size_t ww = static_cast<std::size_t>(prev) * static_cast<std::size_t>(out);
    // A separate output buffer: writing into cur[0..out) in place would
    // corrupt the still-being-read flatten vector (prev >> out).
    std::vector<float> stage(static_cast<std::size_t>(out));
    for (int o = 0; o < out; ++o) {
      float acc = w[off + ww + static_cast<std::size_t>(o)];
      for (int i = 0; i < prev; ++i) {
        acc += w[off + static_cast<std::size_t>(o) * prev + static_cast<std::size_t>(i)] *
               cur[static_cast<std::size_t>(i)];
      }
      stage[static_cast<std::size_t>(o)] = (li + 1 == kFcCount) ? acc : elu(acc);
    }
    cur = std::move(stage);
    off += ww + static_cast<std::size_t>(out);
    prev = out;
    if (sink) {
      char name[16];
      static_cast<void>(std::snprintf(name, sizeof(name), "fc%d", static_cast<int>(li + 1)));
      sink(name, cur);
    }
  }
  return DriveOut{.steer = cur[0], .v_des = cur[1] * kSpeedScale};
}

}  // namespace

std::size_t PilotNet::param_count() {
  std::size_t total = 0;
  for (const ConvSpec& cs : kConvSpec) {
    total += static_cast<std::size_t>(cs.out_c) * static_cast<std::size_t>(cs.in_c) *
             static_cast<std::size_t>(cs.k) * static_cast<std::size_t>(cs.k);
    total += static_cast<std::size_t>(cs.out_c);
  }
  int prev = kFlat;
  for (const int out : kFcSpec) {
    total += static_cast<std::size_t>(prev) * static_cast<std::size_t>(out);
    total += static_cast<std::size_t>(out);
    prev = out;
  }
  return total;
}

std::size_t PilotNet::sixch_param_count() {
  return param_count() - static_cast<std::size_t>(kConvSpec[0].out_c) *
                             static_cast<std::size_t>(kConvSpec[0].k) * kConvSpec[0].k;
}

std::size_t PilotNet::cmd1_param_count() {
  // 1-wide head: one fewer output row (10 weights) and one fewer bias.
  return sixch_param_count() -
         (static_cast<std::size_t>(kFcSpec[sizeof(kFcSpec) / sizeof(kFcSpec[0]) - 2]) + 1);
}

std::size_t PilotNet::legacy_param_count() {
  const std::size_t cmd_taps = static_cast<std::size_t>(kConvSpec[0].out_c) * 3 *
                               static_cast<std::size_t>(kConvSpec[0].k) * kConvSpec[0].k;
  return cmd1_param_count() - cmd_taps;
}

bool PilotNet::load(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    return false;
  }
  const std::streamsize bytes = file.tellg();
  const std::size_t want = param_count() * sizeof(float);
  const std::size_t sixch = sixch_param_count() * sizeof(float);
  const std::size_t cmd1 = cmd1_param_count() * sizeof(float);
  const std::size_t legacy = legacy_param_count() * sizeof(float);
  if (bytes < 0 || (static_cast<std::size_t>(bytes) != want &&
                    static_cast<std::size_t>(bytes) != sixch &&
                    static_cast<std::size_t>(bytes) != cmd1 &&
                    static_cast<std::size_t>(bytes) != legacy)) {
    static_cast<void>(std::fprintf(stderr,
                                    "pilotnet: '%s' is %zd bytes, expected %zu "
                                    "(or %zu / %zu / %zu; layout mismatch?)\n",
                                    path.c_str(), static_cast<long>(bytes), want,
                                    sixch, cmd1, legacy));
    return false;
  }
  file.seekg(0, std::ios::beg);
  if (static_cast<std::size_t>(bytes) == want) {
    w_.resize(param_count());
    file.read(reinterpret_cast<char*>(w_.data()),  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
              static_cast<std::streamsize>(want));
    ready_ = static_cast<bool>(file);
    return ready_;
  }
  // Older layouts expand to the current one in prefix-compatible steps:
  // (1) a legacy 3-channel blob zero-pads conv1's command and speed
  // taps per filter; (2) a 1-wide head appends 10 zero speed weights
  // plus a cruise bias (before the steer bias) so steer-only blobs keep
  // driving at kCruiseNorm speed; (3) a 6-channel blob zero-pads
  // conv1's speed-plane taps per filter. Every step leaves the steer
  // path bit-identical.
  std::vector<float> old(static_cast<std::size_t>(bytes) / sizeof(float));
  file.read(reinterpret_cast<char*>(old.data()), bytes);  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
  if (!file) {
    return false;
  }
  std::vector<float> cur = std::move(old);
  const std::size_t n6 = sixch_param_count();
  const std::size_t n1 = cmd1_param_count();
  if (cur.size() == legacy_param_count()) {
    constexpr int out0 = 24;   // kConvSpec[0].out_c
    constexpr int k0 = 5;      // kConvSpec[0].k
    constexpr std::size_t taps3 = 3 * static_cast<std::size_t>(k0) * k0;
    constexpr std::size_t taps6 = 6 * static_cast<std::size_t>(k0) * k0;
    std::vector<float> six(cur.size() + out0 * (taps6 - taps3), 0.0F);
    for (int oc = 0; oc < out0; ++oc) {
      std::copy_n(cur.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(oc) * taps3),
                  taps3,
                  six.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(oc) * taps6));
    }
    std::copy_n(cur.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(out0) * taps3),
                cur.size() - static_cast<std::size_t>(out0) * taps3,
                six.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(out0) * taps6));
    cur = std::move(six);
  }
  if (cur.size() == n1) {
    std::vector<float> head(cur.size() + 11, 0.0F);
    std::copy(cur.begin(), cur.end() - 1, head.begin());
    constexpr std::size_t speed_row = 10;  // kFcSpec last-but-one width
    head[n1 - 1 + speed_row] = cur.back();
    head.back() = kCruiseNorm;
    cur = std::move(head);
  }
  if (cur.size() == n6) {
    constexpr int out0 = 24;   // kConvSpec[0].out_c
    constexpr int k0 = 5;      // kConvSpec[0].k
    constexpr std::size_t taps6 = 6 * static_cast<std::size_t>(k0) * k0;
    constexpr std::size_t taps7 = 7 * static_cast<std::size_t>(k0) * k0;
    std::vector<float> seven(cur.size() + out0 * (taps7 - taps6), 0.0F);
    for (int oc = 0; oc < out0; ++oc) {
      std::copy_n(cur.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(oc) * taps6),
                  taps6,
                  seven.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(oc) * taps7));
    }
    std::copy_n(cur.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(out0) * taps6),
                cur.size() - static_cast<std::size_t>(out0) * taps6,
                seven.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(out0) * taps7));
    cur = std::move(seven);
  }
  w_ = std::move(cur);
  ready_ = true;
  return true;
}

void PilotNet::load_zero() {
  w_.assign(param_count(), 0.0F);
  ready_ = true;
}

DriveOut PilotNet::forward(const DriveTensor& in) const {
  return forward_staged(in, w_, nullptr);
}

void PilotNet::dump_stages(const DriveTensor& in, const std::string& dir) const {
  const std::string prefix = dir + "/cpp_";
  forward_staged(in, w_, [&prefix](const char* stage, const std::vector<float>& data) {
    FILE* f = std::fopen((prefix + stage + ".f32").c_str(), "wb");
    if (f != nullptr) {
      static_cast<void>(std::fwrite(data.data(), sizeof(float), data.size(), f));
      static_cast<void>(std::fclose(f));
    }
  });
}

void PilotNet::dump_raw(const std::string& dir) const {
  FILE* f = std::fopen((dir + "/cpp_weights.f32").c_str(), "wb");
  if (f != nullptr) {
    static_cast<void>(std::fwrite(w_.data(), sizeof(float), w_.size(), f));
    static_cast<void>(std::fclose(f));
  }
}

}  // namespace e2e
