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
  // Input assembly: 3 YUV planes + 3 one-hot command planes. Legacy
  // 3-channel blobs carry zeroed command weights, so the planes are
  // inert there and the pass degrades to the pure-image net.
  constexpr std::size_t plane = static_cast<std::size_t>(kInH) * kInW;
  std::vector<float> cur;
  cur.reserve(kFrameElems * 2);
  cur.insert(cur.end(), in.x.begin(), in.x.end());
  for (int c = 0; c < 3; ++c) {
    const float v = (in.cmd <= 2 && static_cast<int>(in.cmd) == c) ? 1.0F : 0.0F;
    cur.insert(cur.end(), plane, v);
  }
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

std::size_t PilotNet::cmd_param_count() {
  // 1-wide head: one fewer output row (10 weights) and one fewer bias.
  return param_count() - (static_cast<std::size_t>(kFcSpec[sizeof(kFcSpec) / sizeof(kFcSpec[0]) - 2]) + 1);
}

std::size_t PilotNet::legacy_param_count() {
  const std::size_t cmd_taps = static_cast<std::size_t>(kConvSpec[0].out_c) * 3 *
                               static_cast<std::size_t>(kConvSpec[0].k) * kConvSpec[0].k;
  return cmd_param_count() - cmd_taps;
}

bool PilotNet::load(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    return false;
  }
  const std::streamsize bytes = file.tellg();
  const std::size_t want = param_count() * sizeof(float);
  const std::size_t cmd1 = cmd_param_count() * sizeof(float);
  const std::size_t legacy = legacy_param_count() * sizeof(float);
  if (bytes < 0 || (static_cast<std::size_t>(bytes) != want &&
                    static_cast<std::size_t>(bytes) != cmd1 &&
                    static_cast<std::size_t>(bytes) != legacy)) {
    static_cast<void>(std::fprintf(stderr,
                                    "pilotnet: '%s' is %zd bytes, expected %zu "
                                    "(or cmd1 %zu / legacy %zu; layout mismatch?)\n",
                                    path.c_str(), static_cast<long>(bytes), want, cmd1, legacy));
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
  // Older layouts expand to the current one in two prefix-compatible
  // steps: (1) a legacy 3-channel blob zero-pads conv1's command taps
  // per filter; (2) a 1-wide head appends 10 zero speed weights plus a
  // cruise bias, so steer-only blobs keep driving at kCruiseNorm speed.
  std::vector<float> old(static_cast<std::size_t>(bytes) / sizeof(float));
  file.read(reinterpret_cast<char*>(old.data()), bytes);  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
  if (!file) {
    return false;
  }
  if (static_cast<std::size_t>(bytes) == legacy) {
    std::vector<float> cmd_blob(cmd_param_count());
    constexpr int out0 = 24;   // kConvSpec[0].out_c
    constexpr int k0 = 5;      // kConvSpec[0].k
    constexpr std::size_t old_taps = 3 * static_cast<std::size_t>(k0) * k0;
    constexpr std::size_t new_taps = 6 * static_cast<std::size_t>(k0) * k0;
    std::size_t copied = 0;
    for (int oc = 0; oc < out0; ++oc) {
      std::copy_n(old.begin() + static_cast<std::ptrdiff_t>(copied), old_taps,
                  cmd_blob.begin() + static_cast<std::ptrdiff_t>(
                                         static_cast<std::size_t>(oc) * new_taps));
      copied += old_taps;
    }
    std::copy_n(old.begin() + static_cast<std::ptrdiff_t>(copied),
                old.size() - copied,
                cmd_blob.begin() + static_cast<std::ptrdiff_t>(out0 * new_taps));
    old = std::move(cmd_blob);
  }
  w_.assign(param_count(), 0.0F);
  // The cmd1 blob shares everything up to the steer weight row; its tail
  // bias must jump over the newly inserted (zeroed) speed row to keep
  // the steer path bit-identical, with the cruise bias landing last.
  const std::size_t n1 = cmd_param_count();
  constexpr std::size_t speed_row = 10;  // kFcSpec last-but-one width
  std::copy(old.begin(), old.end() - 1, w_.begin());
  w_[n1 - 1 + speed_row] = old.back();
  w_.back() = kCruiseNorm;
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
