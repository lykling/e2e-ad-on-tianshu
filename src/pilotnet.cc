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

#include <cmath>
#include <cstdio>
#include <fstream>
#include <utility>

namespace e2e {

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

bool PilotNet::load(const std::string& path) {
  std::ifstream file(path, std::ios::binary | std::ios::ate);
  if (!file) {
    return false;
  }
  const std::streamsize bytes = file.tellg();
  const std::size_t want = param_count() * sizeof(float);
  if (bytes < 0 || static_cast<std::size_t>(bytes) != want) {
    static_cast<void>(std::fprintf(stderr,
                                   "pilotnet: '%s' is %zd bytes, expected %zu "
                                   "(layout mismatch with the layer table?)\n",
                                   path.c_str(), static_cast<long>(bytes), want));
    return false;
  }
  file.seekg(0, std::ios::beg);
  w_.resize(param_count());
  file.read(reinterpret_cast<char*>(w_.data()),  // NOLINT(cppcoreguidelines-pro-type-reinterpret-cast)
            static_cast<std::streamsize>(want));
  ready_ = static_cast<bool>(file);
  return ready_;
}

void PilotNet::load_zero() {
  w_.assign(param_count(), 0.0F);
  ready_ = true;
}

namespace {

float elu(float v) { return v > 0.0F ? v : std::expm1(v); }

}  // namespace

float PilotNet::forward(const DriveTensor& in) const {
  std::vector<float> cur(in.x.begin(), in.x.end());
  int ch = kInC;
  int h = kInH;
  int w = kInW;
  std::size_t off = 0;
  std::vector<float> next;

  for (const ConvSpec& cs : kConvSpec) {
    const int oh = (h - cs.k) / cs.stride + 1;
    const int ow = (w - cs.k) / cs.stride + 1;
    const std::size_t ww = static_cast<std::size_t>(cs.out_c) * static_cast<std::size_t>(cs.in_c) *
                           static_cast<std::size_t>(cs.k) * static_cast<std::size_t>(cs.k);
    next.assign(static_cast<std::size_t>(cs.out_c) * static_cast<std::size_t>(oh) * ow, 0.0F);
    for (int oc = 0; oc < cs.out_c; ++oc) {
      const std::size_t bias_idx = off + ww + static_cast<std::size_t>(oc);
      const std::size_t oc_base = static_cast<std::size_t>(oc) * static_cast<std::size_t>(cs.in_c) *
                                  cs.k * cs.k;
      for (int oy = 0; oy < oh; ++oy) {
        for (int ox = 0; ox < ow; ++ox) {
          float acc = w_[bias_idx];
          for (int ic = 0; ic < cs.in_c; ++ic) {
            const std::size_t ic_base =
                oc_base + static_cast<std::size_t>(ic) * cs.k * cs.k;
            const std::size_t in_plane =
                static_cast<std::size_t>(ic) * static_cast<std::size_t>(h) * w;
            for (int ky = 0; ky < cs.k; ++ky) {
              const std::size_t row_base =
                  in_plane + static_cast<std::size_t>(oy * cs.stride + ky) * w;
              const std::size_t krow = ic_base + static_cast<std::size_t>(ky) * cs.k;
              for (int kx = 0; kx < cs.k; ++kx) {
                acc += w_[krow + static_cast<std::size_t>(kx)] *
                       cur[row_base + static_cast<std::size_t>(ox * cs.stride + kx)];
              }
            }
          }
          next[(static_cast<std::size_t>(oc) * oh + oy) * ow + ox] = elu(acc);
        }
      }
    }
    cur = std::move(next);
    ch = cs.out_c;
    h = oh;
    w = ow;
    off += ww + static_cast<std::size_t>(cs.out_c);
  }

  int prev = kFlat;
  for (std::size_t li = 0; li < sizeof(kFcSpec) / sizeof(kFcSpec[0]); ++li) {
    const int out = kFcSpec[li];
    const std::size_t ww = static_cast<std::size_t>(prev) * static_cast<std::size_t>(out);
    for (int o = 0; o < out; ++o) {
      float acc = w_[off + ww + static_cast<std::size_t>(o)];
      for (int i = 0; i < prev; ++i) {
        acc += w_[off + static_cast<std::size_t>(o) * prev + static_cast<std::size_t>(i)] *
               cur[static_cast<std::size_t>(i)];
      }
      cur[static_cast<std::size_t>(o)] = (li + 1 == sizeof(kFcSpec) / sizeof(kFcSpec[0]))
                                             ? acc  // linear steering output
                                             : elu(acc);
    }
    off += ww + static_cast<std::size_t>(out);
    prev = out;
  }
  return cur[0];
}

}  // namespace e2e
