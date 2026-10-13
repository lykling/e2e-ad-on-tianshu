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

// PilotNet (Bojarski et al., NVIDIA 2017) inference in plain C++: the
// camera-to-steering network that gives this repo its real end-to-end
// operator. Training lives in Python (tools/); inference lives here and
// runs inside a TIANSHU flow component.

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "messages.h"

namespace e2e {

// Layer table. Mirrored in tools/gen_weights.py and tools/train_pilotnet.py
// (the trainer emits exactly this layout) — keep them in sync.
struct ConvSpec {
  int in_c;
  int out_c;
  int k;
  int stride;
};
// First conv input = 3 YUV planes + 3 one-hot command planes + 1
// ego-speed plane (see messages.h). Later-added taps land after each
// filter's earlier taps in plane order, so older blobs zero-pad per
// filter into this layout.
inline constexpr ConvSpec kConvSpec[] = {
    {7, 24, 5, 2}, {24, 36, 5, 2}, {36, 48, 5, 2}, {48, 64, 3, 1}, {64, 64, 3, 1}};
// Two outputs: [steering rad, speed / kSpeedScale]. Mirrored in
// tools/train_pilotnet.py and tools/gen_weights.py — keep in sync.
inline constexpr int kFcSpec[] = {100, 50, 10, 2};
inline constexpr int kFlat = 1 * 18 * 64;  // conv5 output (1 x 18 x 64)
// Speed head/input scale [m/s] and the bias given to warm-started speed
// outputs (a steer-only blob serves like a fixed cruise).
inline constexpr float kSpeedScale = 15.0F;
inline constexpr float kCruiseNorm = 0.35F;
// Speed-plane quantization on the wire: byte value = v [m/s] * 17, so
// the decoded plane constant v/SPEED_SCALE is exactly byte/255.
inline constexpr float kSpeedQuant = 17.0F;

struct DriveOut {
  float steer;  // predicted steering angle [rad]
  float v_des;  // predicted desired speed [m/s]
};

// Weight file layout: one float32 blob, layers in order; per conv layer
// [out*in*k*k weights (out, in, kh, kw)] then [out biases]; then the FC
// chain from the 1152-wide flatten, per layer [out*in weights] then [out].
class PilotNet {
 public:
  // Loads float32 params from `path`; false when missing or size-mismatched.
  [[nodiscard]] bool load(const std::string& path);

  // Deterministic zero-weight fallback: keeps the plumbing runnable with
  // an explicit UNTRAINED banner (outputs hover near zero).
  void load_zero();

  [[nodiscard]] bool ready() const { return ready_; }
  [[nodiscard]] static std::size_t param_count();
  // Older blob sizes accepted by load() (each lacks one history step):
  // no speed-input plane / no speed head / no command planes either.
  [[nodiscard]] static std::size_t sixch_param_count();
  [[nodiscard]] static std::size_t cmd1_param_count();
  [[nodiscard]] static std::size_t legacy_param_count();

  // Runs the forward pass: steering [rad] + desired speed [m/s].
  [[nodiscard]] DriveOut forward(const DriveTensor& in) const;

  // Debug aid: writes each stage's post-activation output to <dir>/
  // cpp_conv{i}.f32 / cpp_fc{i}.f32 for layer-by-layer diffing against
  // the trainer's dumps.
  void dump_stages(const DriveTensor& in, const std::string& dir) const;

  // Debug aid: writes the loaded weight blob and the input tensor as the
  // binary sees them (cpp_weights.f32 / cpp_input.f32).
  void dump_raw(const std::string& dir) const;

 private:
  std::vector<float> w_;
  bool ready_{false};
};

}  // namespace e2e
