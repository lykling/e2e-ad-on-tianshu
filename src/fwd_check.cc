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

// Forward-contract probe: runs the SAME staged computation as
// PilotNet::forward on an exact (3, 66, 200) float32 tensor dumped by the
// trainer's side, bypassing all preprocessing, and optionally writes each
// stage's activations (argv[3]) for per-layer diffing against torch.

#include <cstdio>
#include <string>
#include <vector>

#include "messages.h"
#include "pilotnet.h"

namespace {

void dump(const std::string& dir, const char* name, const std::vector<float>& data) {
  FILE* f = std::fopen((dir + "/" + name).c_str(), "wb");
  if (f == nullptr) {
    return;
  }
  static_cast<void>(std::fwrite(data.data(), sizeof(float), data.size(), f));
  static_cast<void>(std::fclose(f));
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    static_cast<void>(std::fprintf(stderr,
                                    "usage: fwd_check <weights.bin> <tensor.f32> [dumpdir] [cmd] [v m/s]\n"
                                    "       cmd: 0 straight / 1 left / 2 right (default 0)\n"
                                    "       v: ego speed input for the speed plane (default 0)\n"
                                    "       prints: <steer rad> <v_des m/s>\n"));
    return 2;
  }
  e2e::PilotNet net;
  if (!net.load(argv[1])) {
    static_cast<void>(std::fprintf(stderr, "error: cannot load weights '%s'\n", argv[1]));
    return 3;
  }
  FILE* f = std::fopen(argv[2], "rb");
  if (f == nullptr) {
    static_cast<void>(std::fprintf(stderr, "error: cannot open tensor '%s'\n", argv[2]));
    return 4;
  }
  DriveTensor t{};
  if (std::fread(t.x.data(), sizeof(float), t.x.size(), f) != t.x.size()) {
    static_cast<void>(std::fprintf(stderr, "error: short tensor file\n"));
    return 5;
  }
  static_cast<void>(std::fclose(f));
  // Optional command (0 straight / 1 left / 2 right) selects the one-hot
  // planes appended by the forward pass; the optional v argument [m/s]
  // drives the speed plane through the same byte quantization the
  // bridge uses (v * kSpeedQuant).
  if (argc >= 5) {
    t.cmd = static_cast<std::uint8_t>(std::atoi(argv[4]));
  }
  if (argc >= 6) {
    const float v_in = std::atof(argv[5]);
    const int quant = static_cast<int>(v_in * e2e::kSpeedQuant + 0.5F);
    t.v = static_cast<std::uint8_t>(quant < 0 ? 0 : (quant > 255 ? 255 : quant));
  }
  const e2e::DriveOut out = net.forward(t);
  static_cast<void>(std::printf("%.6f %.6f\n", static_cast<double>(out.steer),
                                static_cast<double>(out.v_des)));
  if (argc == 4) {
    net.dump_stages(t, argv[3]);
    net.dump_raw(argv[3]);
  }
  return 0;
}

