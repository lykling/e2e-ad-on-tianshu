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

// PilotNet drive app on one declarative TIANSHU flow: camera source ->
// RGB-to-YUV normalization -> PilotNet forward -> steering eval sink,
// with a per-message SLA and lineage.
//
// Two source modes: synthetic (default; milestone-0 smoke) and dataset
// replay (milestone 1: E2E_DATA_DIR points at a Udacity-CH2-shaped
// directory with steering.csv + center/ frames — see data/README.md;
// tools/make_fixture.py generates a small local fixture). With trained
// weights the eval sink reports steering MAE against the recording.

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

#include "dataset.h"
#include "messages.h"
#include "pilotnet.h"

#include "tianshu/core/lineage.h"
#include "tianshu/dsl/dsl_runtime.h"
#include "tianshu/dsl/flow.h"
#include "tianshu/sla/sla_analyzer.h"

namespace {

struct EvalStats {
  std::uint64_t frames = 0;
  double sum = 0.0;
  double abs_err_sum = 0.0;  // replay mode: |predicted - recorded| [rad]
  float vmin = 0.0F;
  float vmax = 0.0F;
  bool seen = false;
  std::string lineage;
};

}  // namespace

int main() try {
  e2e::Dataset dataset;
  const char* data_dir_env = std::getenv("E2E_DATA_DIR");
  const bool replay = data_dir_env != nullptr;
  if (replay && !dataset.load(data_dir_env)) {
    return 3;
  }
  std::string weights_path = "weights/pilotnet.bin";
  if (const char* env = std::getenv("E2E_WEIGHTS"); env != nullptr) {
    weights_path = env;
  }

  e2e::PilotNet net;
  const bool trained = net.load(weights_path);
  if (!trained) {
    net.load_zero();
  }

  EvalStats stats;
  // Offline evaluation: shrink the replay interval to sweep the whole
  // segment quickly (still one frame per flow message; SLA endpoints
  // measure the real per-message cascade, not wall pacing).
  int interval_ms = 100;
  if (const char* env = std::getenv("E2E_REPLAY_INTERVAL_MS"); env != nullptr) {
    interval_ms = std::max(1, std::atoi(env));
  }
  const int run_ms = replay ? static_cast<int>(dataset.size()) * interval_ms + 5000 : 3000;
  tianshu::dsl::FlowBuilder builder("pilotnet_drive");

  // Camera source, two modes: dataset replay (milestone 1) or the
  // deterministic synthetic stripe pattern (milestone 0). The replay
  // loops the dataset for the fixed run window; a failed decode leaves
  // a zero frame and Dataset::frame prints the reason.
  auto camera = builder.source<DriveFrame>(
      "camera", std::chrono::milliseconds(interval_ms), [&dataset, replay](std::uint64_t t) {
        DriveFrame f{};
        if (replay) {
          static_cast<void>(dataset.frame(t % dataset.size(), &f));
          return f;
        }
        f.t = t;
        for (int y = 0; y < kInH; ++y) {
          for (int x = 0; x < kInW; ++x) {
            for (int c = 0; c < 3; ++c) {
              const float phase = 0.15F * static_cast<float>(x) +
                                  0.05F * static_cast<float>(t) +
                                  1.7F * static_cast<float>(c);
              const float v = 128.0F + (100.0F * std::sin(phase) * std::cos(0.11F * y));
              const float clamped = v < 0.0F ? 0.0F : (v > 255.0F ? 255.0F : v);
              f.px[((static_cast<std::size_t>(y) * kInW) + x) * 3 + c] =
                  static_cast<std::uint8_t>(clamped);
            }
          }
        }
        return f;
      });

  // Preprocess: BT.601 full-range RGB -> YUV planes (CHW), scaled to [0, 1].
  auto yuv = camera.map<DriveTensor>([](const DriveFrame& f) {
    DriveTensor out{};
    out.t = f.t;
    const std::size_t plane = static_cast<std::size_t>(kInH) * kInW;
    for (int y = 0; y < kInH; ++y) {
      for (int x = 0; x < kInW; ++x) {
        const std::size_t rgb = (static_cast<std::size_t>(y) * kInW + x) * 3;
        const float r = static_cast<float>(f.px[rgb]);
        const float g = static_cast<float>(f.px[rgb + 1]);
        const float b = static_cast<float>(f.px[rgb + 2]);
        const std::size_t pos = static_cast<std::size_t>(y) * kInW + x;
        out.x[pos] = ((0.299F * r) + (0.587F * g) + (0.114F * b)) / 255.0F;
        out.x[plane + pos] = ((-0.168736F * r) - (0.331264F * g) + (0.5F * b) + 128.0F) / 255.0F;
        out.x[(2 * plane) + pos] =
            ((0.5F * r) - (0.418688F * g) - (0.081312F * b) + 128.0F) / 255.0F;
      }
    }
    return out;
  }).with_wcet(std::chrono::milliseconds(2));

  // The end-to-end operator: camera tensor -> steering, one forward pass.
  auto cmd = yuv.map<DriveCmd>([&net](const DriveTensor& in) {
    return DriveCmd{.t = in.t, .steer = net.forward(in)};
  }).with_wcet(std::chrono::milliseconds(20));

  cmd.sink([&stats, &dataset, replay](const DriveCmd& c, const tianshu::core::Lineage& lin) {
    ++stats.frames;
    stats.sum += static_cast<double>(c.steer);
    if (replay) {
      const std::size_t idx = static_cast<std::size_t>(stats.frames - 1) % dataset.size();
      stats.abs_err_sum += std::fabs(static_cast<double>(c.steer) -
                                     static_cast<double>(dataset.record(idx).steer_ref));
    }
    if (!stats.seen || c.steer < stats.vmin) {
      stats.vmin = c.steer;
    }
    if (!stats.seen || c.steer > stats.vmax) {
      stats.vmax = c.steer;
    }
    stats.seen = true;
    stats.lineage = lin.describe();
  }).with_sla(tianshu::sla::Sla{.deadline = std::chrono::milliseconds(100)});

  const auto flow = builder.build();
  static_cast<void>(std::printf(
      "== pilotnet_drive: %s mode (weights: %s) ==\n\n"
      "flow: %s\n",
      replay ? "dataset replay" : "synthetic smoke",
      trained ? weights_path.c_str() : "UNTRAINED zero fallback (tools/gen_weights.py)",
      flow.describe().c_str()));
  static_cast<void>(std::printf("%s", flow.sla_report().format().c_str()));

  tianshu::dsl::FlowRuntime runtime;
  runtime.run_for(flow, std::chrono::milliseconds(run_ms));

  for (const auto& stat : runtime.sla_snapshot()) {
    static_cast<void>(std::printf(  // NOLINT(concurrency-mt-unsafe)
        "[sla][runtime] %-16s planned=%lldus p50=%lldns p99=%lldns miss=%llu/%llu\n",
        stat.endpoint.c_str(), static_cast<long long>(stat.deadline.count()),
        static_cast<long long>(stat.p50.count()), static_cast<long long>(stat.p99.count()),
        static_cast<unsigned long long>(stat.miss_count),
        static_cast<unsigned long long>(stat.count)));
  }

  const double mean = stats.frames == 0 ? 0.0 : stats.sum / static_cast<double>(stats.frames);
  static_cast<void>(std::printf(  // NOLINT(concurrency-mt-unsafe)
      "\nframes=%llu  steer mean=%+.4f  min=%+.4f  max=%+.4f [rad]\n",
      static_cast<unsigned long long>(stats.frames), mean,
      static_cast<double>(stats.vmin), static_cast<double>(stats.vmax)));
  if (replay) {
    const double mae =
        stats.frames == 0 ? 0.0 : stats.abs_err_sum / static_cast<double>(stats.frames);
    static_cast<void>(std::printf(  // NOLINT(concurrency-mt-unsafe)
        "steering MAE vs recording: %.4f [rad]%s\n", mae,
        trained ? "" : "  (UNTRAINED weights — plumbing check only)"));
  }
  static_cast<void>(std::printf("last lineage: %.200s%s\n", stats.lineage.c_str(),
                                stats.lineage.size() > 200 ? "..." : ""));

  const bool verdict = stats.frames >= 20 && !stats.lineage.empty();
  static_cast<void>(std::printf("\nverdict: %s (frames=%llu, lineage=%s)\n",
                                verdict ? "PASS" : "FAIL",
                                static_cast<unsigned long long>(stats.frames),
                                stats.lineage.empty() ? "missing" : "ok"));
  return verdict ? 0 : 2;
} catch (const std::exception& e) {
  static_cast<void>(std::fprintf(stderr, "error: %s\n", e.what()));
  return 1;
}
