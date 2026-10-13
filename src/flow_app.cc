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
// RGB-to-YUV normalization -> PilotNet forward -> steering + desired
// speed sink, with a per-message SLA and lineage.
//
// Three source modes: synthetic (default; milestone-0 smoke), dataset
// replay (milestone 1: E2E_DATA_DIR, see data/README.md), and the CARLA
// closed loop (milestone 3: E2E_CARLA=1 — connects to the Python bridge
// in tools/carla_bridge.py over TCP; full 640x480 RGB frames flow in,
// steering and desired speed flow back, the bridge applies them to the
// vehicle). Driving quality in carla mode is not a gate (real-road-
// trained weights vs simulator domain gap); the acceptance is loop
// integrity.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>
#include <vector>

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
  double v_sum = 0.0;        // v_des mean accumulator [m/s]
  float vmin = 0.0F;
  float vmax = 0.0F;
  float v_min = 0.0F;
  float v_max = 0.0F;
  bool seen = false;
  std::string lineage;
};

// CARLA bridge link: TCP client against the Python bridge. The source
// thread blocks in recv (the bridge paces at its tick rate), so the
// lockstep needs no extra synchronization on this side.
constexpr int kCarlaFullFrame = 640 * 480 * 3;

struct CarlaLink {
  int fd = -1;
  bool alive = false;
  std::vector<std::uint8_t> buf;
};

bool recv_all(int fd, void* data, std::size_t n) {
  auto* p = static_cast<std::uint8_t*>(data);
  std::size_t got = 0;
  while (got < n) {
    const ssize_t r = ::recv(fd, p + got, n - got, 0);
    if (r <= 0) {
      return false;
    }
    got += static_cast<std::size_t>(r);
  }
  return true;
}

bool send_all(int fd, const void* data, std::size_t n) {
  const auto* p = static_cast<const std::uint8_t*>(data);
  std::size_t sent = 0;
  while (sent < n) {
    const ssize_t r = ::send(fd, p + sent, n - sent, MSG_NOSIGNAL);
    if (r <= 0) {
      return false;
    }
    sent += static_cast<std::size_t>(r);
  }
  return true;
}

int carla_connect(const std::string& host, int port) {
  for (int attempt = 0; attempt < 40; ++attempt) {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
      return -1;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<std::uint16_t>(port));
    if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
      ::close(fd);
      return -1;
    }
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      const int nodelay = 1;
      static_cast<void>(::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay)));
      return fd;
    }
    ::close(fd);
    struct timespec ts{0, 250 * 1000 * 1000};  // 250ms between attempts
    static_cast<void>(nanosleep(&ts, nullptr));
  }
  return -1;
}

}  // namespace

int main() try {
  e2e::Dataset dataset;
  const char* data_dir_env = std::getenv("E2E_DATA_DIR");
  const bool replay = data_dir_env != nullptr;
  if (replay && !dataset.load(data_dir_env)) {
    return 3;
  }
  CarlaLink link;
  const char* carla_env = std::getenv("E2E_CARLA");
  const bool carla = carla_env != nullptr;
  if (carla) {
    std::string host = "127.0.0.1";
    int port = 24567;
    const std::string value(carla_env);
    const auto colon = value.find(':');
    if (colon != std::string::npos) {
      host = value.substr(0, colon);
      port = std::atoi(value.c_str() + colon + 1);
    }
    link.fd = carla_connect(host, port);
    if (link.fd < 0) {
      static_cast<void>(std::fprintf(stderr, "error: cannot reach the CARLA bridge at %s:%d\n",
                                     host.c_str(), port));
      return 3;
    }
    link.alive = true;
    link.buf.resize(kCarlaFullFrame);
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
  int run_ms = 3000;
  if (replay) {
    run_ms = static_cast<int>(dataset.size()) * interval_ms + 5000;
  } else if (carla) {
    interval_ms = 10;  // the bridge paces the loop via the blocking recv
    int seconds = 30;
    if (const char* env = std::getenv("E2E_CARLA_SECONDS"); env != nullptr) {
      seconds = std::max(5, std::atoi(env));
    }
    run_ms = seconds * 1000 + 3000;
  }
  tianshu::dsl::FlowBuilder builder("pilotnet_drive");

  // Camera source, two modes: dataset replay (milestone 1) or the
  // deterministic synthetic stripe pattern (milestone 0). The replay
  // loops the dataset for the fixed run window; a failed decode leaves
  // a zero frame and Dataset::frame prints the reason.
  auto camera = builder.source<DriveFrame>(
      "camera", std::chrono::milliseconds(interval_ms),
      [&dataset, replay, &link](std::uint64_t t) {
        DriveFrame f{};
        if (link.alive) {
          // Protocol v3 downlink: [u32 len][u8 cmd][u8 v_q][RGB bytes];
          // len counts the RGB payload only. The command byte feeds the
          // net's one-hot planes, v_q (= v m/s * 17) its speed plane.
          std::uint32_t len = 0;
          std::uint8_t nav_cmd = 0;
          std::uint8_t v_q = 0;
          if (recv_all(link.fd, &len, sizeof(len)) && len == kCarlaFullFrame &&
              recv_all(link.fd, &nav_cmd, 1) && recv_all(link.fd, &v_q, 1) &&
              recv_all(link.fd, link.buf.data(), len) &&
              e2e::rgb_to_frame(link.buf.data(), 640, 480, t, &f)) {
            f.cmd = nav_cmd > 2 ? 0 : nav_cmd;
            f.v = v_q;
            return f;
          }
          link.alive = false;  // bridge closed or protocol mismatch
          return f;
        }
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
    out.cmd = f.cmd;
    out.v = f.v;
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

  // The end-to-end operator: camera tensor -> steering + desired speed,
  // one forward pass (two-output head, Phase S).
  auto cmd = yuv.map<DriveCmd>([&net](const DriveTensor& in) {
    const e2e::DriveOut out = net.forward(in);
    return DriveCmd{.t = in.t, .steer = out.steer, .v_des = out.v_des};
  }).with_wcet(std::chrono::milliseconds(20));

  cmd.sink([&stats, &dataset, replay, &link](const DriveCmd& c, const tianshu::core::Lineage& lin) {
    if (link.alive) {
      // Protocol v2 uplink: [f32 steer][f32 v_des]; the bridge P-controls
      // throttle/brake to track v_des.
      const float reply[2] = {c.steer, c.v_des};
      if (!send_all(link.fd, reply, sizeof(reply))) {
        link.alive = false;
      }
    }
    ++stats.frames;
    stats.sum += static_cast<double>(c.steer);
    stats.v_sum += static_cast<double>(c.v_des);
    if (!stats.seen || c.v_des < stats.v_min) {
      stats.v_min = c.v_des;
    }
    if (!stats.seen || c.v_des > stats.v_max) {
      stats.v_max = c.v_des;
    }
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
      carla ? "carla closed loop" : (replay ? "dataset replay" : "synthetic smoke"),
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
  const double v_mean = stats.frames == 0 ? 0.0 : stats.v_sum / static_cast<double>(stats.frames);
  static_cast<void>(std::printf(  // NOLINT(concurrency-mt-unsafe)
      "\nframes=%llu  steer mean=%+.4f  min=%+.4f  max=%+.4f [rad]  "
      "v_des mean=%.2f  min=%.2f  max=%.2f [m/s]\n",
      static_cast<unsigned long long>(stats.frames), mean,
      static_cast<double>(stats.vmin), static_cast<double>(stats.vmax),
      v_mean, static_cast<double>(stats.v_min), static_cast<double>(stats.v_max)));
  if (replay) {
    const double mae =
        stats.frames == 0 ? 0.0 : stats.abs_err_sum / static_cast<double>(stats.frames);
    static_cast<void>(std::printf(  // NOLINT(concurrency-mt-unsafe)
        "steering MAE vs recording: %.4f [rad]%s\n", mae,
        trained ? "" : "  (UNTRAINED weights — plumbing check only)"));
  }
  static_cast<void>(std::printf("last lineage: %.200s%s\n", stats.lineage.c_str(),
                                stats.lineage.size() > 200 ? "..." : ""));

  const bool verdict = stats.frames >= (carla ? 50U : 20U) && !stats.lineage.empty();
  static_cast<void>(std::printf("\nverdict: %s (frames=%llu, lineage=%s)\n",
                                verdict ? "PASS" : "FAIL",
                                static_cast<unsigned long long>(stats.frames),
                                stats.lineage.empty() ? "missing" : "ok"));
  if (link.fd >= 0) {
    static_cast<void>(::close(link.fd));
  }
  return verdict ? 0 : 2;
} catch (const std::exception& e) {
  static_cast<void>(std::fprintf(stderr, "error: %s\n", e.what()));
  return 1;
}
