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

// Flow messages: fixed-size PODs so the whole pipeline stays trivially
// copyable through the TIANSHU POD message path (memcpy serialize).

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "tianshu/core/message_traits.h"

inline constexpr int kInH = 66;  // PilotNet input height [px]
inline constexpr int kInW = 200;  // PilotNet input width [px]
inline constexpr int kInC = 3;   // Y, U, V planes

// Navigation command riding the frame through the flow: 0 straight,
// 1 left, 2 right (CILR-style conditional imitation input; the net's
// first conv also sees it as 3 one-hot planes).
inline constexpr std::uint8_t kCmdStraight = 0;
inline constexpr std::uint8_t kCmdLeft = 1;
inline constexpr std::uint8_t kCmdRight = 2;

inline constexpr std::size_t kFrameElems =
    static_cast<std::size_t>(kInH) * static_cast<std::size_t>(kInW) * static_cast<std::size_t>(kInC);

// NOLINTNEXTLINE(misc-use-internal-linkage)  // traits must precede template use
struct DriveFrame {
  std::uint64_t t;
  std::array<std::uint8_t, kFrameElems> px;  // RGB, HWC layout
  std::uint8_t cmd;  // kCmdStraight / kCmdLeft / kCmdRight
  std::uint8_t v;    // ego speed * kSpeedQuant (pilotnet.h), quantized byte
};

// NOLINTNEXTLINE(misc-use-internal-linkage)  // same ordering constraint
struct DriveTensor {
  std::uint64_t t;
  std::array<float, kFrameElems> x;  // YUV planes, CHW layout, [0, 1]
  std::uint8_t cmd;  // carried for the forward pass's one-hot planes
  std::uint8_t v;    // carried for the forward pass's speed plane
};

// NOLINTNEXTLINE(misc-use-internal-linkage)  // same ordering constraint
struct DriveCmd {
  std::uint64_t t;
  float steer;  // predicted steering angle [rad]
  float v_des;  // predicted desired speed [m/s] (Phase S speed head)
};

TIANSHU_TRAITS_POD(DriveFrame, "e2e.DriveFrame");
TIANSHU_TRAITS_POD(DriveTensor, "e2e.DriveTensor");
TIANSHU_TRAITS_POD(DriveCmd, "e2e.DriveCmd");
