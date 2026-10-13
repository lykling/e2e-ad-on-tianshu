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

// Dataset loading for Phase A milestone 1 (Udacity CH2 replay): a
// header-tolerant steering.csv parser plus image decode (jpg/png/ppm via
// stb_image, public domain) with nearest-neighbor resize to the PilotNet
// input size.

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "messages.h"

namespace e2e {

struct DatasetRecord {
  double timestamp = 0.0;  // seconds, from the csv when present
  std::string image_path;  // resolved path to the frame file
  float steer_ref = 0.0F;  // recorded steering [rad]
  std::uint8_t cmd = 0;    // navigation command (see messages.h; 0 = none)
};

class Dataset {
 public:
  // Loads <dir>/steering.csv. Column names are mapped tolerantly
  // (aliases below); image files resolve to <dir>/center/<frame>, falling
  // back to <dir>/<frame>. Rows with unreadable images are skipped with a
  // stderr note; an empty result fails the load. Steering units are
  // assumed radians (Udacity CH2 convention) — the fixture and the
  // trainer emit the same convention.
  [[nodiscard]] bool load(const std::string& dir);

  [[nodiscard]] std::size_t size() const { return rows_.size(); }
  [[nodiscard]] const DatasetRecord& record(std::size_t i) const { return rows_[i]; }

  // Decodes row i, resizes (nearest neighbor) to kInW x kInH RGB, fills
  // `out` with t = i. False when the image fails to decode.
  [[nodiscard]] bool frame(std::size_t i, DriveFrame* out) const;

 private:
  std::vector<DatasetRecord> rows_;
};

// Shared preprocessing entry: converts a full-resolution RGB (HWC, uint8)
// frame into the fixed-size DriveFrame with the same crop band and
// nearest-neighbor sampling the trainer mirrors (CROP_TOP/CROP_BOT).
// Used by both the dataset replay path and the CARLA bridge input.
[[nodiscard]] bool rgb_to_frame(const std::uint8_t* rgb, int w, int h, std::uint64_t t,
                                DriveFrame* out);

}  // namespace e2e
