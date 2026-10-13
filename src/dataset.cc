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

#include "dataset.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace e2e {

namespace {

// Mirrored with tools/train_pilotnet.py: Udacity CH2 frames are 640x480;
// crop rows [kCropTop, height - kCropBottom) to drop the sky/terrain band
// and the bottom shadow band before the nearest resize. Frames shorter
// than the band pass through uncropped (e.g. the synthetic fixture).
constexpr int kCropTop = 140;
constexpr int kCropBottom = 40;

std::string trim(const std::string& s) {
  const auto begin = s.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) {
    return {};
  }
  const auto end = s.find_last_not_of(" \t\r\n");
  return s.substr(begin, end - begin + 1);
}

std::vector<std::string> split_csv(const std::string& line) {
  std::vector<std::string> out;
  std::stringstream ss(line);
  std::string cell;
  while (std::getline(ss, cell, ',')) {
    out.push_back(trim(cell));
  }
  return out;
}

// First matching column index among aliases, or -1.
int column_of(const std::vector<std::string>& header,
              const std::vector<std::string>& aliases) {
  for (const auto& alias : aliases) {
    for (std::size_t i = 0; i < header.size(); ++i) {
      if (header[i] == alias) {
        return static_cast<int>(i);
      }
    }
  }
  return -1;
}

bool file_readable(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  return static_cast<bool>(f);
}

// Resolves a csv frame cell to a readable image: some releases name the
// column frame_id with bare timestamps (Ch2_001: center/<ts>.jpg), others
// filename with a relative path. Try the center/ convention and the
// segment root, each with the raw name and common extensions.
std::string resolve_frame(const std::string& dir, const std::string& frame) {
  const std::string prefixes[2] = {dir + "/center/", dir + "/"};
  const char* suffixes[3] = {"", ".jpg", ".png"};
  for (const std::string& prefix : prefixes) {
    for (const char* suffix : suffixes) {
      const std::string candidate = prefix + frame + suffix;
      if (file_readable(candidate)) {
        return candidate;
      }
    }
  }
  return {};
}

}  // namespace

bool Dataset::load(const std::string& dir) {
  rows_.clear();
  // Different releases name the metadata differently: processed segments
  // ship steering.csv, the official Ch2 releases ship final_example.csv /
  // interpolated.csv. Prefer the conventional names, then any csv.
  std::string csv_path;
  for (const char* candidate : {"steering.csv", "interpolated.csv", "final_example.csv"}) {
    const std::string path = dir + "/" + candidate;
    if (file_readable(path)) {
      csv_path = path;
      break;
    }
  }
  if (csv_path.empty()) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
      if (entry.is_regular_file() && entry.path().extension() == ".csv") {
        csv_path = entry.path().string();
        break;
      }
    }
  }
  std::ifstream csv(csv_path);
  if (csv_path.empty() || !csv) {
    static_cast<void>(std::fprintf(stderr, "dataset: no metadata csv under '%s'\n", dir.c_str()));
    return false;
  }

  std::string line;
  if (!std::getline(csv, line)) {
    static_cast<void>(std::fprintf(stderr, "dataset: '%s' is empty\n", csv_path.c_str()));
    return false;
  }
  const std::vector<std::string> header = split_csv(trim(line));
  const int ic_steer = column_of(header, {"steering_angle", "angle", "steering"});
  const int ic_frame = column_of(header, {"frame", "filename", "image", "frame_id"});
  const int ic_time = column_of(header, {"timestamp", "time"});
  const int ic_cmd = column_of(header, {"command", "cmd"});
  if (ic_steer < 0 || ic_frame < 0) {
    static_cast<void>(std::fprintf(stderr,
                                   "dataset: header lacks steering/frame columns "
                                   "(saw %zu columns)\n",
                                   header.size()));
    return false;
  }

  std::size_t skipped = 0;
  std::size_t index = 0;
  while (std::getline(csv, line)) {
    const std::vector<std::string> cells = split_csv(line);
    if (cells.size() <= static_cast<std::size_t>(std::max(ic_steer, ic_frame))) {
      ++skipped;
      continue;
    }
    DatasetRecord rec;
    rec.steer_ref = std::stof(cells[static_cast<std::size_t>(ic_steer)]);
    rec.image_path = resolve_frame(dir, cells[static_cast<std::size_t>(ic_frame)]);
    if (rec.image_path.empty()) {
      ++skipped;
      continue;
    }
    if (ic_cmd >= 0 && cells.size() > static_cast<std::size_t>(ic_cmd) &&
        !cells[static_cast<std::size_t>(ic_cmd)].empty()) {
      const int c = std::stoi(cells[static_cast<std::size_t>(ic_cmd)]);
      rec.cmd = static_cast<std::uint8_t>(c < 0 || c > 2 ? 0 : c);
    }
    if (ic_time >= 0 && cells.size() > static_cast<std::size_t>(ic_time)) {
      rec.timestamp = std::stod(cells[static_cast<std::size_t>(ic_time)]);
    } else {
      rec.timestamp = static_cast<double>(index);
    }
    rows_.push_back(std::move(rec));
    ++index;
  }
  if (rows_.empty()) {
    static_cast<void>(std::fprintf(stderr, "dataset: no usable rows (%zu skipped)\n", skipped));
    return false;
  }
  if (skipped > 0) {
    static_cast<void>(std::fprintf(stderr, "dataset: skipped %zu unusable rows\n", skipped));
  }
  static_cast<void>(std::printf("dataset: %zu frames from %s\n", rows_.size(), csv_path.c_str()));
  return true;
}

bool Dataset::frame(std::size_t i, DriveFrame* out) const {
  int w = 0;
  int h = 0;
  int n = 0;
  // Leak-free decode into a temporary buffer, then the shared
  // crop+nearest-resize into the fixed-size message.
  stbi_uc* data = stbi_load(rows_[i].image_path.c_str(), &w, &h, &n, 3);
  if (data == nullptr) {
    static_cast<void>(std::fprintf(stderr, "dataset: cannot decode '%s' (%s)\n",
                                   rows_[i].image_path.c_str(), stbi_failure_reason()));
    return false;
  }
  const bool ok = rgb_to_frame(data, w, h, i, out);
  stbi_image_free(data);
  if (ok) {
    out->cmd = rows_[i].cmd;
  }
  return ok;
}

bool rgb_to_frame(const std::uint8_t* rgb, int w, int h, std::uint64_t t, DriveFrame* out) {
  if (rgb == nullptr || w <= 0 || h <= 0) {
    return false;
  }
  out->t = t;
  const int crop_h = (h > kCropTop + kCropBottom + 100) ? (h - kCropTop - kCropBottom) : h;
  const int crop_off = (h > kCropTop + kCropBottom + 100) ? kCropTop : 0;
  for (int y = 0; y < kInH; ++y) {
    const int sy = crop_off + std::min(crop_h - 1, (y * crop_h) / kInH);
    for (int x = 0; x < kInW; ++x) {
      const int sx = std::min(w - 1, (x * w) / kInW);
      const std::size_t src = (static_cast<std::size_t>(sy) * w + sx) * 3;
      const std::size_t dst = (static_cast<std::size_t>(y) * kInW + x) * 3;
      out->px[dst] = rgb[src];
      out->px[dst + 1] = rgb[src + 1];
      out->px[dst + 2] = rgb[src + 2];
    }
  }
  return true;
}

}  // namespace e2e
