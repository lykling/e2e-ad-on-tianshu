#!/usr/bin/env python3
# Copyright 2026 Pride Leong.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generate a tiny synthetic dataset fixture (stdlib only, PPM frames).

Exercises the milestone-1 replay path end to end without the real data:
header-tolerant CSV parsing, image decode, and the nearest-neighbor
resize (frames are deliberately larger than the 66x200 network input).
Real Udacity CH2 segments land per data/README.md once disk is freed.
"""

import math
import os
import struct
import sys

W, H = 400, 220
N = 8


def frame_path(out_dir: str, i: int) -> str:
    return os.path.join(out_dir, "center", f"frame_{i:04d}.ppm")


def write_ppm(path: str, steer: float) -> None:
    px = bytearray()
    shift = steer * W * 0.4
    for y in range(H):
        for x in range(W):
            # Horizontal brightness wedge whose phase tracks the recorded
            # steering: gives a trained net something to correlate.
            v = int(96 + 80 * math.sin((x + shift) * 0.05) * math.cos(y * 0.02))
            px += bytes((min(255, max(0, v + 40)), min(255, max(0, v)), min(255, max(0, v - 40))))
    with open(path, "wb") as f:
        f.write(f"P6\n{W} {H}\n255\n".encode())
        f.write(px)


def main() -> None:
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "data/fixture"
    os.makedirs(os.path.join(out_dir, "center"), exist_ok=True)
    steers = [0.05 * math.sin(i * 0.8) for i in range(N)]
    with open(os.path.join(out_dir, "steering.csv"), "w") as csv:
        csv.write("timestamp,frame,width,height,index,steering_angle,torque,speed\n")
        for i, steer in enumerate(steers):
            name = f"frame_{i:04d}.ppm"
            write_ppm(frame_path(out_dir, i), steer)
            csv.write(f"{1479424218.0 + i * 0.1:.6f},{name},{W},{H},{i},"
                      f"{steer:.6f},0.5,8.0\n")
    print(f"fixture: {N} frames ({W}x{H} PPM) + steering.csv under {out_dir}")


if __name__ == "__main__":
    main()
