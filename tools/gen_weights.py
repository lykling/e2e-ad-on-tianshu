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

"""Emit a PilotNet weight file: one float32 blob in the layout documented
in src/pilotnet.h (per conv layer [out*in*k*k weights, out biases], then
the FC chain from the 1152-wide flatten).

Random-normal init for plumbing tests; the trainer (tools/train_pilotnet.py,
Phase A milestone 2) will overwrite the same layout with trained params.
The layer tables below mirror src/pilotnet.h — keep them in sync.
"""

import argparse
import random
import struct

# First conv input = 3 YUV planes + 3 one-hot command planes + 1 ego-speed
# plane; the last FC is 2-wide (steer rad, speed/SPEED_SCALE). Mirrors
# src/pilotnet.h.
CONV = [(7, 24, 5, 2), (24, 36, 5, 2), (36, 48, 5, 2), (48, 64, 3, 1), (64, 64, 3, 1)]
FC = [100, 50, 10, 2]
FLAT = 1 * 18 * 64


def param_count() -> int:
    total = 0
    for in_c, out_c, k, _ in CONV:
        total += out_c * in_c * k * k + out_c
    prev = FLAT
    for out in FC:
        total += prev * out + out
        prev = out
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", default="weights/pilotnet.bin")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    count = param_count()
    values = [rng.gauss(0.0, 0.05) for _ in range(count)]
    with open(args.output, "wb") as f:
        f.write(struct.pack(f"<{count}f", *values))
    print(f"wrote {args.output}: {count} floats ({count * 4} bytes)")


if __name__ == "__main__":
    main()
