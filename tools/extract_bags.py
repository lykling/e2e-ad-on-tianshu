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

"""Extract Udacity CH2 (HMB) ROS1 bags into replay/trainer segments.

For each bag: pairs every /center_camera/image_color/compressed frame
with the nearest /vehicle/steering_report sample (50ms tolerance) and
writes <out>/<bag>/center/<ns>.jpg plus steering.csv
(timestamp,frame,steering_angle) — the layout the C++ Dataset loader
and tools/train_pilotnet.py both ingest directly.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from rosbags.highlevel import AnyReader

STEER_TOL_NS = 50_000_000


def extract_bag(bag: Path, out: Path) -> tuple[int, int]:
    center_dir = out / "center"
    center_dir.mkdir(parents=True, exist_ok=True)
    rows, skipped = [], 0
    with AnyReader([bag]) as reader:
        steer_conns = [c for c in reader.connections
                       if c.topic == "/vehicle/steering_report"]
        steer_t, steer_a = [], []
        for conn, t, raw in reader.messages(connections=steer_conns):
            msg = reader.deserialize(raw, conn.msgtype)
            steer_t.append(t)
            steer_a.append(msg.steering_wheel_angle)
        steer_t = np.array(steer_t, dtype=np.int64)
        steer_a = np.array(steer_a, dtype=np.float32)
        if len(steer_t) == 0:
            print(f"  {bag.name}: no steering_report, skipped bag", file=sys.stderr)
            return 0, 0

        frame_conns = [c for c in reader.connections
                       if c.topic == "/center_camera/image_color/compressed"]
        for conn, t, raw in reader.messages(connections=frame_conns):
            idx = int(np.searchsorted(steer_t, t))
            best, best_dt = None, 1 << 62
            for j in (idx - 1, idx):
                if 0 <= j < len(steer_t):
                    dt = abs(int(steer_t[j]) - int(t))
                    if dt < best_dt:
                        best, best_dt = j, dt
            if best is None or best_dt > STEER_TOL_NS:
                skipped += 1
                continue
            msg = reader.deserialize(raw, conn.msgtype)
            name = f"{t}.jpg"
            (center_dir / name).write_bytes(bytes(msg.data))
            rows.append((t, name, float(steer_a[best])))

    with open(out / "steering.csv", "w") as f:
        f.write("timestamp,frame,steering_angle\n")
        for t, name, angle in rows:
            f.write(f"{t},{name},{angle:.6f}\n")
    angles = np.array([a for _, _, a in rows], dtype=np.float32)
    print(f"  {bag.name}: {len(rows)} frames kept, {skipped} unpaired; "
          f"angle mean={angles.mean():+.4f} std={angles.std():.4f} "
          f"min={angles.min():+.4f} max={angles.max():+.4f}")
    return len(rows), skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bags_dir", help="directory containing HMB_*.bag")
    ap.add_argument("--out", default="", help="output root (default: <bags_dir>_segments")
    args = ap.parse_args()

    bags = sorted(Path(args.bags_dir).glob("HMB_*.bag"))
    if not bags:
        sys.exit(f"error: no HMB_*.bag under {args.bags_dir}")
    out_root = Path(args.out) if args.out else Path(str(args.bags_dir).rstrip("/") + "_segments")
    total = 0
    for bag in bags:
        total += extract_bag(bag, out_root / bag.stem)[0]
    print(f"total: {total} frames under {out_root}")


if __name__ == "__main__":
    main()
