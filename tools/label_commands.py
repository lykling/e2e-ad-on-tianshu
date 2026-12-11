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

"""Derive CILR-style command labels from the ego trajectory in a
collection csv (columns x,y logged by carla_collect).

Command semantics: for each center-camera frame, compare the current
heading with the heading ~3.5 s ahead. A sustained heading change beyond
the threshold is the junction maneuver the frame is preparing for; the
label stays active on the approach because the lookahead window starts
seeing the turn before the junction.

Sign convention (CARLA is left-handed, +y lies to the RIGHT of a +x
heading): heading = atan2(dy, dx) INCREASES when turning right, so
delta > threshold => right. The script self-checks this against the
mean steering of the labeled groups and refuses to write output if the
correlation contradicts the convention.

Usage: label_commands.py <collection_dir> [--lookahead 35] [--theta 25]
Rewrites steering.csv in place with an appended command column
(0 straight, 1 left, 2 right), shared by all cameras of one tick.
"""

import argparse
import csv
import math
import os
import sys


def heading(p0, p1):
    dx, dy = p1[0] - p0[0], p1[1] - p0[1]
    if (dx * dx + dy * dy) < 4.0:  # < 2 m of travel: heading undefined
        return None
    return math.atan2(dy, dx)


def wrap(a):
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dir", help="collection dir containing steering.csv")
    ap.add_argument("--lookahead", type=int, default=35,
                    help="ticks to look ahead (10 ticks = 1 s)")
    ap.add_argument("--theta", type=float, default=25.0,
                    help="heading change in degrees that counts as a turn")
    args = ap.parse_args()

    path = os.path.join(args.dir, "steering.csv")
    rows = list(csv.reader(open(path)))
    if not rows or "x" not in [c.strip() for c in rows[0]]:
        sys.exit("error: csv lacks x/y columns (collect with a current "
                 "carla_collect)")
    header, body = rows[0], rows[1:]
    ix = {c.strip(): i for i, c in enumerate(header)}
    ic_frame, ic_cam = ix["frame"], ix["camera"]
    ic_steer, ic_x, ic_y = ix["steering_angle"], ix["x"], ix["y"]

    # Trajectory from center rows; bursts are separated by frame-index
    # discontinuities (each burst uses a distinct tick offset).
    ticks = []
    for r in body:
        if r[ic_cam] != "center":
            continue
        name = r[ic_frame].split(".")[0]
        ticks.append((int(name), float(r[ic_x]), float(r[ic_y]), r))
    ticks.sort(key=lambda t: t[0])

    theta = math.radians(args.theta)
    cmds = {}
    burst_start = 0
    for i, (tick, x, y, _) in enumerate(ticks):
        if i > 0 and tick - ticks[i - 1][0] > 1000:  # new burst
            burst_start = i
        j = min(i + args.lookahead, len(ticks) - 1)
        k = max(i - 5, burst_start)
        h_now = heading((ticks[k][1], ticks[k][2]), (x, y))
        h_fut = heading((x, y), (ticks[j][1], ticks[j][2]))
        if h_now is None:
            h_now = heading((ticks[k][1], ticks[k][2]), (ticks[j][1], ticks[j][2]))
        if h_now is None or h_fut is None:
            cmds[tick] = 0
            continue
        delta = wrap(h_fut - h_now)
        cmds[tick] = 1 if delta < -theta else (2 if delta > theta else 0)

    # Self-check: right-labeled frames must steer right on average.
    steer_by = {0: [], 1: [], 2: []}
    for tick, _, _, r in ticks:
        steer_by[cmds[tick]].append(float(r[ic_steer]))
    means = {c: (sum(v) / len(v) if v else float("nan"))
             for c, v in steer_by.items()}
    if means[2] <= 0 or means[1] >= 0:
        sys.exit(f"error: sign self-check failed (left mean {means[1]:+.3f}, "
                 f"right mean {means[2]:+.3f}) - convention mismatch")

    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header + ["command"])
        for r in body:
            tick = int(r[ic_frame].split(".")[0])
            w.writerow(r + [cmds.get(tick, 0)])
    os.replace(tmp, path)
    n = len(ticks)
    print(f"labeled {n} center ticks: straight={len(steer_by[0])} "
          f"left={len(steer_by[1])} right={len(steer_by[2])} | "
          f"steer means L={means[1]:+.3f} S={means[0]:+.3f} R={means[2]:+.3f}")


if __name__ == "__main__":
    main()
