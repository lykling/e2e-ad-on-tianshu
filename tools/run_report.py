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

"""Closed-loop run report: turns a carla_bridge tick log into the
milestone judgment metrics - path length, junction turns, red-light
stop episodes, decel events, speed profile - without hand-rolled awk
one-liners.

Bridge log line format (telemetry every --log-every ticks):
  bridge: tick=<n> speed=<x.x> km/h v_des=<raw>/<eff><*> thr=.. brk=..
          steer=.. raw=.. cmd=<c> pos=(<x>, <y>) off=<+f> j=<0|1> ..
The <*> marker is the red-light rule-shell hold.

Usage:
    .venv/bin/python tools/run_report.py /path/to/bridge.log
"""

import argparse
import math
import re

LINE = re.compile(
    r"speed=\s*(?P<kmh>[\d.]+) km/h "
    r"v_des=\s*(?P<raw>[\d.-]+)/\s*(?P<eff>[\d.-]+)(?P<held>\*?)\s+thr="
    r"(?P<thr>[\d.]+) brk=(?P<brk>[\d.]+) "
    r"steer=(?P<steer>[+-][\d.]+) .*cmd=(?P<cmd>\d) "
    r"pos=\(\s*(?P<x>-?[\d.]+),\s*(?P<y>-?[\d.]+)\) off=(?P<off>[+-][\d.]+) "
    r"j=(?P<j>\d)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("log", help="carla_bridge tick log")
    ap.add_argument("--every", type=int, default=30,
                    help="the bridge's --log-every (sample stride in ticks); "
                         "distances are exact (positions), event counts are "
                         "per-sample lower bounds scaled by nothing - report "
                         "them as sample-level counts")
    args = ap.parse_args()

    rows = []
    for line in open(args.log, encoding="utf-8"):
        m = LINE.search(line)
        if m:
            row = {k: v for k, v in m.groupdict().items()}
            for k in ("cmd", "j"):
                row[k] = int(row[k])
            for k in ("kmh", "raw", "eff", "thr", "brk", "steer", "x", "y", "off"):
                row[k] = float(row[k])
            rows.append(row)
    if not rows:
        raise SystemExit("error: no telemetry lines parsed")

    dist = sum(math.hypot(rows[i]["x"] - rows[i - 1]["x"],
                          rows[i]["y"] - rows[i - 1]["y"])
               for i in range(1, len(rows)))
    headings = [math.degrees(math.atan2(rows[i]["y"] - rows[i - 1]["y"],
                                        rows[i]["x"] - rows[i - 1]["x"]))
                for i in range(1, len(rows))]
    turns = sum(1 for a, b in zip(headings, headings[1:]) if abs(b - a) > 25.0)
    stop_eps = sum(1 for a, b in zip(rows, rows[1:]) if b["held"] == "*" and a["held"] != "*")
    decel = sum(1 for a, b in zip(rows, rows[1:]) if a["kmh"] > 4.0 and b["kmh"] < 2.0)
    kmh = [r["kmh"] for r in rows]
    under1 = sum(1 for k in kmh if k < 1.0)
    raw = [r["raw"] for r in rows]

    # Lane compliance on non-junction samples only: the waypoint
    # projection inside junction boxes is unreliable, so |off| there is
    # reported for information, not judged. ~3.5 m lanes put the
    # adjacent-lane center at |off| ~3.5 and its near edge at ~1.75;
    # with a ~0.9 m car half-width the WHEELS touch the outer line from
    # |off| ~0.8 on. off is signed: + right of center, - left (toward
    # the double yellow in right-hand traffic).
    straight = [r for r in rows if r["j"] == 0]
    in_junc = [r for r in rows if r["j"] == 1]
    wrong = [r for r in straight if abs(r["off"]) > 2.5]
    touch = [r for r in straight if abs(r["off"]) > 0.8]
    wrong_eps = sum(1 for a, b in zip(straight, straight[1:])
                    if abs(b["off"]) > 2.5 and abs(a["off"]) <= 2.5)
    junc_bad = sum(1 for r in in_junc if abs(r["off"]) > 4.0)

    print(f"samples={len(rows)} (every {args.every} ticks)")
    print(f"distance      : {dist:.0f} m")
    print(f"turns >25deg  : {turns} (sampled heading changes, NOT junction count)")
    print(f"red-stop eps  : {stop_eps} (shell-held episodes)")
    print(f"decel events  : {decel} (sampled >4 -> <2 km/h)")
    print(f"speed km/h    : min={min(kmh):.1f} mean={sum(kmh)/len(kmh):.1f} "
          f"max={max(kmh):.1f} | samples under 1 km/h: {under1}")
    if straight:
        signed = [r["off"] for r in straight]
        print(f"lane compliance (non-junction n={len(straight)}): "
              f"signed off mean={sum(signed)/len(signed):+.2f} m | "
              f"wheels-past-line(|off|>0.8) {len(touch)} samples "
              f"({100.0 * len(touch) / len(straight):.0f}%) | wrong-side "
              f"(|off|>2.5) {len(wrong)} samples "
              f"({100.0 * len(wrong) / len(straight):.0f}%), "
              f"{wrong_eps} episodes | junction |off|>4m: {junc_bad} samples")
    if wrong:
        worst = max(straight, key=lambda r: abs(r["off"]))
        print(f"worst straight off: {worst['off']:+.2f} m at pos "
              f"({worst['x']:.1f},{worst['y']:.1f})")
    if raw:
        mean = sum(raw) / len(raw)
        std = (sum((v - mean) ** 2 for v in raw) / len(raw)) ** 0.5
        print(f"net raw v_des : mean={mean:.2f} std={std:.2f} "
              f"min={min(raw):.2f} max={max(raw):.2f} m/s")


if __name__ == "__main__":
    main()
