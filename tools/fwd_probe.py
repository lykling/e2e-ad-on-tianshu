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

"""torch<->C++ forward-contract probe: runs the mirrored torch model and
build/fwd_check on the same tensor and compares BOTH outputs (steer rad,
v_des m/s) across a command x ego-speed grid.

Weights of every blob generation are accepted - load_flat expands older
layouts (254630 / 254030 / 254019 / 252219) - so this doubles as the
steer bit-identity check when warm-start layouts change: capture the old
binary's outputs on a fixed tensor (--seed) before rebuilding, then
compare after.

Usage:
    .venv/bin/python tools/fwd_probe.py weights/pilotnet_speed.bin
    .venv/bin/python tools/fwd_probe.py --seed 7 --cmds 0,1 --speeds 0,6 \\
        weights/pilotnet_cmd.bin
"""

import argparse
import subprocess
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, __import__("os").path.dirname(__file__))
import train_pilotnet as tp  # noqa: E402


def torch_forward(model, tensor3, cmd, v_ms):
    planes = np.zeros((tp.CMD_PLANES + 1, tp.IN_H, tp.IN_W), dtype=np.float32)
    planes[cmd] = 1.0
    planes[tp.CMD_PLANES] = tp.speed_plane(v_ms)
    x = np.concatenate([tensor3, planes])[None]
    with torch.no_grad():
        out = model(torch.from_numpy(x))[0].numpy()
    return out[0], out[1] * tp.SPEED_SCALE


def cpp_forward(binary, blob, tensor_path, cmd, v_ms):
    res = subprocess.run(
        [binary, blob, tensor_path, "/dev/null", str(cmd), f"{v_ms}"],
        capture_output=True, text=True, check=True)
    steer, v_des = res.stdout.split()
    return float(steer), float(v_des)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("weights", help="flat blob to probe (any generation)")
    ap.add_argument("--tensor", default="",
                    help="existing (3, 66, 200) float32 tensor; a seeded random "
                         "tensor is written next to the blob when omitted")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--cmds", default="0,1,2")
    ap.add_argument("--speeds", default="0.0,3.7,8.9", help="ego speeds [m/s]")
    ap.add_argument("--binary", default="./build/fwd_check")
    ap.add_argument("--tol", type=float, default=1e-6)
    args = ap.parse_args()

    tensor_path = args.tensor
    if not tensor_path:
        tensor_path = args.weights + ".probe_tensor.f32"
        rng = np.random.default_rng(args.seed)
        rng.uniform(0, 1, 3 * tp.IN_H * tp.IN_W).astype(np.float32).tofile(tensor_path)
        print(f"probe tensor (seed {args.seed}) -> {tensor_path}")
    tensor3 = np.fromfile(tensor_path, dtype=np.float32).reshape(3, tp.IN_H, tp.IN_W)

    model = tp.build_model().eval()
    tp.load_flat(model, args.weights)
    worst, ok = 0.0, True
    for cmd in [int(c) for c in args.cmds.split(",")]:
        for v in [float(s) for s in args.speeds.split(",")]:
            t = torch_forward(model, tensor3, cmd, v)
            c = cpp_forward(args.binary, args.weights, tensor_path, cmd, v)
            diff = max(abs(t[0] - c[0]), abs(t[1] - c[1]))
            worst = max(worst, diff)
            passed = diff <= args.tol
            ok &= passed
            print(f"cmd={cmd} v={v:4.1f}: torch=({t[0]:+.6f},{t[1]:7.3f}) "
                  f"cpp=({c[0]:+.6f},{c[1]:7.3f}) |d|={diff:.1e} "
                  f"{'OK' if passed else 'FAIL'}")
    print(f"PROBE {'PASS' if ok else 'FAIL'} (worst |d| = {worst:.1e}, "
          f"tol {args.tol:.0e})")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
