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

"""PilotNet trainer: mirrors src/pilotnet.h (architecture + flat float32
weight layout) and the C++ preprocessing exactly (nearest-neighbor
sampling indices, BT.601 YUV constants, [0,1] scaling, CHW planes), so a
model trained here serves bit-compatibly in pilotnet_drive.

Two-output head (Phase S): the last FC layer is 2-wide - steering [rad]
and desired speed, the latter normalized by SPEED_SCALE (m/s) and
denormalized in the C++ forward. Rows whose csv lacks a speed column
contribute to the steering loss only (masked speed term).

Dataset layout: same as the C++ loader — a segment directory with a
metadata csv (steering.csv / interpolated.csv / final_example.csv, then
any csv) whose steering and frame columns are resolved by alias
(steering_angle|angle|steering; frame|filename|image|frame_id), frames
found under center/ or the segment root with optional .jpg/.png.
"""

import argparse
import csv as csv_mod
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

IN_H, IN_W, IN_C = 66, 200, 3
# Mirrored with src/dataset.cc: Udacity CH2 frames are 640x480; crop rows
# [CROP_TOP, height-CROP_BOT) to drop the sky/terrain band and the bottom
# shadow band before the nearest resize (NVIDIA-style crop, band verified
# visually on Ch2_001 + HMB_2). Frames shorter than the band pass through
# uncropped (e.g. the synthetic fixture).
CROP_TOP, CROP_BOT = 140, 40
# The first conv sees YUV plus 3 one-hot command planes (0 straight,
# 1 left, 2 right): CILR-style conditional imitation via input-channel
# injection. Legacy 3-channel blobs warm-start with zeroed command
# channels - the net starts as a pure image net and learns to use the
# command during fine-tuning.
CONV = [(6, 24, 5, 2), (24, 36, 5, 2), (36, 48, 5, 2), (48, 64, 3, 1), (64, 64, 3, 1)]
# Two outputs: [steer rad, speed/SPEED_SCALE]. Older blobs with a 1-wide
# head warm-start by copying the steer column and initializing the speed
# column to zero with a cruise bias (see load_flat).
FC = [100, 50, 10, 2]
FLAT = 1152
CMD_PLANES = 3
# Mirrored with src/pilotnet.h (kSpeedScale / kCruiseNorm): the speed
# head output is v/SPEED_SCALE, and warm-started speed biases start at
# CRUISE_NORM*SPEED_SCALE m/s so a steer-only blob serves like a cruise.
SPEED_SCALE = 15.0
CRUISE_NORM = 0.35

CSV_PRIORITY = ("steering.csv", "interpolated.csv", "final_example.csv")
STEER_ALIASES = ("steering_angle", "angle", "steering")
FRAME_ALIASES = ("frame", "filename", "image", "frame_id")
SPEED_ALIASES = ("speed", "vel", "velocity")


def param_count() -> int:
    total = 0
    for in_c, out_c, k, _ in CONV:
        total += out_c * in_c * k * k + out_c
    prev = FLAT
    for out in FC:
        total += prev * out + out
        prev = out
    return total


def find_csv(seg: str) -> str:
    for name in CSV_PRIORITY:
        path = os.path.join(seg, name)
        if os.path.isfile(path):
            return path
    for entry in sorted(os.listdir(seg)):
        if entry.endswith(".csv"):
            return os.path.join(seg, entry)
    return ""


def resolve_frame(seg: str, cell: str, camera: str = "center") -> str:
    for prefix in (os.path.join(seg, camera), os.path.join(seg, "center"), seg):
        for suffix in ("", ".jpg", ".png"):
            candidate = os.path.join(prefix, cell + suffix)
            if os.path.isfile(candidate):
                return candidate
    return ""


def col_index(header, aliases):
    for alias in aliases:
        if alias in header:
            return header.index(alias)
    return -1


def load_rows(seg: str):
    meta = find_csv(seg)
    if not meta:
        sys.exit(f"error: no metadata csv under {seg}")
    with open(meta, newline="") as f:
        reader = csv_mod.reader(f)
        header = [h.strip() for h in next(reader)]
        ic_steer = col_index(header, STEER_ALIASES)
        ic_frame = col_index(header, FRAME_ALIASES)
        ic_cam = col_index(header, ("camera",))
        ic_cmd = col_index(header, ("command",))
        ic_speed = col_index(header, SPEED_ALIASES)
        if ic_steer < 0 or ic_frame < 0:
            sys.exit(f"error: {meta} lacks steering/frame columns")
        rows, skipped, per_cam = [], 0, {}
        for cells in reader:
            if len(cells) <= max(ic_steer, ic_frame):
                skipped += 1
                continue
            camera = "center"
            if ic_cam >= 0 and len(cells) > ic_cam and cells[ic_cam].strip():
                camera = cells[ic_cam].strip()
            cmd = 0
            if ic_cmd >= 0 and len(cells) > ic_cmd and cells[ic_cmd].strip():
                cmd = int(cells[ic_cmd])
            speed = None
            if ic_speed >= 0 and len(cells) > ic_speed and cells[ic_speed].strip():
                try:
                    speed = float(cells[ic_speed])
                except ValueError:
                    pass
            path = resolve_frame(seg, cells[ic_frame].strip(), camera)
            if not path:
                skipped += 1
                continue
            rows.append((path, float(cells[ic_steer]), cmd, speed))
            per_cam[camera] = per_cam.get(camera, 0) + 1
    cam_note = f" per_cam={per_cam}" if len(per_cam) > 1 else ""
    print(f"dataset: {len(rows)} frames from {meta} (skipped {skipped}){cam_note}")
    return rows


def load_rgb(path: str) -> np.ndarray:
    """Decode + nearest-resize to (66, 200, 3) with the C++ sampling
    indices min(h-1, (y*h)//66) / min(w-1, (x*w)//200)."""
    with Image.open(path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    if rgb.shape[0] > CROP_TOP + CROP_BOT + 100:
        rgb = rgb[CROP_TOP:rgb.shape[0] - CROP_BOT]
    h, w = rgb.shape[:2]
    ys = np.minimum(h - 1, (np.arange(IN_H) * h) // IN_H)
    xs = np.minimum(w - 1, (np.arange(IN_W) * w) // IN_W)
    return rgb[np.ix_(ys, xs)]


def to_yuv(rgb: np.ndarray) -> np.ndarray:
    """BT.601 full-range planes, CHW, [0,1] — the C++ constants."""
    r = rgb[..., 0].astype(np.float32)
    g = rgb[..., 1].astype(np.float32)
    b = rgb[..., 2].astype(np.float32)
    y = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    u = (-0.168736 * r - 0.331264 * g + 0.5 * b + 128.0) / 255.0
    v = (0.5 * r - 0.418688 * g - 0.081312 * b + 128.0) / 255.0
    return np.stack([y, u, v]).astype(np.float32)


def augment(rgb: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Behavioral-cloning augmentation: random brightness/contrast gain
    (bridges the lighting gap across drives) and horizontal flip with the
    steering sign flipped. Returns (image, angle_delta)."""
    out = rgb.astype(np.float32)
    out = (out - 128.0) * rng.uniform(0.7, 1.3) + 128.0 * rng.uniform(0.8, 1.2)
    out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.5:
        out = out[:, ::-1]
        return out, -1.0
    return out, 1.0


def build_model() -> nn.Module:
    feats, fc = [], []
    for in_c, out_c, k, s in CONV:
        feats += [nn.Conv2d(in_c, out_c, k, stride=s), nn.ELU()]
    feats.append(nn.Flatten())
    prev = FLAT
    for i, out in enumerate(FC):
        fc.append(nn.Linear(prev, out))
        if i + 1 < len(FC):
            fc.append(nn.ELU())
        prev = out
    model = nn.Sequential(nn.Sequential(*feats), nn.Sequential(*fc))
    return model


def with_cmd_planes(batch: np.ndarray, cmds: np.ndarray) -> np.ndarray:
    """(N,3,H,W) YUV + one-hot commands -> (N,6,H,W) model input."""
    planes = np.zeros((len(batch), CMD_PLANES) + batch.shape[2:], dtype=np.float32)
    planes[np.arange(len(batch)), cmds] = 1.0
    return np.concatenate([batch, planes], axis=1)


def expand_blob(flat: np.ndarray) -> np.ndarray:
    """Resolves older blob layouts to the current 2-wide-head layout.

    conv1's command taps slot inside each filter's tap block; the speed
    output extends the final layer's [w_steer | w_speed | b_steer |
    b_speed] tail, so the steer column and its bias keep their warm-start
    values and the zeroed speed row plus a CRUISE_NORM bias make the net
    command cruise speed until fine-tuning moves the speed head.
    """
    n_full = param_count()
    if flat.size == n_full:
        return flat
    out0, k0 = CONV[0][1], CONV[0][2]
    cmd_taps = out0 * 3 * k0 * k0
    head_delta = FC[-2] + 1
    n_cmd1 = n_full - head_delta
    if flat.size == n_cmd1:
        base = flat
    elif flat.size == n_cmd1 - cmd_taps:
        old_taps = 3 * k0 * k0
        new_taps = (3 + CMD_PLANES) * k0 * k0
        old_w = flat[: out0 * old_taps].reshape(out0, old_taps)
        new_w = np.zeros((out0, new_taps), dtype=np.float32)
        new_w[:, :old_taps] = old_w
        base = np.concatenate([new_w.ravel(), flat[out0 * old_taps:]])
    else:
        sys.exit(f"error: blob has {flat.size} floats, expected {n_full} / "
                 f"{n_cmd1} / {n_cmd1 - cmd_taps} (layout mismatch?)")
    return np.concatenate([base[:-1].astype(np.float32),
                           np.zeros(FC[-2], dtype=np.float32),
                           np.array([base[-1], CRUISE_NORM], dtype=np.float32)])


def load_flat(model: nn.Module, path: str) -> None:
    """Loads the exported flat blob into `model` (inverse of export_flat).

    Older layouts (pre-command 3-channel conv1, pre-speed 1-wide head)
    are expanded first - see expand_blob.
    """
    flat = expand_blob(np.fromfile(path, dtype="<f4"))
    convs = [m for m in model[0] if isinstance(m, nn.Conv2d)]
    fcs = [m for m in model[1] if isinstance(m, nn.Linear)]
    offset = 0
    with torch.no_grad():
        for layer in convs + fcs:
            n = layer.weight.numel()
            layer.weight.copy_(
                torch.from_numpy(flat[offset:offset + n].reshape(layer.weight.shape)
                                 .astype(np.float32)))
            offset += n
            layer.bias.copy_(
                torch.from_numpy(flat[offset:offset + layer.bias.numel()]
                                 .reshape(layer.bias.shape).astype(np.float32)))
            offset += layer.bias.numel()


def export_flat(model: nn.Module, path: str) -> None:
    model = model.to("cpu").eval()
    layers = [m for m in model[0] if isinstance(m, nn.Conv2d)]
    layers += [m for m in model[1] if isinstance(m, nn.Linear)]
    parts = []
    for layer in layers:
        parts.append(layer.weight.detach().cpu().numpy().ravel())
        parts.append(layer.bias.detach().cpu().numpy().ravel())
    flat = np.concatenate(parts).astype("<f4")
    assert flat.size == param_count(), (flat.size, param_count())
    flat.tofile(path)
    print(f"exported {flat.size} floats -> {path}")

    # Self-check: reload the flat blob into a fresh model and compare
    # forward outputs on a probe batch (layout contract).
    fresh = build_model()
    fresh_layers = [m for m in fresh[0] if isinstance(m, nn.Conv2d)]
    fresh_layers += [m for m in fresh[1] if isinstance(m, nn.Linear)]
    offset = 0
    with torch.no_grad():
        for layer in fresh_layers:
            n = layer.weight.numel()
            layer.weight.copy_(
                torch.from_numpy(flat[offset:offset + n].reshape(layer.weight.shape)
                                 .astype(np.float32)))
            offset += n
            layer.bias.copy_(
                torch.from_numpy(flat[offset:offset + layer.bias.numel()]
                                 .reshape(layer.bias.shape).astype(np.float32)))
            offset += layer.bias.numel()
    probe = torch.randn(8, IN_C + CMD_PLANES, IN_H, IN_W)
    diff = float((model(probe) - fresh(probe)).abs().max())
    print(f"export self-check max|Δ| = {diff:.2e}")
    assert diff < 1e-5, diff


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", default="data/raw/Ch2_001",
                    help="training segment, or comma-separated segments")
    ap.add_argument("--out", default="weights/pilotnet.bin")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--val-data", default="",
                    help="separate validation segment (e.g. the held-out Ch2_001); "
                         "overrides the temporal split")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--init-weights", default="",
                    help="fine-tune from an exported flat blob instead of training from scratch")
    ap.add_argument("--stride", type=int, default=2,
                    help="use every Nth training frame (20Hz bags are redundant)")
    ap.add_argument("--steer-balance", type=float, default=0.0,
                    help="target fraction of curve frames (|steer| > 0.05 rad) in "
                         "the training corpus; straight frames are randomly "
                         "downsampled to reach it (0 = off, keep every frame). "
                         "Straight-dominated corpora teach the net to understeer "
                         "at curve entries in closed loop.")
    ap.add_argument("--export-last", action="store_true",
                    help="export the final epoch instead of the best-val checkpoint. "
                         "Use when the val split's distribution mismatches the "
                         "closed-loop objective (e.g. straight-heavy val tail "
                         "rewards conservative outputs and hides curve authority "
                         "learned in later epochs).")
    args = ap.parse_args()

    rows = []
    for seg in [s for s in args.data.split(",") if s]:
        rows.extend(load_rows(seg))
    print(f"training corpus: {len(rows)} frames across {args.data}")
    if args.val_data:
        val_rows = load_rows(args.val_data)
        train_rows = rows
    else:
        n_val = int(len(rows) * args.val_frac)
        train_rows, val_rows = rows[:len(rows) - n_val], rows[len(rows) - n_val:]
    if args.steer_balance > 0.0:
        curve = [r for r in train_rows if abs(r[1]) > 0.05]
        straight = [r for r in train_rows if abs(r[1]) <= 0.05]
        keep = min(len(straight),
                   int(len(curve) * (1.0 - args.steer_balance) / args.steer_balance))
        bal_rng = np.random.default_rng(44)
        picked = [straight[i] for i in bal_rng.choice(len(straight), keep, replace=False)]
        train_rows = curve + picked
        print(f"steer-balance: {len(curve)} curve + {keep}/{len(straight)} straight "
              f"kept -> curve fraction {len(curve) / len(train_rows):.2f} "
              f"(target {args.steer_balance:.2f})")
    ys_all = np.array([r[1] for r in rows + val_rows], dtype=np.float32)
    print(f"angles: mean={ys_all.mean():+.4f} std={ys_all.std():.4f} "
          f"min={ys_all.min():+.4f} max={ys_all.max():+.4f}")
    sp_all = np.array([np.nan if r[3] is None else r[3] for r in rows + val_rows],
                      dtype=np.float32)
    sp_fin = sp_all[np.isfinite(sp_all)]
    if sp_fin.size:
        print(f"speeds: n={sp_fin.size}/{sp_all.size} mean={sp_fin.mean():.2f} "
              f"std={sp_fin.std():.2f} min={sp_fin.min():.2f} max={sp_fin.max():.2f} m/s "
              f"(stopped <0.5 m/s: {(sp_fin < 0.5).sum()})")
    else:
        print("speeds: none labeled - the speed head keeps its warm-start cruise")
    n_cmd = sum(1 for r in rows + val_rows if r[2])
    print(f"commands: {n_cmd} turn-labeled frames "
          f"({100.0 * n_cmd / max(1, len(rows) + len(val_rows)):.1f}%)")

    frames_all = np.stack([load_rgb(r[0]) for r in train_rows])
    ys_all = np.array([r[1] for r in train_rows], dtype=np.float32)
    cs_all = np.array([r[2] for r in train_rows], dtype=np.int64)
    vs_all = np.array([np.nan if r[3] is None else r[3] / SPEED_SCALE
                       for r in train_rows], dtype=np.float32)
    frames, ys, cs, vs = (frames_all[::args.stride], ys_all[::args.stride],
                          cs_all[::args.stride], vs_all[::args.stride])
    del frames_all
    val_frames = np.stack([load_rgb(r[0]) for r in val_rows])
    val_ys = np.array([r[1] for r in val_rows], dtype=np.float32)
    val_cs = np.array([r[2] for r in val_rows], dtype=np.int64)
    val_vs = np.array([np.nan if r[3] is None else r[3] / SPEED_SCALE
                       for r in val_rows], dtype=np.float32)
    split = len(frames)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}, train={len(train_rows)}, val={len(val_rows)}")

    model = build_model().to(device)
    if args.init_weights:
        load_flat(model, args.init_weights)
        print(f"initialized from {args.init_weights}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    rng = np.random.default_rng(42)
    aug_rng = np.random.default_rng(43)
    best = {"score": float("inf"), "epoch": 0, "state": None}

    def validate() -> tuple[float, float]:
        model.eval()
        preds = []
        with torch.no_grad():
            for start in range(0, len(val_frames), args.batch):
                batch = np.stack([to_yuv(f) for f in val_frames[start:start + args.batch]])
                xb = torch.from_numpy(
                    with_cmd_planes(batch, val_cs[start:start + args.batch])).to(device)
                preds.append(model(xb).cpu())
        p = torch.cat(preds).numpy()  # (N, 2): steer, speed/SPEED_SCALE
        corr = float(np.corrcoef(p[:, 0], val_ys)[0, 1]) if len(p) > 2 else 0.0
        steer_mae = float(np.abs(p[:, 0] - val_ys).mean())
        mask = np.isfinite(val_vs)
        speed_mae = (float(np.abs(p[:, 1][mask] - val_vs[mask]).mean()) * SPEED_SCALE
                     if mask.any() else float("nan"))
        print(f"    [val] steer mae={steer_mae:.4f} corr={corr:+.3f} "
              f"pred_std={p[:, 0].std():.3f} y_std={val_ys.std():.3f} | speed "
              f"mae={speed_mae:.2f} m/s (n={int(mask.sum())})")
        return steer_mae, speed_mae

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(split)
        losses = []
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            batch, targets, cmds, targets_v = [], [], [], []
            for i in idx:
                img, sign = augment(frames[i], aug_rng)
                batch.append(to_yuv(img))
                targets.append(ys[i] * sign)
                targets_v.append(vs[i])  # nan where unlabeled; masked below
                cmd = cs[i]
                if sign < 0 and cmd in (1, 2):
                    cmd = 3 - cmd  # a flipped turn scene demonstrates the opposite turn
                cmds.append(cmd)
            xb = torch.from_numpy(
                with_cmd_planes(np.stack(batch), np.array(cmds, dtype=np.int64))).to(device)
            yb = torch.from_numpy(np.array(targets, dtype=np.float32)).to(device)
            vb = torch.from_numpy(np.array(targets_v, dtype=np.float32)).to(device)
            pred = model(xb)
            # NaN-safe masking: nan_to_num BEFORE the square, because
            # torch.where's forward can hide a nan input but its backward
            # still differentiates through it (0 * nan = nan grads).
            finite = torch.isfinite(vb)
            speed_err = torch.where(finite,
                                    (pred[:, 1] - torch.nan_to_num(vb)).pow(2),
                                    torch.zeros_like(vb))
            loss = (pred[:, 0] - yb).pow(2).mean() + speed_err.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.detach().item())
        steer_mae, speed_mae = validate()
        score = steer_mae + (0.0 if math.isnan(speed_mae) else speed_mae / SPEED_SCALE)
        if math.isnan(score):
            score = float("inf")
        if score < best["score"]:
            best = {"score": score, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        if epoch % 5 == 0 or epoch == 1 or epoch == args.epochs:
            print(f"epoch {epoch:3d}  train_mse={np.mean(losses):.5f}  "
                  f"val_steer={steer_mae:.4f}  val_speed={speed_mae:.2f}")

    if args.export_last:
        print("export-last: exporting the final epoch checkpoint")
    else:
        print(f"best val score={best['score']:.4f} at epoch {best['epoch']}; "
              "exporting that checkpoint")
        model.load_state_dict(best["state"])
    export_flat(model, args.out)


if __name__ == "__main__":
    main()
