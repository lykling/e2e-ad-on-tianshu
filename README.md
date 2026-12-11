# e2e-ad-on-tianshu

**Real end-to-end autonomous driving running on [TIANSHU](https://github.com/lykling/tianshu)** — not a mock:
a real network, real data (or a real simulator), real inference, all orchestrated as one declarative flow.

## What this is

NVIDIA PilotNet (Bojarski et al. 2017, the one-stage camera → steering network) deployed as
operators inside a TIANSHU flow, with open-loop evaluation on replayed open driving data:

```
camera replay source ──map──> preprocess (BT.601 RGB→YUV, normalize) ──map──> PilotNet forward ──sink──> eval
 (10 Hz, Udacity)               with_wcet(2 ms)                          with_wcet(20 ms)     SLA 100 ms + per-frame lineage
```

- **Training lives outside the framework** (Python/PyTorch, `tools/`); **inference lives inside**
  (hand-written C++ forward pass, flat binary weights, zero inference-engine dependencies) —
  exactly TIANSHU's split: orchestration and SLA belong to the framework, the model belongs to the operator.
- Every steering prediction carries lineage back to the camera frame that produced it.
- The camera → steering deadline is verified at load time and checked against runtime histograms.

## Milestones

| # | Content | Status |
|---|---|---|
| M0 | Repo skeleton + tianshu subproject integration + PilotNet C++ forward + synthetic-frame smoke | ✅ |
| M1 | Real-data replay inference (Ch2_002 HMB bags → center frames + steering pairing → per-frame steering/MAE/lineage inside the flow) | ✅ 33,808 frames extracted (matches the canonical community count), flow replay PASS |
| M2 | PilotNet training + open-loop evaluation | ✅ Trained on HMB_1/2/4/6 (29,573 frames) → held-out HMB_5: **corr 0.70 / MAE 0.185** (mean-predictor baseline 0.37); in-flow MAE 0.107 over the leading 521 frames; torch↔C++ forward pointwise identical (fwd_check, 6 decimals) |
| M3 | CARLA closed loop (Phase B): sensor bridge + the same flow driving | ✅ TCP lockstep bridge (protocol v0: `[u32 len][RGB]` down / `[f32 steer]` up); 30 s acceptance: flow 410 messages PASS, bridge 250 frames **0 timeouts**, vehicle drove ~30 m (up to 16.3 km/h, scene-correlated steering) then stopped against a wall — expected for real-road weights under the simulator domain gap; **the gate is loop integrity, not driving quality** (domain-gap fine-tuning below) |
| M4 | Closed-loop driving-distance iteration (curve-balanced fine-tune × speed policy) | ✅ 71 m → **~91 m** (`--steer-balance 0.5` + `--export-last` sim-only fine-tune; bridge `--throttle 0.12` ≈5 km/h; terminal failure attributed to the right curb at the x≈25.5 junction approach: rides the oncoming lane then S-corrects past center into the curb — reproduced at 4.4–7.9 km/h, a lane-centering accuracy limit (training data), not calibration) |
| M5 | Recovery-data iteration (PilotNet-style three-camera left/right views + label correction) | ✅ ~91 m → **~108 m** (collector `--lr-cameras`: left/right cameras at y=±1 m with ±0.15 rad corrective labels, 922×3 frames; retrained mean\|lane offset\| 0.43→0.25 m; three consecutive runs 107.6/107.0/108.0 m; two junction curves passed; the remaining gap at 108 m is a +2–3 m right drift inside a junction — junction behavior, see next phase) |
| M6 | Navigation command input (CILR conditional imitation) | ✅ ~108 m → **1.4 km continuous cruise** (protocol v1 adds a 1-byte command downlink; conv1 input = 3ch YUV + 3 one-hot command planes; legacy 3ch weights warm-start zero-padded; commands auto-labeled from a 3.5 s trajectory lookahead with a sign self-check L=−0.116/R=+0.127; bridge `--turn-plan l,l` activates within ~20 m of a junction. 600 s run: 1406 m zero collisions, all 8 junctions passed, bounded lane offset (quarterly mean\|off\| 0.39/0.30/0.33/0.33, no growth); boot variance occasionally crashes early inside a junction (35 m, worse under memory pressure). torch↔C++ forward aligned to 1e-6 across all three commands) |
| M7 | Speed channel (Phase S: P longitudinal control + red-light rule shell, "from cruising to stopping") | ✅ Protocol v3 downlink (+1 byte quantized speed `v_q=v*17`) / v2 uplink (`[f32 steer][f32 v_des]`); conv1 7ch (+ego-speed plane), 2-wide head (steer + v_des/15); four blob generations load via zero-padded expansion (254630/254030/254019/252219, steer bit-identical, verifiable); bridge P throttle/brake + red-light shell (stop/hold/launch on green) + vfloor anti-deadlock. Collected 14,083 frames (10 NPCs + red lights, 990 stop frames). **600 s acceptance: 1904 m zero collisions, 30 turns, 10 decel events, a full red-light stop-and-go cycle (1667 ticks held)**. Two-level probes settled the architecture: the speed-deciding variables (light state, lead vehicles) are not in the single-frame 66×200 visible information (joint fine-tune corr −0.07; a fresh head on all 1152 frozen features corr −0.05) → the net's speed head is a marginal modulator and "knowing when to stop" rides the rule shell (System-2 split); joint fine-tuning dilutes steering authority (closed-loop junction divergence while offline metrics look fine) → `--freeze-trunk` trains only the speed row (steer bit-identical to the 1406 m weights). Validated closed-loop envelope: commands >2.2 m/s (actual ~1.5 after P droop) crash at the spawn junction at 14 km/h — defaults vmax 2.2 / vfloor 1.5 are the validated envelope; boot variance remains (same config 26 m↔1904 m) |

Data fact: the official `Ch2_001/final_example.csv` carries **template FALSE angles** (the official
README warns about it; empirically, self-split training on those labels gives corr≈0 and predictions
collapse to a constant — the model's optimum under noise labels). Visual material only, never an
evaluation set; real evaluation uses the HMB holdout.

## Build and run

Dependencies: CMake ≥ 3.24, a C++20 compiler, a tianshu checkout as a sibling directory (or
`-DTIANSHU_SOURCE_DIR=`), LZ4/ZSTD (pkg-config).

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

Python environments (trainer and CARLA client are separate):

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
# Blackwell (sm_120) GPUs need torch from the cu128 index:
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu128
# The CARLA 0.9.16 client needs Python <= 3.12 (3.13 is unsupported):
python3.12 -m venv .venv-carla && .venv-carla/bin/pip install carla==0.9.16 numpy
```

Data, training, replay:

```bash
# one-time: fetch + extract (see data/README.md)
sh scripts/download_data.sh --name Ch2_002 --url <archive.org direct link> --dest data/raw
.venv/bin/python tools/extract_bags.py data/raw/Ch2_002      # 33,808 frames
# train (HMB_5 held out for validation)
.venv/bin/python tools/train_pilotnet.py \
  --data data/raw/Ch2_002_segments/HMB_1,data/raw/Ch2_002_segments/HMB_2,data/raw/Ch2_002_segments/HMB_4,data/raw/Ch2_002_segments/HMB_6 \
  --val-data data/raw/Ch2_002_segments/HMB_5 --epochs 20
# full replay evaluation inside the TIANSHU flow (per-frame lineage + SLA + MAE)
E2E_DATA_DIR=data/raw/Ch2_002_segments/HMB_5 E2E_REPLAY_INTERVAL_MS=1 ./build/pilotnet_drive
# torch<->C++ forward contract probe (same tensor, pointwise comparison)
./build/fwd_check weights/pilotnet.bin <tensor.f32>
```

CARLA closed loop (three processes: server / Python bridge / flow). CARLA 0.9.16 stable tarball:
`https://carla-releases.s3.us-east-005.backblazeb2.com/Linux/CARLA_0.9.16.tar.gz`
(the old official S3 endpoints return 403). Run the server commands from the CARLA install directory.

```bash
# 1a. windowed server for live viewing (Low quality is ~3x smoother than Epic;
#     measured sim-tick rates: Epic windowed 4.7 / Low windowed 13.6 / offscreen 38)
./CarlaUE4.sh -windowed -ResX=1280 -ResY=720 -quality-level=Low
# 1b. or headless for recording (offscreen runs at full speed; encode afterwards for smooth playback)
./CarlaUE4.sh -RenderOffScreen -nosound
# 2. bridge + control (+ recording; keep PNG sequences on disk, they are large)
.venv-carla/bin/python tools/carla_bridge.py --duration 60 --sync --record data/recordings/loop
#    longitudinal (M7+): the net outputs v_des and the bridge P-tracks throttle/brake;
#    validated envelope --vmax 2.2 / --vfloor 1.5 (commanded 2.2 tracks to ~1.5 m/s actual;
#    red lights are stopped/held/launched by the rule shell)
#    steering calibration knobs (default off): --steer-alpha EMA / --steer-rate per-frame limit;
#    --log-every 10 for finer telemetry, --tick-log <csv> for full-resolution per-tick data
ffmpeg -framerate 10 -i data/recordings/loop/%06d.png -c:v libx264 -pix_fmt yuv420p -r 30 data/recordings/loop.mp4
# 3. the flow (fine-tuned weights)
E2E_CARLA=1 E2E_WEIGHTS=weights/pilotnet_carla.bin ./build/pilotnet_drive
```

Environment variables: `E2E_WEIGHTS` (weights path, default `weights/pilotnet.bin`),
`E2E_DATA_DIR` (replay mode: a directory with a metadata csv + `center/` frames; header-tolerant
column parsing; jpg/png/ppm frames; decode → crop rows [140,440) → nearest-neighbor resize to the
network input — constants mirrored with the trainer), `E2E_REPLAY_INTERVAL_MS` (replay pacing,
default 100; set 1 for offline sweeps), `E2E_CARLA[=host:port]` (closed-loop mode, default
127.0.0.1:24567), `E2E_CARLA_SECONDS` (closed-loop duration, default 30).

## Weight file layout

A single float32 blob, flattened in layer order; the mirror tables live in `src/pilotnet.h`,
`tools/gen_weights.py` and `tools/train_pilotnet.py` (change one, sync the others):

- per conv layer: `[out*in*k*k weights (out,in,kh,kw) row-major] + [out biases]`
- conv1 input 7ch (YUV + 3 command planes + ego-speed plane); the conv chain flattens to 1152,
  then FC 100→50→10→**2** (steer rad + v_des/15); per layer `[out*in weights] + [out biases]`
- current size 254,630 floats; historical layouts 254,030 (6ch 2-wide) / 254,019 (6ch 1-wide) /
  252,219 (3ch 1-wide) are auto-expanded zero-padded by the loader based on file size (the steer
  path stays bit-identical); new plane/output taps start at zero, the speed bias starts at cruise

## tianshu integration

tianshu has no `install()` rules yet, so this repo consumes it as a **sibling source subproject**:
`add_subdirectory(... EXCLUDE_FROM_ALL)` builds only the library target — its tests/examples/cli
stay out of the default build; message-format backends are all off (POD path only) and cross-machine
transport is off. Switch once tianshu grows `find_package()` support.

## Maintainer and license

Pride Leong · 2026 · Apache License 2.0 (see [LICENSE](LICENSE))
