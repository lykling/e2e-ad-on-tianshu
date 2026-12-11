# Dataset landing (Phase A milestone 1) — ✅

- **Ch2_002** (training corpus): archive.org direct-link mirror of the official torrent
  (MD5 `f3178f88d9b970ed19be01d700b52a9f` verified). The 5 HMB bags unpack under
  `data/raw/Ch2_002/`; `tools/extract_bags.py` extracts them into
  `data/raw/Ch2_002_segments/<HMB_x>/{steering.csv, center/}` — **33,808 frames**
  (matches the canonical community sample count).
- **Ch2_001** (⚠️ false labels): `final_example.csv` carries the **template FALSE angles**
  the official README explicitly warns about. Empirically, self-split training on those
  labels gives val corr≈0 and predictions collapse to a constant (the model's optimum under
  noise labels). Visual/demo material only — **never an evaluation set**.
- Evaluation protocol (adopted here): HMB segment holdout — train HMB_1/2/4/6, validate HMB_5.

## Fetch (reproduce)

```sh
sh scripts/download_data.sh --name Ch2_002 \
  --url "https://archive.org/download/academictorrents_72dfc74e541cb2c53c027d233007808bc42bf103/Ch2_002.tar.gz"
.venv/bin/python tools/extract_bags.py data/raw/Ch2_002
```

## Dataset facts

| Item | Value |
|---|---|
| Dataset | Udacity Self-Driving Car Dataset (CH2 series) |
| Content | Center-camera JPG + `steering.csv` (timestamp, wheel angle, speed) |
| Size | ~2–3 GB per bag segment |
| Use | Replay inference (milestone 1) + PilotNet training (milestone 2, open-loop steering MAE) |
| License | Publicly released by Udacity (MIT); re-check the original page terms before redistributing |

## Landing steps

1. `scripts/download_data.sh --name <segment> --url <download-url> [--sha256 <hex>]`:
   refuses to run with under 20G free on the target filesystem → download → optional sha256
   verify → unpack into `data/raw/<segment>/`
2. Directory convention: `data/raw/<segment>/center/*.jpg` + `data/raw/<segment>/steering.csv`
3. `E2E_DATA_DIR=data/raw/<segment> ./build/pilotnet_drive` enters replay mode (fixed-rate
   10 Hz loop; per-frame steering, MAE against the recording, and lineage)
4. Milestone-2 training needs PyTorch in `.venv` (see `requirements.txt`; Blackwell/sm_120
   GPUs need the cu128 wheel index)

The replay path is fixture-verified (`tools/make_fixture.py` generates 8 PPM frames + CSV and
exercises parse → decode → resize → forward → MAE end to end). Without `E2E_DATA_DIR` the
binary runs the deterministic synthetic smoke; with a fixture or a real segment it replays.
