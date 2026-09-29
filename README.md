# AdaVGGT

AdaVGGT adapts VGGT online over consecutive frame windows while preserving
optimizer state between windows. The published KITTI recipe has one fixed data
path:

```text
KITTI RGB frames
  -> 60-frame / 30-overlap manifests
  -> SAM3 sky masks
  -> online VGGT inference + 70 LoRA updates per window
  -> saved raw and adapted window predictions
  -> VGGT-Align scale estimation and stitching
  -> optional VGGT-Long loop constraints
  -> KITTI trajectory metrics
```

Generated masks and loop predictions are caches, not hidden inputs. The commands
below rebuild and validate them from raw KITTI frames and pinned external
backends.

## Required inputs

Run commands from the repository root. This guide uses:

```bash
ROOT="$PWD"
PYTHON="${PYTHON:-/high_perf_store3/l3_data/shaoyao/envs/Uvggt/bin/python}"
KITTI_ROOT="${KITTI_ROOT:-/path/to/kitti_odometry}"
CHECKPOINT="${CHECKPOINT:-$ROOT/ckpt/model.pt}"
SAM3_CHECKPOINT="${SAM3_CHECKPOINT:-/path/to/sam3.pt}"
DATA_ROOT="${DATA_ROOT:-$ROOT/.tmp/data_ttt_w60o30/kitti_odometry}"
SKY_CACHE="${SKY_CACHE:-$ROOT/.tmp/sam3_sky_frame_cache_v2}"
LOOP_ROOT="${LOOP_ROOT:-$ROOT/.tmp/vggtlong_loops_allseq}"
LOOP_PRED_ROOT="${LOOP_PRED_ROOT:-$ROOT/.tmp/vggtlong_direct_loop_w60o30}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/.tmp/adavgtt_kitti_w60o30_70_70}"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# Optional when AdaVGGT is copied outside the host VGGT checkout:
# export ADAVGGT_VGGT_ROOT=/path/to/vggt/repository
```

`KITTI_ROOT` must contain the standard odometry layout:

```text
$KITTI_ROOT/dataset/
  poses/00.txt ... 10.txt
  sequences/00/image_2/*.png
  sequences/00/calib.txt
  ...
```

The SAM3, VGGT-Long, and VGGT-Align runtime sources are vendored under
`AdaVGGT/third_party`, so this pipeline does not need network access or submodule
initialization. Their provenance, external weights, and path overrides are
documented in [`third_party/README.md`](third_party/README.md) and
[`third_party/sources.lock.json`](third_party/sources.lock.json).

## 1. Build window manifests

This is deterministic metadata generation; it does not run a model. The output
matches the historical `geometry_tta` w60/o30 manifest contract, including the
short final window.

```bash
"$PYTHON" -m AdaVGGT.pre.kitti_windows \
  --kitti-root "$KITTI_ROOT" \
  --output-root "$DATA_ROOT" \
  --sequences 00,01,02,03,04,05,06,07,08,09,10 \
  --window 60 --overlap 30
```

Each output directory is named `kitti_odometry_<sequence>_<chunk>` and contains
`frames.txt` plus `metadata.json`. The launcher checks consecutive chunk indices
and the exact 30-frame overlap.

## 2. Build the SAM3 sky cache

For published-result parity, keep `--text-prompt sky` and
`--original-size-order wh`. The latter preserves the historical SAM3 metadata
order; changing it to `hw` can change masks for non-square images.

Single-GPU generation:

```bash
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m AdaVGGT.pre.sam3_cache \
  --kitti-root "$KITTI_ROOT" \
  --cache-dir "$SKY_CACHE" \
  --sequences 00,01,02,03,04,05,06,07,08,09,10 \
  --sam3-checkpoint "$SAM3_CHECKPOINT" \
  --batch-size 8 --device cuda \
  --text-prompt sky --original-size-order wh
```

The command is resumable: valid boolean masks of the expected shape are reused.
For eight independent shards, launch the same command eight times with
`--world-size 8 --rank 0` through `--rank 7`, assigning one visible GPU to each
process. Validate all frames after every shard finishes:

```bash
"$PYTHON" -m AdaVGGT.pre.sam3_cache \
  --kitti-root "$KITTI_ROOT" \
  --cache-dir "$SKY_CACHE" \
  --sequences 00,01,02,03,04,05,06,07,08,09,10 \
  --coverage-only
```

A successful report has `"complete": true`, zero missing/malformed files, and a
`provenance.json` in `$SKY_CACHE`. KITTI cache files use the loader's exact
contract, for example `kitti_00_f000000_154x518_sky.npy`.

## 3. Build VGGT-Long loop caches

Only sequences `00,02,05,06,07,09` use loop constraints in the published KITTI
recipe. First run VGGT-Long's SALAD detector:

```bash
VGGT_LONG="$ROOT/AdaVGGT/third_party/vggt_long"
NUMBA_CACHE_DIR="$LOOP_ROOT/numba_cache_detect" \
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m AdaVGGT.pre.loop_cache \
  --mode detect \
  --image-root "$KITTI_ROOT/dataset/sequences" \
  --loop-root "$LOOP_ROOT" \
  --sequences 00,02,05,06,07,09 \
  --salad-checkpoint "$VGGT_LONG/weights/dino_salad.ckpt" \
  --dinov2-checkpoint "$VGGT_LONG/weights/dinov2_vitb14_pretrain.pth" \
  --batch-size 64
```

Then run the upstream VGGT-Long model on every actionable loop-window pair. The
window parameters are part of the cache identity and must remain 60/30/10:

```bash
NUMBA_CACHE_DIR="$LOOP_PRED_ROOT/numba_cache_predict" \
CUDA_VISIBLE_DEVICES=0 "$PYTHON" -m AdaVGGT.pre.loop_cache \
  --mode predict \
  --image-root "$KITTI_ROOT/dataset/sequences" \
  --loop-root "$LOOP_ROOT" \
  --loop-pred-root "$LOOP_PRED_ROOT" \
  --sequences 00,02,05,06,07,09 \
  --checkpoint "$CHECKPOINT" \
  --window 60 --overlap 30 --half-window 10
```

Generation is resumable unless `--force` is passed. Validate closure files and
every expected `loop_*.npy` before launching AdaVGGT:

```bash
NUMBA_CACHE_DIR="$LOOP_PRED_ROOT/numba_cache_validate" \
"$PYTHON" -m AdaVGGT.pre.loop_cache \
  --mode validate \
  --image-root "$KITTI_ROOT/dataset/sequences" \
  --loop-root "$LOOP_ROOT" \
  --loop-pred-root "$LOOP_PRED_ROOT" \
  --sequences 00,02,05,06,07,09 \
  --window 60 --overlap 30 --half-window 10
```

A successful validation has `"complete": true`. `LOOP_ROOT` stores retrieval
pairs (`seqNN/loop_closures.txt`); `LOOP_PRED_ROOT` stores the VGGT predictions
for those pairs (`seqNN/loop_*.npy`). They are deliberately separate because the
small retrieval result and the large geometric prediction have different costs.

## 4. Preflight and launch

To inspect one sequence without loading VGGT or changing result files:

```bash
"$PYTHON" -m AdaVGGT.cli.run_kitti \
  --sequence 02 \
  --data-root "$DATA_ROOT" \
  --kitti-root "$KITTI_ROOT" \
  --sky-cache "$SKY_CACHE" \
  --checkpoint "$CHECKPOINT" \
  --output-root "$OUTPUT_ROOT" \
  --loop-root "$LOOP_ROOT" \
  --loop-pred-root "$LOOP_PRED_ROOT" \
  --steps 70 --rank 8 --preflight-only
```

The eight-GPU launcher runs this preflight for all eleven sequences before
starting any worker. It also gives each worker a private Numba cache, preventing
same-named `loop_utils` modules from VGGT-Long and VGGT-Align from reusing stale
JIT artifacts.

```bash
UVGGT_ENV=/path/to/Uvggt \
KITTI_ROOT="$KITTI_ROOT" \
DATA_ROOT="$DATA_ROOT" \
CHECKPOINT="$CHECKPOINT" \
SKY_CACHE="$SKY_CACHE" \
LOOP_ROOT="$LOOP_ROOT" \
LOOP_PRED_ROOT="$LOOP_PRED_ROOT" \
OUTPUT_ROOT="$OUTPUT_ROOT" \
LOCAL_GPUS=0,1,2,3,4,5,6,7 \
RESUME=1 \
bash AdaVGGT/launch_kitti_8gpu.sh
```

Useful controls are `PYTHON`, `UVGGT_ENV`, `DEVICE`, `RESUME`, and
`NUMBA_CACHE_ROOT`. The published entry point enforces `STEPS=70` and
`ADAPT_RANK=8`. Logs are written to `$OUTPUT_ROOT/logs`; final aggregation is
`$OUTPUT_ROOT/aggregate.json`. This reproduces the fixed 70-step result. It does
not run the historical 10-to-100 adaptation-budget sweep.

Use `DRY_RUN=1` to print the sequence/GPU assignment after validating the input
paths, without running preflight or model inference.

## Generic sequences

`sam3_cache` uses the same generic loader as `run_generic`. A minimal manifest
contains ordered images, frame IDs, and original-pixel intrinsics:

```json
{
  "scene": "example",
  "images": ["images/000000.png", "images/000001.png"],
  "frame_ids": [0, 1],
  "K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]]
}
```

Generate masks and a derived manifest, then run online adaptation:

```bash
"$PYTHON" -m AdaVGGT.pre.sam3_cache \
  --source /data/example/manifest.json \
  --cache-dir /cache/sam3 \
  --output-manifest /cache/sam3/example/manifest.json \
  --sam3-checkpoint "$SAM3_CHECKPOINT" \
  --original-size-order wh

"$PYTHON" -m AdaVGGT.cli.run_generic \
  --manifest /cache/sam3/example/manifest.json \
  --checkpoint "$CHECKPOINT" \
  --output-root /results/example \
  --window 60 --overlap 30 --steps 70 --rank 8
```

The derived manifest records the SAM3 source and checkpoint basename and points
to boolean masks in original-image pixel space. It remains readable by the same
`inputs.generic` path used for manifests without masks.

## Verification

Fast checks after editing or setting up a new checkout:

```bash
bash -n AdaVGGT/launch_kitti_8gpu.sh
"$PYTHON" -m py_compile \
  AdaVGGT/pre/kitti_windows.py \
  AdaVGGT/pre/sam3_runtime.py \
  AdaVGGT/pre/sam3_cache.py \
  AdaVGGT/pre/loop_cache.py \
  AdaVGGT/cli/run_kitti.py
"$PYTHON" -m pytest -q AdaVGGT/tests
```
