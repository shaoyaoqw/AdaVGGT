# Preparing KITTI inputs

Run from the AdaVGGT repository root after installation. Set `KITTI_ROOT` to the directory containing `dataset/sequences` and `dataset/poses`. Place the VGGT, SAM3, SALAD and DINOv2 checkpoints in `ckpt/`.

```bash
export KITTI_ROOT=/path/to/kitti_odometry

python -m AdaVGGT.pre.kitti_windows \
  --kitti-root "$KITTI_ROOT" --output-root cache/kitti_windows

python -m AdaVGGT.pre.sam3_cache \
  --kitti-root "$KITTI_ROOT" --cache-dir cache/sky \
  --sam3-checkpoint ckpt/sam3.pt

python -m AdaVGGT.pre.loop_cache --mode detect \
  --image-root "$KITTI_ROOT/dataset/sequences" --loop-root cache/loops \
  --sequences 00,02,05,06,07,09 \
  --salad-checkpoint ckpt/dino_salad.ckpt \
  --dinov2-checkpoint ckpt/dinov2_vitb14_pretrain.pth

python -m AdaVGGT.pre.loop_cache --mode predict \
  --image-root "$KITTI_ROOT/dataset/sequences" --loop-root cache/loops \
  --loop-pred-root cache/loop_predictions --sequences 00,02,05,06,07,09 \
  --checkpoint ckpt/model.pt --window 60 --overlap 30 --half-window 10
```

SAM3 defaults to prompt `sky` and `--original-size-order wh`, matching the KITTI cache convention used in the experiments. Keep these settings for reproduction. Sky generation supports `--rank` and `--world-size` for sharding across independent GPU processes. Existing valid cache entries are reused.

Validate caches before adaptation:

```bash
python -m AdaVGGT.pre.sam3_cache \
  --kitti-root "$KITTI_ROOT" --cache-dir cache/sky --coverage-only

python -m AdaVGGT.pre.loop_cache --mode validate \
  --image-root "$KITTI_ROOT/dataset/sequences" --loop-root cache/loops \
  --loop-pred-root cache/loop_predictions --sequences 00,02,05,06,07,09
```

`run_kitti --preflight-only` checks one sequence without running adaptation. Loop constraints are used for sequences 00, 02, 05, 06, 07 and 09. The eight-GPU launcher validates every sequence and uses separate Numba caches per worker.
