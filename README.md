# AdaVGGT

**AdaVGGT: Self-Supervised Test-Time Adaptation of VGGT**

[Project website](https://shaoyaoqw.github.io/AdaVGGT/) · [Paper (arXiv)](https://arxiv.org/abs/2612.03732)

AdaVGGT adapts VGGT to a video at test time using photometric reprojection and cross-frame depth consistency. It caches frozen aggregator features, updates rank-8 LoRA parameters in the depth and camera heads, and carries adapter parameters and Adam state across overlapping windows.

**Use the VGGT implementation included in `vggt/`. We slightly modify the original VGGT camera head to preserve gradients through accumulated pose updates while detaching the refinement feedback. Do not replace it with an unmodified public VGGT checkout.**

## Installation

Python 3.10+ and a CUDA-capable GPU are required for full inference. The KITTI experiments used PyTorch 2.8 and CUDA 12.8.

```bash
cd AdaVGGT
python -m venv .venv
source .venv/bin/activate
# Install PyTorch/torchvision for your CUDA version, then:
pip install -e ".[dev]"
```

For sky-mask and loop-cache generation, install `pip install -e ".[preprocess]"`. External backend sources are included in `third_party/`; see [backend setup](third_party/README.md) for checkpoints and attribution.

## KITTI Odometry

Place the pretrained VGGT checkpoint at `ckpt/model.pt`. Dataset layout:

```text
kitti_odometry/dataset/
  sequences/00/image_2/000000.png
  sequences/00/calib.txt
  poses/00.txt
  ...
```

Prepare window manifests, SAM3 sky masks and loop predictions using [these commands](docs/kitti.md). Run one sequence:

```bash
python -m AdaVGGT.cli.run_kitti \
  --sequence 00 --kitti-root /path/to/kitti_odometry \
  --data-root cache/kitti_windows --sky-cache cache/sky \
  --loop-root cache/loops --loop-pred-root cache/loop_predictions \
  --checkpoint ckpt/model.pt --output-root outputs/kitti
```

Defaults: 60-frame windows, 30-frame overlap, 70 updates, rank 8, learning rates `3e-4`, calibrated P2 intrinsics and fixed initial photometric automasks. Raw and adapted outputs use the same RANSAC/loop-closure stitcher. ATE is translation RMSE after full-sequence Sim(3) alignment.

For all 00–10 sequences on eight GPUs (Linux, Bash 4.3+):

```bash
KITTI_ROOT=/path/to/kitti_odometry bash launch_kitti_8gpu.sh
```

Override `PYTHON`, `CHECKPOINT`, cache/output roots or `LOCAL_GPUS` as needed. Results are saved to `outputs/kitti/seqXX/summary.json`; the launcher also writes `aggregate.json`. Completed windows resume automatically; use `--no-resume` for a fresh run. Use a separate output directory when changing configuration.

## Custom sequences

Create a JSON manifest with ordered images and intrinsics in original-image pixels:

```json
{
  "scene": "example",
  "images": ["images/000000.png", "images/000001.png"],
  "K": [[500, 0, 320], [0, 500, 240], [0, 0, 1]]
}
```

```bash
python -m AdaVGGT.cli.run_generic \
  --manifest /path/to/manifest.json --checkpoint ckpt/model.pt \
  --output-root outputs/example --window 60 --overlap 30
```

This saves raw/adapted window predictions and adapter states. Optional sky masks can be added with `AdaVGGT.pre.sam3_cache`; trajectory composition is dataset-specific.

## Development

```bash
pytest -q
```

Console output shows window progress and final metrics. Add `--verbose` for backend logs or `--diagnostics` to save per-update losses and alignment details.

## Acknowledgments

Built on [VGGT](vggt/README.md), [VGGT-Align](third_party/vggt_align/README.md), [VGGT-Long](third_party/vggt_long/README.md) and [SAM3](third_party/sam3/README.md). Their licenses are retained alongside the vendored source.
