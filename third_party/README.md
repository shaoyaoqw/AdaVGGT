# External backends

Runtime sources are included with AdaVGGT; model weights are downloaded separately.

| Directory | Role | Checkpoint |
|---|---|---|
| `sam3/` | Sky segmentation | `ckpt/sam3.pt` |
| `vggt_long/` | SALAD retrieval and loop-window inference | `ckpt/dino_salad.ckpt`, `ckpt/dinov2_vitb14_pretrain.pth`, `ckpt/model.pt` |
| `vggt_align/` | Point-map alignment, scale estimation and loop optimization | None |

Install preprocessing dependencies with `pip install -e ".[preprocess]"`. See [KITTI preparation](../docs/kitti.md) for commands.

The online model uses `../vggt/`, which contains AdaVGGT's modified camera head. VGGT-Long's internal VGGT is used only for loop predictions. Use the bundled online implementation rather than a stock public VGGT checkout.

Source revisions and hashes are recorded in [sources.lock.json](sources.lock.json). Local changes update deprecated APIs, use standard logging and report loop-solver errors. Each backend retains its original license. Verify bundled files with:

```bash
python third_party/verify.py
```

Development overrides `ADAVGGT_SAM3_ROOT`, `ADAVGGT_VGGT_LONG_ROOT`, `ADAVGGT_VGGT_ALIGN_ROOT` and `ADAVGGT_VGGT_ROOT` accept repository roots. A VGGT override must include the same camera-head modification. The import bridges isolate VGGT-Long and VGGT-Align's identically named modules.
