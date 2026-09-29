# External weights

This directory intentionally contains no model weights. For the published KITTI
cache recipe, provide:

- `dino_salad.ckpt` (SHA256 `6b3f1720954293e83da6966c5cfcfc6713200d7fefadcca76fc51aeb80b3cada`)
- `dinov2_vitb14_pretrain.pth` (SHA256 `0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73`)

Place them here or pass `--salad-checkpoint` and `--dinov2-checkpoint` to
`AdaVGGT.pre.loop_cache`.
