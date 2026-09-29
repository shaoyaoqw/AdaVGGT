# External backends

AdaVGGT keeps orchestration and cache contracts locally. Segmentation, loop
retrieval/inference, scale alignment, and Sim(3) optimization come from external
source trees under this directory:

```text
third_party/
  sam3/        # repository root containing sam3/model_builder.py
  vggt_long/   # repository root containing LoopModels/ and base_models/
  vggt_align/  # repository root containing scale_prior.py and loop_utils/
```

The current checkout vendors the minimal runtime source closure for all three
backends. No network access and no `git submodule update` are required. Model
weights are intentionally external and documented below.

[`sources.lock.json`](sources.lock.json) records the offline source evidence,
reported revisions, archive hashes, and exactly which runtime portions are
vendored. A Git release may replace these directories with pinned submodules,
but vendored source is the supported offline layout here. Verify the byte-level
source closure after copying or packaging the project:

```bash
python AdaVGGT/third_party/verify.py
```

## Version record

The following facts are recoverable from the local offline materials:

| Backend | Source provenance | Required revision |
| --- | --- | --- |
| SAM3 | `https://github.com/facebookresearch/sam3` | Bundle manifest reports `8e451d5eb43c817b64ae7577fb7b9ae223db88a9`; this checkout is not Git-verified. |
| VGGT-Long | `https://github.com/DengKaiCQ/VGGT-Long.git` | `c160869d1d99c96bb227f414afb3bc68c29c9a76` |
| VGGT-Align | Local `VGGT-Align-main.zip` snapshot | ZIP comment: `4fbb1b48aff24c3e2df4a644d9c6267ba8f004c5`; archive SHA256: `ee10815502125f1fa6f51532752874b68ef9951ebfe9cc3ae34f210eb6fea247` |

The VGGT-Align archive does not contain an upstream clone URL, and no URL is
recorded elsewhere in this offline workspace. The vendored tree and archive
hash are sufficient for this offline layout; an upstream URL is only required
if a future release converts it to a Git submodule. The SAM3 commit above is
reported by the offline bundle manifest and is not locally Git-verified, so the
vendored tree hash is the authoritative byte-level record here.

## Runtime API boundary

AdaVGGT imports only the following upstream capabilities:

- `pre/sam3_runtime.py` calls SAM3's image model builder, API transforms,
  collator, and image postprocessor.
- `online/vggt.py` loads the host repository's official VGGT package while
  preserving AdaVGGT's published online-gradient contract. This is deliberately
  separate from VGGT-Long's modified internal VGGT snapshot.
- `pre/loop_cache.py` calls VGGT-Long's SALAD `LoopDetector`, `VGGTAdapter`, and
  loop-window mapping helper.
- `post/upstream.py` calls VGGT-Align's scale prior, point-map alignment,
  loop-list processing, Sim(3) estimation, and loop optimizer.

AdaVGGT owns naming, coverage checks, provenance files, window enumeration, and
conversion into the historical cache payload. It does not carry a second native
implementation of those three backends.

For an offline checkout stored elsewhere, point the bridges at repository roots:

```bash
export ADAVGGT_SAM3_ROOT=/opt/src/sam3
export ADAVGGT_VGGT_LONG_ROOT=/opt/src/VGGT-Long
export ADAVGGT_VGGT_ALIGN_ROOT=/opt/src/VGGT-Align
# The online adapter uses the repository VGGT implementation, not VGGT-Long.
export ADAVGGT_VGGT_ROOT=/opt/src/vggt
```

These overrides are useful for local development. Normal offline runs should use
the vendored sources so provenance does not depend on shell state.

## Weights

Weights are external artifacts and are not part of the vendored source trees:

| Consumer | Expected artifact |
| --- | --- |
| AdaVGGT and VGGT-Long prediction | VGGT checkpoint passed as `--checkpoint` |
| SAM3 sky masks | SAM3 checkpoint passed as `--sam3-checkpoint` or `SAM3_CHECKPOINT` |
| VGGT-Long retrieval | `weights/dino_salad.ckpt` and `weights/dinov2_vitb14_pretrain.pth` |

The two VGGT-Long retrieval weights used in this offline workspace have these
SHA256 values:

```text
6b3f1720954293e83da6966c5cfcfc6713200d7fefadcca76fc51aeb80b3cada  dino_salad.ckpt
0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73  dinov2_vitb14_pretrain.pth
```

The SAM3 checkpoint used in this offline workspace is
`sam3/weights/facebook-sam3/sam3.pt`, with SHA256:

```text
9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e
```

The VGGT checkpoint used in this offline workspace is `ckpt/model.pt`, with
SHA256:

```text
d15bf50a8615c8225ed48b51ea5cac673d82442ec0309036df555a053253afe0
```

A reproducer should verify every weight against release-provided hashes.

## Import isolation

VGGT-Long and VGGT-Align both expose a top-level `loop_utils` package. Do not put
both repositories globally at the front of `PYTHONPATH`. The AdaVGGT bridges
select and validate the intended source tree at import time. The KITTI launcher
also isolates `NUMBA_CACHE_DIR` per worker because Numba cache keys alone do not
protect against stale bytecode compiled from a same-named module in another
checkout.
