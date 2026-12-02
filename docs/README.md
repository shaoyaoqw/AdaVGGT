# Project website

The static website entry point is `docs/index.html`. Publish it from the
`main` branch and `/docs` folder in **Settings → Pages → Deploy from a branch**.
`.nojekyll` disables Jekyll processing.

Website: https://shaoyaoqw.github.io/AdaVGGT/

Local preview from the repository root:

```sh
python3 -m http.server 8000 --directory docs
```

To add the arXiv link, replace the disabled `#arxiv-link` button in
`index.html` with an `<a>` using the same icon and an `href` pointing to the
paper. Remove `disabled`, `button-pending`, and the “Coming soon” label.

Icon sources and licenses are listed in `assets/icons/NOTICE.md`.

Figures use local PNG previews; the source PDFs remain in `assets/`.

The depth gallery contains four comparisons cropped from the paper's depth
figure and saved as lossless WebP files. `assets/depth/provenance.json` records
the source, crop coordinates, per-frame errors, and dataset averages.

Quantitative depth results come from the paper's KITTI Depth, VKITTI2,
ScanNet++, and 7Scenes tables. The runtime and memory section uses the KITTI
efficiency table and its evaluation protocol. The 0.41 s figure is amortized
measured time per update; 26.42 GiB is peak allocated memory, distinct from
reserved memory and device usage.
