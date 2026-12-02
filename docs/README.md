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
