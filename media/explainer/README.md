# Explainer video

`index.html` is a 95 s, 1920×1080 vector animation (SVG + HTML, no external assets). Everything is driven by a
deterministic `window.render(t)`, so each frame is reproducible. `data.json` holds the real numbers it plots,
taken from the hardware runs in `results/phase4/runs/`.

Render to MP4 (needs Node, Google Chrome and ffmpeg):

```bash
cd media/explainer
npm i puppeteer-core
node render.mjs --data data.json --out ../quantum-mri-relaxivity-explainer.mp4
# preview single frames:  node render.mjs --data data.json --stills 12,40,66 --outdir /tmp
```
