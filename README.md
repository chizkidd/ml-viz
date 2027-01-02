# ml-viz

Interactive explainers for ML, RL, optimization, architectures, speech, and LLM inference, built from real experiments. Static HTML, CSS and JavaScript, no framework and no tracking.

| Folder | What it is | Status |
|---|---|---|
| `inference-playground/` | Continuous batching (prefill budgets, KV admission caps, closed + open loop), paged KV cache + measured pool breakdown, decode roofline + KV crossover + A100/H100 predictions, Stages 12 to 15 vs vLLM with Graph-in-Batch paradox &amp; ablations, and chunked prefill, prefix caching and preemption (Stages 16 to 18). Real Tesla T4 numbers from [mini-vllm](https://github.com/chizkidd/mini-vllm). | ready |
| `speculative-decoding/` | Token-by-token draft/verify/rollback, the exact speedup law `E[tokens]/(k·c + v)`, and real T4 measurements from [mini-vllm](https://github.com/chizkidd/mini-vllm) Stages 6–11 showing why int8 and speculation fail to multiply. | ready |
| `flashattention-tiling/` | Tile-by-tile FlashAttention with online softmax, verified against naive attention in the browser. Single file. | ready |
| `paged-attention/` | Sequel to `flashattention-tiling`: step through copy + repeat, GQA head folding and in-place paged reads, online softmax by block, split rows with a combine step, a byte calculator, and Tesla T4 timings including the cases where in-place reads lost, from [mini-vllm](https://github.com/chizkidd/mini-vllm) Stages 13 to 15. | ready |
| `diffusion-sampling/` | DDPM vs DDIM from the same noise with an exact 2D noise predictor, step count and spacing, the noise schedule, classifier-free guidance, FID/IS measured on a CIFAR-10 model from [ddpm-ddim](https://github.com/chizkidd/ddpm-ddim), and an SDE tab (VP, sub-VP and VE noise, random vs ODE sampling, a trained sub-VP model) from [score-sde](https://github.com/chizkidd/score-sde). | ready |
| `gpt2-lab/` | A real GPT-2 124M run on TinyStories (loss, learning rate and saved stories by step), temperature and top-k on a tiny word-counting model, and parameter counts for the four GPT-2 sizes, from [gpt2-tinystories](https://github.com/chizkidd/gpt2-tinystories). | ready |
| `qlora/` | NF4 rounding against evenly spaced levels, low-rank updates, a memory calculator for four Llama sizes, and a real Llama 3.2 3B run (held-out loss, overfitting by pass, before/after answers) from [qlora](https://github.com/chizkidd/qlora). | ready |
| `masked-autoencoder/` | Real ViT-B reconstructions of CIFAR-10 images with 10% to 90% hidden, against a no-learning baseline, what the pictures borrow from the answer, encoder/decoder cost by masking ratio, and accuracy against GPU hours from [masked-autoencoder](https://github.com/chizkidd/masked-autoencoder). | ready |
| `moe-routing/` | Sparse top-k routing &amp; capacity overflow (dropped tokens), router collapse vs Switch aux loss vs DeepSeek-V3 aux-loss-free bias, and active vs total serving memory roofline. | ready |
| `muon-optimizers/` | Step-by-step quintic Newton-Schulz orthogonalization with exact singular values, SGD/Momentum/AdamW/Muon comparison on ill-conditioned matrices, and MuonClip per-head QK-logit clipping. | ready |
| `igbo-tone-loss/` | Tone and dot-below mark probe on 21 single-speaker clips with inline audio and a pitch curve for each (Praat, played in step with the audio), acoustic/export-chain audit metadata, language-based `analysis_group`s + Historical toggle, 8-class base-letter-aware alignment (`0/32` headline + alignment ambiguity), Levenshtein CER/WER profiles, exact DP resample distributions + LOO ranges, and a tab to score your own text in any language with marks. Data from [omniASR-igbo-blindspots](https://huggingface.co/datasets/Chiz/omniASR-igbo-blindspots) / [igbo-asr-tonal-evaluation](https://github.com/chizkidd/igbo-asr-tonal-evaluation). | ready |
| `tone-marks-in-text/` | How one marked Igbo letter can be stored several ways, words a plain search misses in FLORES-200, a perfect transcript that scores badly, token counts and lost marks for eight public tokenizers, and what removing marks merges. | ready |
| `difference-real/` | When a gap between two results is luck: redraw the CIFAR-10 test set behind the [masked-autoencoder](https://github.com/chizkidd/masked-autoencoder) 0.7-point gap (paired against unpaired), the same serving baseline run twice in one session and in three sessions, which ablation gaps in [mini-vllm](https://github.com/chizkidd/mini-vllm) Stages 13 to 15 clear that noise, and a runs-needed calculator with 200 simulated comparisons |
| `td-lambda/` | TD(lambda) on the 19-state random walk (step through eligibility traces, sweep lambda and alpha), the w/2w example, and Baird's counterexample with toggles for function approximation, bootstrapping, off-policy data and TDC. Simulated live with fixed seeds. | ready |
| `policy-gradients/` | Sutton &amp; Barto Ch. 13 sequel to `td-lambda`: Short Corridor with Switched Actions (exact analytical value curve vs &epsilon;-greedy), REINFORCE vs learned baseline variance reduction, and online Actor-Critic vs Monte Carlo. | ready |

## Publish with GitHub Pages
1. Create a **public** repo named `ml-viz`, push this folder to `main`.
2. Settings, Pages, Source: *Deploy from a branch*, branch `main`, folder `/ (root)`.
3. The site appears at `https://<user>.github.io/ml-viz/`.

Every page loads three shared files through relative links, so keep the folder layout as is:

- `shared/theme.css`: colours, type and layout for light and dark. The spacing, corner and border rules are in [`shared/DESIGN.md`](shared/DESIGN.md).
- `shared/ui.js`: persisted dark/light theme, accessible ARIA tabs with `#hash` deep-linking, links that carry a tab's settings, reduced-motion check, and hover/touch/focus SVG tooltips.
- `shared/charts.js`: line and bar charts, axis ticks, number tiles and button rows. Diagrams that only one page needs stay in that page.

**Links with settings.** Changing a slider or a choice updates the address, and the link button at the top copies it, for example `qlora/#memory?mM=Llama+3.2+3B&mR=v16&mG=v24`. A link holds the open tab's sliders, choices and random seeds. It leaves out playback position and anything typed into a text box. Settings are stored by element id, so renaming an id makes old links skip that setting. The comment above `keep` in `shared/ui.js` explains how to add a seed or leave something out.

## Build & verify everything

```bash
sh scripts/check.sh                # rebuilds all pages and runs all 16 test suites
sh scripts/check.sh --check-clean  # also fails if generated index.html drifted (run in CI)
```

Requires `python3`, `node`, and `numpy` (for the `td-lambda` Node-vs-NumPy cross-check).

```bash
python3 -m pip install playwright==1.66.1 && python3 -m playwright install chromium   # once
python3 scripts/browser_check.py                 # every page, about a minute
python3 scripts/browser_check.py qlora td-lambda # only these
```

This opens every page in a real browser (light, dark and phone width), presses every control, and fails on errors, `NaN`, sideways scrolling, cut-off controls and overlapping chart labels. Both run in CI. Add `data-check-ok` to an element that shows `NaN` on purpose.

## Extracting measured data
- **`inference-playground/`**: `python3 inference-playground/extract_data.py /path/to/mini-vllm/results > inference-playground/data.json && python3 inference-playground/build.py`
- **`paged-attention/`**: `python3 paged-attention/extract_data.py /path/to/mini-vllm/results > paged-attention/data.json && python3 paged-attention/build.py`
- **`speculative-decoding/`**: `python3 speculative-decoding/extract_data.py /path/to/mini-vllm/results > speculative-decoding/data.json && python3 speculative-decoding/build.py`
- **`diffusion-sampling/`** (needs `pillow`): `python3 diffusion-sampling/extract_data.py /path/to/ddpm-ddim /path/to/score-sde > diffusion-sampling/data.json && python3 diffusion-sampling/build.py`
- **`gpt2-lab/`**: `python3 gpt2-lab/extract_data.py /path/to/gpt2-tinystories > gpt2-lab/data.json && python3 gpt2-lab/build.py`
- **`qlora/`**: `python3 qlora/extract_data.py /path/to/qlora > qlora/data.json && python3 qlora/build.py`
- **`masked-autoencoder/`** (needs `numpy` and `pillow`): `python3 masked-autoencoder/extract_data.py /path/to/masked-autoencoder /path/to/masked-autoencoder/results > masked-autoencoder/data.json && python3 masked-autoencoder/build.py`
- **`igbo-tone-loss/`**: `python3 igbo-tone-loss/extract_data.py /path/to/igbo-asr-tonal-evaluation-research > igbo-tone-loss/data.json && python3 igbo-tone-loss/build.py`
- **`igbo-tone-loss/` pitch** (needs `ffmpeg`, `numpy` and `praat-parselmouth`): `python3 igbo-tone-loss/extract_pitch.py > igbo-tone-loss/pitch.json && python3 igbo-tone-loss/build.py`
- **`tone-marks-in-text/`**: `python3 tone-marks-in-text/extract_data.py /path/to/flores200_dataset > tone-marks-in-text/data.json && python3 tone-marks-in-text/build.py` (the script lists the download and the pinned packages)
- **`difference-real/`** (reads `masked-autoencoder/data.json` as well): `python3 difference-real/extract_data.py /path/to/mini-vllm/results > difference-real/data.json && python3 difference-real/build.py`

Every builder also supports `--inline` (`python3 <folder>/build.py --inline`) to write a single standalone `index.inline.html` with the shared files inlined.

## Learning paths and sources
`scripts/site.json` holds the learning paths and the "Where this came from" text for every page. `python3 scripts/site.py` writes both into the pages, along with the tags for the picture shown when a link is shared, and `scripts/check.sh` runs it first. When a page's data changes, update its commit there.

```bash
python3 -m pip install pillow                  # once, plus Playwright as above
python3 scripts/previews.py qlora              # redraw one picture (all when no page is named)
python3 scripts/site.py                        # link it, then rebuild with scripts/check.sh
```

The pictures are in `shared/previews/`. Redraw one when the chart it shows changes; nothing checks this for you.

## Adding a visualization
Create a folder, link `../shared/theme.css`, `../shared/ui.js` and `../shared/charts.js`, reuse the tokens (`--c-a`, `--c-b`, badges, tabs, cards), add a card to the root `index.html`, add the page to `scripts/site.json` (copy the `site:` and `share:` comment pairs from another page), draw its picture with `scripts/previews.py`, and wire its build/test into `scripts/check.sh` (the browser check finds new pages by itself).
