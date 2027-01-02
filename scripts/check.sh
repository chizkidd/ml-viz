#!/bin/sh
# Rebuild all template-backed explainers, optionally check for drift, and run all test suites.
# Usage:
#   sh scripts/check.sh                 # rebuild + run all tests
#   sh scripts/check.sh --check-clean   # rebuild + fail if generated index.html drifted + run all tests
set -eu

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

echo "==> Learning paths and sources"
if [ "${1:-}" = "--check-clean" ]; then python3 scripts/site.py --check; else python3 scripts/site.py; fi

echo "==> Rebuilding pages"
python3 inference-playground/build.py
python3 speculative-decoding/build.py
python3 igbo-tone-loss/build.py
python3 td-lambda/build.py
python3 policy-gradients/build.py
python3 muon-optimizers/build.py
python3 moe-routing/build.py
python3 paged-attention/build.py
python3 diffusion-sampling/build.py
python3 qlora/build.py
python3 gpt2-lab/build.py
python3 masked-autoencoder/build.py
python3 tone-marks-in-text/build.py
python3 difference-real/build.py

if [ "${1:-}" = "--check-clean" ]; then
  echo "==> Checking for generated HTML drift"
  git diff --exit-code -- \
    inference-playground/index.html \
    speculative-decoding/index.html \
    igbo-tone-loss/index.html \
    td-lambda/index.html \
    policy-gradients/index.html \
    muon-optimizers/index.html \
    moe-routing/index.html \
    paged-attention/index.html \
    diffusion-sampling/index.html \
    qlora/index.html \
    gpt2-lab/index.html \
    masked-autoencoder/index.html \
    tone-marks-in-text/index.html \
    difference-real/index.html
fi

echo "==> Running shared chart tests"
node shared/tests/test_charts.js
node shared/tests/test_design.js

echo "==> Running inference-playground tests"
node inference-playground/tests/test_sim.js

echo "==> Running speculative-decoding tests"
node speculative-decoding/tests/test_spec.js

echo "==> Running igbo-tone-loss tests"
node igbo-tone-loss/tests/test_metrics.js

echo "==> Running flashattention-tiling tests"
node flashattention-tiling/tests/test_fa.js

echo "==> Running muon-optimizers tests"
node muon-optimizers/tests/test_muon.js

echo "==> Running policy-gradients tests"
node policy-gradients/tests/test_pg.js

echo "==> Running moe-routing tests"
node moe-routing/tests/test_moe.js

echo "==> Running paged-attention tests"
node paged-attention/tests/test_paged.js

echo "==> Running diffusion-sampling tests"
node diffusion-sampling/tests/test_diffusion.js

echo "==> Running gpt2-lab tests"
node gpt2-lab/tests/test_gpt2.js

echo "==> Running qlora tests"
node qlora/tests/test_qlora.js

echo "==> Running masked-autoencoder tests"
node masked-autoencoder/tests/test_mae.js

echo "==> Running tone-marks-in-text tests"
node tone-marks-in-text/tests/test_tone.js

echo "==> Running difference-real tests"
node difference-real/tests/test_diff.js

echo "==> Running td-lambda tests (Node vs NumPy)"
if python3 -c "import numpy" 2>/dev/null; then
  sh td-lambda/tests/run.sh
else
  echo "ERROR: numpy is required for td-lambda/tests/run.sh (pip install numpy)" >&2
  exit 1
fi

echo "ALL CHECKS PASSED"
