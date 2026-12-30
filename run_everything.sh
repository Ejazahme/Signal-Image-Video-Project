#!/usr/bin/env bash
set -e
step() { echo "[$(date +%T)] $1"; }
step "step 1/11  install packages"; python -m pip install -r requirements.txt
mkdir -p results/tables; python -m pip freeze > results/environment.txt
step "step 2/11  kodak images"; python src/data.py
step "step 3/11  sanity checks"; python src/checks.py
step "step 4/11  tune the deblocking filter"; python src/tune_deblock.py
step "step 5/11  main experiment"; python src/run_all.py --resume
step "step 6/11  validation"; python src/validate.py || echo "validation found problems, see results/tables/validation.txt, continuing"
step "step 7/11  robustness check with lpips-vgg"; python src/robustness.py
step "step 8/11  analysis"; python src/analysis.py
step "step 9/11  visual crops"; python src/crops.py
step "step 10/11 error spectrum"; python src/spectrum.py
step "step 11/11 ablations and workflow figure"; python src/ablation.py; python src/diagram.py
step "done. results in results/, verdict in results/tables/verdict.txt"
