#!/bin/bash
# Does averaging the last 10 checkpoints help? (2026-12-05) v31's single checkpoints at 622, 628,
# 634 and 640M (640M = policies/v31.npz), on the same problems as v31_eval/ (which has the avg10),
# so each pairs with v31_640_avg10 problem by problem. Run from anywhere.
set -e
R=/home/pitot/repos/ucb-classes/2026-fa/eecs221/final-project
D=$R/runs/analysis/review-2026-11-26
O=$D/avg_check
PY="nice -n 10 env OPENBLAS_NUM_THREADS=1 $R/.venv/bin/python $D/robust.py $R $D"
C=file:v31_s622,file:v31_s628,file:v31_s634,file:v31_s640
run() { $PY $O/$1.csv --bench $D/$2.npz --controllers $C --conditions nominal,cmd1 --servo fitted --workers 8 > $O/$1.log 2>&1; }
run voxel heldout_voxel
run v2 heldout_v2
echo done
