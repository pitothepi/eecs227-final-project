#!/bin/bash
# v32's planned held-out measurement (2026-12-05), done after it was stopped at 580M: averaged
# checkpoints at 320M (its planned point and best stretch), 470M (its best behind the base) and
# 580M (final), with v31 at 320M and 432M, v30 at 320M and DLS gain 0.3 for pairing. Both
# held-out sets, fitted servo, nominal and +33 ms. Run from anywhere.
set -e
R=/home/pitot/repos/ucb-classes/2026-fa/eecs221/final-project
D=$R/runs/analysis/review-2026-11-26
O=$D/v32_eval
PY="nice -n 10 env OPENBLAS_NUM_THREADS=1 $R/.venv/bin/python $D/robust.py $R $D"
C=dls:g0.3,file:v30_avg10,file:v31_320_avg10,file:v31_432_avg10,file:v32_320_avg10,file:v32_470_avg10,file:v32_580_avg10
run() { $PY $O/$1.csv --bench $D/$2.npz --controllers $C --conditions nominal,cmd1 --servo fitted --workers 5 > $O/$1.log 2>&1; }
run voxel heldout_voxel
run v2 heldout_v2
echo done
