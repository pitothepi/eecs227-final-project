#!/bin/bash
# v35 (voxel + streak bonus + 5x action-rate penalty) and v36_sw (voxel, switch option off to
# 250M then on) held-out measurement (2026-12-06): avg10 at 320M and at 640M, paired with v32 @
# 320M (its best), v31 at the same steps and DLS gain 0.3. Both held-out sets, fitted servo,
# nominal and +33 ms. v36 @ 250M (before the option) is left out: 0% held on both training evals.
set -e
R=/home/pitot/repos/ucb-classes/2026-fa/eecs221/final-project
D=$R/runs/analysis/review-2026-11-26
O=$D/v35_v36_eval
PY="nice -n 10 env OPENBLAS_NUM_THREADS=1 $R/.venv/bin/python $D/robust.py $R $D"
C=dls:g0.3,file:v31_320_avg10,file:v31_640_avg10,file:v32_320_avg10,file:v35_320_avg10,file:v35_640_avg10,file:v36sw_320_avg10,file:v36sw_640_avg10
run() { $PY $O/$1.csv --bench $D/$2.npz --controllers $C --conditions nominal,cmd1 --servo fitted --workers 8 > $O/$1.log 2>&1; }
run voxel heldout_voxel
run v2 heldout_v2
echo done
