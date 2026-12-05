#!/bin/bash
# Effort and settle-time rerun (2026-12-05): robust.py now also writes t_settle, work_j, tau2,
# sat_frac and work_hold_j. Voxel set, the same policies as run_swing.sh. Run from anywhere.
set -e
R=/home/pitot/repos/ucb-classes/2026-fa/eecs221/final-project
D=$R/runs/analysis/review-2026-11-26
O=$D/voxel_bench
PY="nice -n 10 env OPENBLAS_NUM_THREADS=1 $R/.venv/bin/python $D/robust.py $R $D"
IDEAL=dls:g0.3,file:v21_160_avg10,file:v24_160_avg10,file:v22_const_avg10,file:v22_sw_avg10,file:v26_long_480_avg10
FITTED=dls:g0.3,file:v27_avg10,file:v28_avg10,file:v29_avg10,file:v30_avg10,file:v31_432_avg10,file:v32_432_avg10
run() { $PY $O/$1.csv --bench $D/heldout_voxel.npz --controllers $2 --conditions nominal --servo $3 --workers 5 > $O/$1.log 2>&1; }
run effort_fitted $FITTED fitted
run effort_ideal $IDEAL ideal
echo done
