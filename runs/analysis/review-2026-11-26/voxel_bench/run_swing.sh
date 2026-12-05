#!/bin/bash
# Hand-swing rerun (2026-12-05): robust.py now writes flips_tick, swing_mm, swing_deg. Re-scores
# the policies worth comparing on the voxel set (held % is deterministic, so it matches run.sh),
# plus v31/v32 at 432M on both sets. Run from anywhere.
set -e
R=/home/pitot/repos/ucb-classes/2026-fa/eecs221/final-project
D=$R/runs/analysis/review-2026-11-26
O=$D/voxel_bench
PY="nice -n 10 env OPENBLAS_NUM_THREADS=1 $R/.venv/bin/python $D/robust.py $R $D"
V31V32=file:v31_432_avg10,file:v32_432_avg10
IDEAL=dls:g0.3,file:v21_160_avg10,file:v24_160_avg10,file:v22_const_avg10,file:v22_sw_avg10,file:v26_long_480_avg10
FITTED=dls:g0.3,file:v27_avg10,file:v28_avg10,file:v29_avg10,file:v30_avg10
run() { $PY $O/$1.csv --bench $D/$2 --controllers $3 --conditions nominal --servo $4 --workers 5 > $O/$1.log 2>&1; }
run voxel_fitted_v31v32 heldout_voxel.npz $V31V32 fitted
run v2_fitted_v31v32 heldout_v2.npz $V31V32 fitted
run swing_fitted heldout_voxel.npz $FITTED fitted
run swing_ideal heldout_voxel.npz $IDEAL ideal
echo done
