#!/bin/bash
# Voxel-uniform held-out benchmark (2026-12-05). Run from the repo root.
set -e
R=/home/pitot/repos/ucb-classes/2026-fa/eecs221/final-project; D=/home/pitot/repos/ucb-classes/2026-fa/eecs221/final-project/runs/analysis/review-2026-11-26; O=/home/pitot/repos/ucb-classes/2026-fa/eecs221/final-project/runs/analysis/review-2026-11-26/voxel_bench
PY="nice -n 10 env OPENBLAS_NUM_THREADS=1 $R/.venv/bin/python $D/robust.py $R $D"
IDEAL=dls,dls:g0.3,file:v21_160_avg10,file:v23_160_avg10,file:v24_160_avg10,file:v22_160_avg10,file:v22_const_avg10,file:v22_sw_avg10,file:v25_long_480_avg10,file:v26_long_480_avg10
FITTED=dls:g0.3,file:v27_avg10,file:v28_avg10,file:v29_avg10,file:v30_avg10
$PY $O/voxel_ideal.csv --bench $D/heldout_voxel.npz --controllers $IDEAL --conditions nominal --servo ideal --workers 4 > $O/voxel_ideal.log 2>&1
$PY $O/voxel_fitted.csv --bench $D/heldout_voxel.npz --controllers $FITTED --conditions nominal --servo fitted --workers 4 > $O/voxel_fitted.log 2>&1
$PY $O/v2_ideal_extra.csv --bench $D/heldout_v2.npz --controllers file:v21_160_avg10,file:v23_160_avg10,file:v22_const_avg10 --conditions nominal --servo ideal --workers 4 > $O/v2_ideal_extra.log 2>&1
