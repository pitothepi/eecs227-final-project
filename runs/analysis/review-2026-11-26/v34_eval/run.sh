#!/bin/bash
# v34 (v32 @ 580M + the streak bonus, to 742M) held-out measurement (2026-12-05): its last 10
# checkpoints averaged (= policies/v34.npz), paired with v32 @ 580M (its start), v32 @ 320M (its
# best), v31 @ 640M and DLS gain 0.3. Both held-out sets, fitted servo, nominal and +33 ms.
set -e
R=/home/pitot/repos/ucb-classes/2026-fa/eecs221/final-project
D=$R/runs/analysis/review-2026-11-26
O=$D/v34_eval
PY="nice -n 10 env OPENBLAS_NUM_THREADS=1 $R/.venv/bin/python $D/robust.py $R $D"
C=dls:g0.3,file:v31_640_avg10,file:v32_320_avg10,file:v32_580_avg10,file:v34_742_avg10
run() { $PY $O/$1.csv --bench $D/$2.npz --controllers $C --conditions nominal,cmd1 --servo fitted --workers 5 > $O/$1.log 2>&1; }
run voxel heldout_voxel
run v2 heldout_v2
echo done

