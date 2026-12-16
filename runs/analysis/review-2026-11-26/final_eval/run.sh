#!/bin/bash
# The final sim evaluation (2026-12-16), after the roll error fix in Kinematics.pose_error: naive
# IK, DLS gain 0.3 and the deployed policies (policies/*.npz), on both held-out sets, from home and
# from random starts, at speeds 1.0 and 0.3, fitted servo, nominal and +33 ms of command delay.
# Tables: summary.py, which writes docs/sim-results.md. Takes about 6 minutes.
set -e
O=$(cd "$(dirname "$0")" && pwd); D=$(dirname "$O"); R=$(cd "$D/../../.." && pwd)

# robust.py loads policies from <scratch>/ckpts: give it the deployed files.
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir "$T/ckpts"; cp "$R"/policies/{v31,v35,v36_sw}.npz "$T/ckpts/"; cp "$D/basecol.py" "$T/"

for bench in heldout_voxel heldout_v2; do for start in random home; do for speed in 1.0 0.3; do
  name=${bench}_${start}_s${speed}
  nice -n 10 env OPENBLAS_NUM_THREADS=1 "$R/.venv/bin/python" "$D/robust.py" "$R" "$T" "$T/$name.csv" \
    --bench "$D/$bench.npz" --controllers naive,dls:g0.3,file:v31,file:v35,file:v36_sw \
    --conditions nominal,cmd1 --servo fitted --workers 8 --start $start --speed $speed > "$T/$name.log" 2>&1 \
    || { tail "$T/$name.log"; exit 1; }
  gzip -9 -c "$T/$name.csv" > "$O/$name.csv.gz"; echo "$name done"
done; done; done
