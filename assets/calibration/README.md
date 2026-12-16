# Real-arm calibrations

Copies of the follower arm's LeRobot calibration, one per calibration, named by date. The live
file is `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_awesome_follower_arm.json`
(outside the repo); these copies are kept so an old calibration can be recovered.

| File | Notes |
|---|---|
| `so101_calib_2026-11-01.json` | Original calibration. All real-arm data up to 2026-11-29 was recorded with it (`results/step_real*.csv`, `results/trace_real_*`). |
| `so101_calib_2026-11-30.json` | Recalibration. Sim mirror (`apps/check_calibration.py`) checked; `so101ik/real_mapping.json` unchanged. |
| `so101_calib_2026-12-07.json` | Second recalibration, live on both Windows and WSL as of 2026-12-15. The real-arm pair evaluation (`apps/eval_pairs.py`) uses this one. |

How the code uses it: `so101ik/arm.py` takes each joint's zero as the middle of its
`range_min`..`range_max`, so a calibration that swings a joint less far moves that joint's zero.
The `homing_offset`s are stored in the servos themselves, so raw tick values from different
calibrations can't be compared directly.

To go back to an old calibration, the servos' homing offsets must be restored too, not just the
file: our `--calib` flag only reads the ranges. Copy the old file over the live one, then run
`lerobot-calibrate` with the same `--robot.id`. When it says the motors don't match the file,
press ENTER to write the file's calibration to them (not checked yet).
