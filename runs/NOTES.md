# Training runs

One line per run: name, what changed vs. the previous run, result.

- **v1** (2026-11-22): baseline. PPO defaults in `so101ik/training.py` (8 envs, n_steps 1024, batch 4096, lr 3e-4, gamma 0.99, ent 0), reward POS_SCALE 0.05 / ACTION_COST 0.05 / SUCCESS_BONUS 1, random-path env (P_MOVING 0.5). 10M steps. Result: (pending)
