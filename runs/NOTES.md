# Training runs

One line per run: name, what changed vs. the previous run, result.

- **v1** (2026-11-22): baseline. PPO defaults in `so101ik/training.py` (8 envs, n_steps 1024, batch 4096, lr 3e-4, gamma 0.99, ent 0), reward POS_SCALE 0.05 / ACTION_COST 0.05 / SUCCESS_BONUS 1, random-path env (P_MOVING 0.5). 10M steps, CPU, 128 envs. Result: reaches ~3 cm then thrashes (joint steps ~0.09/0.10 rad cap, 20-50 direction flips per 2 s); benchmark 7-19% reached, 0% held; median final error 30-36 mm.
- **v2a** (2026-11-22): *continue* v1 (same "v1" reward) for 40M more steps on GPU, 8x16 envs. Question: does thrashing fade with training alone? Result: (pending)
- **v2b** (2026-11-22): fresh, reward "v2" (5 mm bonus replaced by tanh fine-grained terms, 1 cm / 0.05 rad; action-rate penalty 0.02), 40M steps on GPU, 8x16 envs. Result: (pending)
