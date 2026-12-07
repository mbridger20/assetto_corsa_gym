# Windows integration results: Monza / BMW Z4 GT3

Measured in the running Assetto Corsa session on 2026-10-07. Configuration and commands are in
the README; setup details and versions are in SETUP_LOG.md.

## Classical baseline

`python scripts/run_baseline.py` completed a live full lap with the default Monza configuration:

| Metric | Measured | Required |
| --- | ---: | ---: |
| Lap completed | yes, 5,786.6 m centerline progress | yes |
| Lateral RMS | 0.253 m | below 1.0 m |
| Maximum lateral error | 2.745 m | below 3.0 m |
| Out-of-track events | 0 | 0 |
| Mean speed | 57.7 km/h | reported |
| Wall time | 361.45 s | reported |

Overall: **PASS**. This is the pure-pursuit/PI controller, not the learned SAC policy.
Artifacts are in `runs/baseline_20261007_203629/`: `trace.csv`, `metrics.json`, and
`lateral_speed_vs_progress.png`. The generated track plot is `runs/track_monza.png`.

## SAC integration validation

Ran the actual training entry against the game with CUDA on the RTX 4060 Laptop:

```powershell
..\.venv\Scripts\python.exe -m acrl_indy.train Agent.num_steps=128 Agent.start_steps=32 Agent.batch_size=16 Agent.memory_size=1000 Agent.checkpoint_freq=64 AssettoCorsa.max_episode_py_time=3
```

- Exactly 128 transitions across two episodes (75 + 53 steps), including 96 SAC update attempts
  after the 32-step random-action warmup.
- Observations: 125 values. Actions: three values for steering, throttle and brake.
- Both policy and Q losses were finite; nine loss samples were logged in TensorBoard.
- Saved checkpoints at 64 and 128 steps, plus final policy, Q networks, replay and progress metadata.
- vJoy was free after cleanup, confirming release across episodes and at exit.
- Best episode progress: 1.94 m; no lap completed. These random/early learned actions verify
  training and checkpoint plumbing, not successful driving. The policy needs a longer training run.

Artifacts: `runs/20261007_204307_614662_sac/`, with the final checkpoint in `model/final`.
No multi-hour SAC training run was started. A real learned-policy lap and its metrics remain
to be measured after training; use `scripts/eval.py` to make that comparison.

## Verification

- All three live notebook-derived smoke checks passed: telemetry, controls/steering, termination/reset.
- Offline regression tests cover the real upstream environment with a fake client, SAC updates,
  a baseline lap, exact training budgets, checkpoint/resume with and without replay, and vJoy failures.
- Python dependencies pass `pip check`; the upstream submodule has no modifications.
