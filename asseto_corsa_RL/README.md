# Assetto Corsa RL: Monza + BMW Z4 GT3

Train a SAC policy to control steering, throttle and brake in Assetto Corsa. The default task is
`monza` with `bmw_z4_gt3`, matching the working `test_client.ipynb` and `test_gym.ipynb` setup.
The agent now tracks the shipped Assetto Corsa **racing line**, with filtered steering and
speed-dependent steering-rate limits. The original
Indianapolis/Miata task remains available through `--config configs/indy.yml`.
The Python package name remains `acrl_indy` for compatibility.

Training uses the same loop as the working notebook: `env.reset()`, `env.set_actions(action)`,
`env.step(None)`, then `env.close()`. SAC replaces the notebook's hardcoded actions. A new policy
starts with random actions and needs training; a short validation checkpoint cannot drive a full lap.

Success: complete a lap with lateral RMS below 1 m, maximum lateral error below 3 m, and no
out-of-track events. Implementation decisions and measured results are in `docs/SETUP_LOG.md`.
The original design is preserved in `claude.md`; the user-selected Monza/racing-line task supersedes
its Indy/centerline goal. Old saved runs keep their original target when evaluated.

## Use the working notebook environment

From the parent `assetto_corsa_gym` workspace, enter this cloned repository and reuse its `.venv`:

```powershell
cd .\asseto_corsa_RL
..\.venv\Scripts\python.exe -m pip install --no-build-isolation -e . -r requirements.txt
..\.venv\Scripts\python.exe scripts\prepare_assets.py --no-download
..\.venv\Scripts\python.exe -m pytest tests -q
```

Keep Assetto Corsa running on **Monza / BMW Z4 GT3**, with automatic gears and automatic clutch
ON, `sensors_par` enabled, and the vJoy preset loaded. Release controls in any notebook with
`client.close()` or `env.close()`; shut down kernels that still have older code loaded.
Only one process can own the vJoy device. Start/reset from the hotlap spawn with damage, fuel
consumption and tyre wear disabled for repeatable training.

The asset script reuses the Monza grid already downloaded for the notebooks. For another location,
use `--grid-source <tracks-folder-or-pkl>`; omit `--no-download` to fetch a missing grid.
All generated assets stay under `generated/`; the upstream submodule stays unchanged.

Run the live checks and baseline before a long training run:

```powershell
..\.venv\Scripts\python.exe scripts\smoke_client.py
..\.venv\Scripts\python.exe scripts\smoke_gym.py
..\.venv\Scripts\python.exe scripts\smoke_reset.py
..\.venv\Scripts\python.exe scripts\run_baseline.py
..\.venv\Scripts\python.exe -m acrl_indy.train Agent.num_steps=10000 Agent.checkpoint_freq=2000
```

At 25 Hz, 10,000 transitions require at least 6 minutes 40 seconds, plus resets and startup.
The first 2,000 steps collect random actions; subsequent steps update SAC. Early episodes may
stop or leave the track. The default full run is capped at 300,000 steps (at least 3 hours 20 minutes).

Training saves CSV telemetry, TensorBoard logs and checkpoints locally; wandb is disabled.
Ctrl+C releases controls and saves `model/final` with the replay buffer. The step budget is honored
by shortening the final episode. A stall check stops training if progress stays below 500 m
at 100,000 steps; inspect the reward breakdown with `scripts/diagnose.py` before continuing.

```powershell
# Substitute the actual run directory when evaluating or resuming.
..\.venv\Scripts\tensorboard.exe --logdir runs
..\.venv\Scripts\python.exe scripts\eval.py runs/<run>/model/final
..\.venv\Scripts\python.exe -m acrl_indy.train --load_path runs/<run>/model/final Agent.num_steps=50000
```

The resume step count is the total target, not an additional number of steps. Adjust track/car,
reward and controller settings in `configs/monza.yml`. The baseline wheelbase is 2.511 m;
`baseline.steer_ratio=15` is an initial estimate. Verify/tune it through the chicanes before long training.
The steering-sign smoke test prints the sign to use in the selected config.
Final checkpoints include replay; periodic checkpoints include weights and progress metadata.
Resuming a periodic checkpoint first collects fresh replay before updating the networks.

## Continuous training

For hands-off training, run this from `asseto_corsa_RL` while the configured AC session is open:

```powershell
..\.venv\Scripts\python.exe -m acrl_indy.train --continuous --resume-latest
```

This resumes the newest compatible run, preferring a checkpoint with replay memory; if none
exists, it starts a fresh policy. Episodes still end on failure, the time limit or a completed lap,
then reset automatically. There is no total step limit. The 100,000-step stall check warns and
continues in this mode, superseding the design's stop-on-stall rule at the user's request.
Training uses SAC's stochastic actions after the initial random-action warmup, so exploration
continues as the policy optimizes expected reward. More steps give it more experience; improvement
is not guaranteed, and progress/lap completion matter alongside reward.

Full recovery saves rotate between `model/recovery_0` and `model/recovery_1` every 20,000 steps
at the next episode boundary. They include replay, optimizer states and entropy tuning;
`model/final` is saved on Ctrl+C. Interrupted checkpoint writes are excluded from automatic resume.
Older checkpoints remain compatible but do not contain optimizer/entropy state.
The rotating recovery saves bound checkpoint storage; CSV, Parquet and TensorBoard logs keep growing.
Use `train.recovery_interval_steps=5000` to save more frequently. Start a fresh continuous policy
by omitting `--resume-latest`. Continuous mode applies on the next launch of the trainer.

Stop with Ctrl+C, or create the stop file from another terminal in `asseto_corsa_RL`:

```powershell
New-Item -ItemType File -Path .\runs\STOP_TRAINING
```

The trainer checks this before each action, saves and releases controls. Remove that file before
starting again (`Remove-Item -LiteralPath .\runs\STOP_TRAINING`). `--stop-file <path>` selects
a different file. An existing stop file prevents a new run from acquiring the controller.

Open [TensorBoard](http://127.0.0.1:6006/#scalars) for live graphs. If its server is not running:

```powershell
..\.venv\Scripts\python.exe -m tensorboard.main --logdir runs --host 127.0.0.1 --port 6006 --reload_interval 5
```

Continuous mode logs `reward/train` after every episode. Track `racing_line/progress_m`,
`racing_line/lap_completed`, `racing_line/lat_rms` and `racing_line/oot_events` too. Old centerline
runs retain their `centerline/` tags. Each resumed
launch appears as a new run in TensorBoard. At 25 Hz, 100,000 steps take at least 1 hour 6 minutes
40 seconds; 1,000,000 take at least 11 hours 6 minutes 40 seconds, plus resets and other overhead.

For a live training assessment without acquiring game controls, run from another terminal:

```powershell
..\.venv\Scripts\python.exe scripts\analyze_training.py --watch 60
```

It refreshes `runs/<run>/analysis/metrics_snapshot.json`, `training_trends.png` and
`best_episode_line.png` once a minute. The report compares recent episode windows, measures
centerline tracking, flags instant failures whose reset positions already exceed the lateral
limit, and lists recovery checkpoint steps. Omit `--watch 60` for one snapshot. Training episodes
are exploratory and can start at different track positions; use deterministic evaluation after
stopping the trainer to check repeatable policy performance. Ctrl+C in this observer only stops
the observer; Ctrl+C in the training terminal saves and stops the trainer.

## Switching the trained policy to the racing line

The centerline run stopped cleanly at 299,794 steps. It completed 23 exploratory laps, including
9 meeting the original tracking criteria. Preserve that learned actor when changing the target:

```powershell
# Run from asseto_corsa_RL with AC on Monza / BMW Z4 GT3.
..\.venv\Scripts\python.exe -m acrl_indy.train --continuous --warm-start runs\20261007_213914_660844_sac\model\final
```

`--warm-start` transfers only policy weights. It starts a new experiment at step zero, collects
2,000 fresh samples using that actor, then learns with fresh critics, entropy tuning and replay.
The old checkpoint stays intact. The old replay encodes centerline rewards and a different control
mapping, so it cannot serve as racing-line replay. Full resume rejects mismatches; automatic
resume selects only matching reference/reward/steering configurations. Use
`--continuous --resume-latest` for subsequent launches of the new task.

`configs/monza.yml` now selects `reference_line.kind: racing_line` and
`data/monza-racing_line.csv`, copied from upstream's shipped AC reference. Both reward and
the policy's gap/curvature observations use that same line. It is a supplied reference,
not a claim that the path is optimal for every car/setup. Evaluation uses the saved run config;
older checkpoints continue to use the centerline with their original controls.

Steering changes are filtered with an 80 ms time constant and a small deadband. The steering-wheel
rate limit is 450 degrees/second at low speed, gradually decreasing to 180 degrees/second at
120 km/h. Throttle and brake are unfiltered. Actual steering change, normalized rate and changes
in that rate contribute to the reward. Filter state resets each episode, and applied steering
remains in the observations. Baseline/smoke scripts bypass the filter to keep their absolute
controller/probe commands meaningful.

The settings are initial values: smoothing adds delay, so evaluate the chicanes before assuming
it improves lap time. Tune `steering.smoothing_time_s`, `steering.high_speed_rate_deg_s`,
`AssettoCorsa.max_steer_rate`, `reward.w_dsteer`, `reward.w_steer_rate` and `reward.w_steer_jerk`
in the task config. A settings change requires fresh replay via `--warm-start`.

Training uses exploratory SAC actions and can shake more than deterministic evaluation.
After saving/stopping training, assess the new checkpoint with:

```powershell
..\.venv\Scripts\python.exe scripts\eval.py runs\<new-run>\model\final
```

Evaluation now defaults to a **flying lap**: drive an untimed approach, start the timer at the
first forward start/finish crossing, and finish at the next crossing after a full lap. It uses
AC's normalized spline position, since lap counters can stay at zero in hotlap mode. A freshly
updated AC `iLastTime` is preferred; otherwise crossing times are interpolated between telemetry
samples using the plugin clock. At 25 Hz, interpolation is an estimate between samples, not a
guarantee of millisecond accuracy. Invalidated laps are labeled, and failed/incomplete attempts
do not receive a completed lap time.

`eval_flying/metrics.json` stores `lap_time_s` for the timed lap and `wall_time_s` for the whole
attempt including the approach. Timed-lap accuracy excludes the approach. `trace.csv` retains
both phases, and its plot shows only the timed lap. The timeout includes the approach; use
`eval.max_time_s=600` if more time is needed. Training's reference-distance episode limit remains
unchanged. `--timing reference` selects the former reset-based distance test and writes
`eval_reference/`. Existing historical `eval/` results are preserved.

```powershell
..\.venv\Scripts\python.exe scripts\eval.py runs\20261205_000431_237165_sac\model\best_reward
```

After recording a new flying lap, rebuild the presentation with
`python scripts/build_final_presentation.py`. Until then, its timing slide shows a pending
flying-lap measurement and keeps the earlier reset-based accuracy evidence labeled historical.

For a lap-time attempt that permits recovery from on-track racing-line deviations, use:

```powershell
..\.venv\Scripts\python.exe scripts\eval.py runs\20261205_000431_237165_sac\model\best_reward --track-limits-only
```

This disables the 4 m **line-deviation termination for this evaluation only**. It still stops
for AC track-limit violations and the existing failure conditions. Line accuracy remains
measured against the same RMS/max thresholds: a valid timed lap can pass the timing goal while
failing tracking criteria. `timing_success` and `tracking_success` are reported separately;
the original `success` field retains its strict tracking meaning. Results go to
`eval_flying_track_limits/`, keeping strict evaluation results separate. The presentation
builder accepts a completed, valid on-track lap from either profile and labels tracking status.

TensorBoard additionally logs `steering/steer_rate_rms_deg_s`, `steering/steer_rate_max_deg_s`
and `steering/steer_reversals_per_second`; use these alongside racing-line progress and lap
completion. Telemetry stores requested steering, filtered/applied steering, rate limits and
each smoothness reward component. The analysis plots label whichever reference the run used.

To run the former Monza centerline setup, pass a saved old run's `config.yml` through `--config`.
The unchanged Indy task also keeps its centerline target.

## Fresh Windows installation

```powershell
git clone --recurse-submodules https://github.com/shivpatel6246/asseto_corsa_RL.git
cd asseto_corsa_RL
python -m venv .venv  # use Python 3.9
.\.venv\Scripts\python.exe -m pip install pip==24.0 setuptools==65.5.0 wheel==0.38.4 "cython<3"
.\.venv\Scripts\python.exe -m pip install --no-build-isolation -r requirements-windows.txt
# Verified on RTX 4060 Laptop; select a suitable Torch build for other hardware.
.\.venv\Scripts\python.exe -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
.\.venv\Scripts\python.exe -m pip install --no-build-isolation -e .
```

Use this `.venv\Scripts\python.exe` for the commands above on a standalone clone.
The Windows requirements omit unused PyBullet and preserve the notebook-compatible dependencies.
For game installation steps run `scripts/phase1_checklist.py`. Read-only diagnostics are available
in `scripts/audit_env.py`. No game files are changed by the training scripts.

## Layout and behavior

- `third_party/assetto_corsa_gym/`: pinned upstream submodule; unchanged.
- `src/acrl_indy/compat.py`: notebook-proven vJoy acquisition/update checks, release and reacquisition
  between episodes, bounded telemetry waits, and the Monza grid memory fix, applied at runtime.
- `src/acrl_indy/session.py`: check live track, car, automatic gears, control location and sampling
  rate before acquiring vJoy or resetting the car.
- `src/acrl_indy/centerline.py`, `assets.py`: build/check the centerline and asset overlay.
- `src/acrl_indy/reward.py`, `steering.py`: selected-reference reward, steering filtering, rate/jerk
  penalties; stop after one lap or excessive lateral error, retaining upstream safety terminations.
- `src/acrl_indy/train.py`: upstream SAC with local logging, bounded step count and checkpoint/resume.
- `configs/monza.yml`: default task; `configs/indy.yml`: original Indianapolis/Miata task and shared defaults.
- `scripts/`: notebook smoke checks, classical baseline, evaluation, track plots and diagnostics.
- `tests/`: real upstream environment against a fake client; these do not prove real-car lap performance.
- `data/`: generated centerline CSVs. `generated/` and `runs/` are ignored by Git.

For Indianapolis, pass `--config configs/indy.yml` to preparation, smoke tests, baseline, training
and plotting. Re-run preparation when changing tracks because the asset overlay selects one track.
Evaluation defaults to the checkpoint run's saved config and reports the original success metrics.

Measured Windows results are in [docs/RESULTS.md](docs/RESULTS.md): a live baseline lap passed
the success criteria, and a short CUDA SAC run verified learning/checkpoint output. A lap-capable
learned policy still needs training.
