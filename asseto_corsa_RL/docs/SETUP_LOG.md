# Setup log

Every setup decision, version, workaround and deviation (CLAUDE.md rule 6). Append; don't rewrite history.

## 2026-10-07: repo scaffold (written on macOS, not yet run on the Windows/AC machine)

### Upstream
- `third_party/assetto_corsa_gym` is a submodule pinned at `ef0fa502bdd257fc2affad9361c02b3dbdfe1632` (2025-08-02). Not edited in place. No `/patches` needed so far.
- Upstream code was read before writing ours. Findings that shaped the design:
  - The env accepts `ac_configs_path` (`AssettoCorsaEnv/assettoCorsa.py:make_ac_env`). We point it at `generated/AssettoCorsaConfigs`, an overlay whose `tracks/config.yaml` sets `ref_lap_file` to our centerline. That swaps the reference line without editing upstream.
  - The reference line is loaded by `ReferenceLap(ref_lap_file)`. It reads columns `pos_x,pos_y`, and the last point must precede the first (no duplicated closing point). It drives:
    - `state["gap"]`: signed distance to the line, via `gap_cpu.get_gap`
    - the reward term `use_reference_line_in_reward`: `r = speed * (1 - |gap| / 12) / 300`
    - the curvature look-ahead in the observation, indexed by `LapDist = NormalizedSplinePosition * TrackLength`

    With our overlay, upstream's `gap` therefore measures distance to the centerline.
  - The agent loop (`algorithm/discor/discor/agent.py`) calls `env.set_actions(a)`, then `env.step(None)`. It calls `env.close()` at the end of every episode and uses the returned stats dict. It reads `env._max_episode_steps` and `env.states`. Our wrapper forwards all of these, and writes its reward into `env.state` and `env.states[-1]` so upstream's parquet logs, `summary.csv` and best-reward checkpoint see it.
  - The upstream frame is `world_position_x = AC z`, `world_position_y = AC x` (`sensors_par/structures.py`), and `yaw = -physics.heading`. Because of this we don't assume any steering sign: `scripts/smoke_gym.py` measures it.
  - Actions are 3-D `[steer, pedal, brake]` in [-1, 1]; pedal and brake use -1 = released. `use_relative_actions: True` makes them deltas scaled by a per-step rate limit (`max_steer_rate` deg/s for steering).
  - Resets go through CSP: the plugin calls `ac.ext_resetCar()` (`sensors_par.py`).
  - The plugin folder is **`sensors_par`**. INSTALL.md also writes `sensor_par`, but AC loads `apps/python/<name>/<name>.py` and the file is `sensors_par.py`, so the destination must be `apps/python/sensors_par`.
  - The plugin config (`sensors_par/config.py`) has `sampling_freq = 50`, which must equal the AC FPS cap and is asserted when vJoy runs on the client. It also has `ego_sampling_freq = 25`.
  - Upstream `train.py` asserts CUDA. Ours (`acrl_indy.train`) allows CPU.
  - Upstream `requirements.txt` omits `scipy`, which `reference_lap.py` and `track.py` import. It is added in our `requirements.txt`.
- Upstream ships `indianapolis_sp.csv` (bounds plus racing line, 2611 rows), `indianapolis_sp-racing_line.csv`, and `cars/ks_mazda_miata/{steer_map,brake_map}.csv`. Steer map: steer = ±1 corresponds to ±302.4° of steering wheel.
- The occupancy grid `indianapolis_sp_0.1m.pkl` is gitignored upstream. It is downloaded by `scripts/prepare_assets.py` from HF `dasgringuen/assettoCorsaGym` (116,704,469 bytes; the URL was verified to resolve) into the upstream tracks folder. That folder ignores `*.pkl`, so the submodule stays clean.
- `indianapolis_sp` here is the **oval**, a rounded rectangle about 4.07 km long, not a road course (see `runs/track_indianapolis_sp.png`).

### Centerline (Phase 3)
- Method: both bounds are resampled to 0.5 m arc length. Each left sample is paired with the nearest right sample within ±40 m of its arc-length-proportional partner, and the midpoints are taken. The result is smoothed with a Gaussian (σ = 3 m), closed, resampled to 1 m, and rotated so point 0 is at the start of upstream's racing line, running in its direction.
- **Deviation from CLAUDE.md wording:** CLAUDE.md says to resample both bounds to equal arc length and take midpoints. Pure arc-length pairing drifts through corners because the inside bound is shorter (here 4020.6 m vs 4114.0 m), so the nearest-neighbour refinement was added.
- Result: 4067 points, 4067.1 m (AC spline `TrackLength` 4066.0 m).
  - 100% of points are inside the bound quads.
  - Minimum margin to a bound is 6.12 m.
  - Maximum off-center is 0.035 m.
  - It differs from naive row-wise midpoints by at most 0.04 m.

### Choices
- **RL algorithm:** upstream SAC (`discor.algorithm.SAC` + `discor.agent.Agent`) with our env wrapper, as CLAUDE.md prefers.
  - Tradeoff: it's tied to upstream's old `gym==0.21` API and logging. In exchange we keep upstream's tested real-time loop (actions are applied before the gradient update, then it waits for the next sim tick).
- **Baseline actions:** `use_relative_actions: False` (absolute), so pure-pursuit outputs map 1:1 to vJoy. RL keeps upstream's default `True`.
- **Baseline speed:** a constant 100 km/h target, plus a corner cap `v <= sqrt(7 m/s² / curvature)` (about 150 km/h on these corners, so it rarely binds on the oval).
- **Reward:** `1.0 * progress_m - 0.1 * lat² - 1.0 * Δsteer²`, terminate if |lat| > 4 m. Upstream's out-of-track and low-speed terminations stay on. `termination_penalty` is 0.
- `Agent.memory_size` lowered from 8M to 1M (8M would need about 8 GB RAM).
- **Lap completed** = forward progress ≥ one centerline length from the spawn. AC's `LapCount` isn't used, because the hotlap spawn starts before the line.

### Must verify on the Windows machine
- [ ] `baseline.steer_sign`: run `scripts/smoke_gym.py` and copy the printed value into `configs/indy.yml`.
- [ ] `baseline.steer_ratio` (15) and `wheelbase_m` (2.265) for `ks_mazda_miata`. They are reasonable guesses because AC car data is encrypted. If the baseline cuts or overshoots corners, tune `steer_ratio`.
- [ ] Hotlap spawn: the car should be stationary, aligned with the track, before the start line, and `send_reset_at_start` should return it there.
- [ ] Actual packet rate is about 25 Hz (`scripts/smoke_client.py`).

### Offline verification done (macOS, Python 3.9.25, gym 0.21.0, torch 2.8.0 CPU)
- The upstream requirements install cleanly with CLAUDE.md's recipe: `setuptools==65.5.0`, `"cython<3"`, `"wheel<0.40.0"`, `pip==24.0`, then `pip install -r requirements.txt`.
- `tests/test_pipeline.py` passes (8 tests) against upstream's real `AssettoCorsaEnv`, with `tests/fake_client.py` standing in for AC (a kinematic car on the real centerline, with the real occupancy grid). The tests cover:
  - the centerline being used as the reference line
  - steer-sign detection
  - the reset smoke test
  - a baseline lap: PASS, lateral RMS 0.03 m, at 99 km/h
  - the wrong steer sign failing
  - the lateral-error termination
  - the upstream SAC agent running two episodes and saving

  This proves the plumbing, not the real-car behaviour.

---

<!-- Phase 0 audit output is appended below by: python scripts/audit_env.py --log -->

## 2026-10-07: Windows integration with the working notebook setup

- User selected **Monza / BMW Z4 GT3** as the default task. `configs/monza.yml` now overrides
  the original Indy/Miata settings; `--config configs/indy.yml` retains the original task.
  The package name remains `acrl_indy`. This user choice supersedes the Indy-specific scope in `claude.md`.
- Cloned recursively into `C:\Users\maddo\assetto_corsa_gym\asseto_corsa_RL` and installed the
  project editable into the parent workspace's working `.venv`; no new environment was needed.
- Environment: Windows 10 build 26200; Python 3.9.25; Torch 2.0.1+cu118; RTX 4060 Laptop;
  NVIDIA driver 610.47; NumPy 1.23.3; Gym 0.21.0; matplotlib 3.5.3 with matplotlib-inline 0.1.6.
  Added pytest 8.4.2. `pip check` passes. `requirements-windows.txt` records the compatible
  notebook dependencies and omits unused PyBullet; install Torch separately as documented.
- Reused the previously downloaded Monza grid from the parent workspace and copied it into
  `generated/AssettoCorsaConfigs/tracks`. Downloads and all overlays now stay outside the submodule.
  `--grid-source` supports other existing notebook asset locations. The upstream submodule is clean.
- Monza centerline: 5,786 points, 5,785.987 m; AC spline length 5,758.661 m. All points are inside
  the bounds; minimum margin 3.905 m; maximum bound-distance asymmetry / 2 is 1.021 m.
  The generated reference CSV is committed as project data; `runs/track_monza.png` plots the check.
- Added project-side runtime subclasses in `compat.py`, keeping upstream files unchanged:
  checked vJoy acquisition and updates, correct handling of the void RelinquishVJD API,
  release on close and reacquisition for the next episode, 10-second telemetry deadlines,
  and grid loading without allocating the unused multi-gigabyte coordinate mesh.
- Added read-only checks before live scripts/training acquire controls: track, car, automatic
  gears, plugin/client control location and 25 Hz sampling must match.
- The training loop still follows the notebook's reset / set_actions / step(None) sequence.
  It now honors the exact step budget, ends after one completed lap, keeps reward totals consistent,
  uses stable integer `done` telemetry for Parquet, and closes resources even on errors.
  Time-limit transitions flush the legacy n-step replay queue while its horizon mask keeps bootstrapping.
- Checkpoints now retain total steps/episode metadata, including after replay capacity is reached.
  Resuming a weights-only checkpoint warms fresh replay before attempting gradient updates.
  Final checkpoints save replay by default; wandb remains off, with local CSV and TensorBoard logs.
- Live Phase 2 checks passed against the existing game session:
  - `smoke_client.py`: 250 packets in 10 s, exactly 25 Hz, matching Monza/BMW and automatic gears ON.
  - `smoke_gym.py`: the old 20% throttle probe did not launch the BMW. At the new configurable
    50% throttle, the car moved 46.7 m in 5 s at 74.3 km/h; actual game throttle confirmed 50%.
    +0.1 steering changed heading by -18.4 degrees: **baseline.steer_sign = -1**.
  - `smoke_reset.py`: lateral termination at -4.3 m after 4.2 s; reset returned within 1.4 m
    of the sampled spawn at 0.1 km/h, confirming CSP reset and joystick reacquisition.
- Offline verification: 15 tests pass against the real upstream environment and a fake client,
  including a full Monza baseline lap, a wrong-sign failure, reward/termination, real SAC updates,
  checkpoint saving, exact 93-step training, resume to 115 total steps, and weights-only resume.
  These tests validate integration; they do not establish a trained real-game lap result.
- Baseline wheelbase set to 2.511 m. Steering ratio 15 remains an initial estimate; the baseline
  is checked on the live car before long training. No multi-hour training run has been started.
- Live classical baseline completed a full lap: 5,786.6 m progress, lateral RMS 0.253 m,
  maximum 2.745 m, zero out-of-track events, mean speed 57.7 km/h, wall time 361.45 s. PASS.
- A short live CUDA SAC run completed exactly 128 transitions across two episodes, with finite
  policy/Q losses, checkpoints at 64/128 steps and final replay/model metadata. vJoy was free
  afterward. This validates training integration, not a learned lap; see `docs/RESULTS.md`.

## Continuous policy training requested by the user

- Added `--continuous --resume-latest`: ignore the total step budget, reset between episodes,
  and automatically resume the newest compatible run, preferring complete saves with replay.
  Explicit continuous training supersedes the original design's stop-on-stall rule: warn and
  continue. Finite training retains its step cap and stall stop. No active training process was restarted.
- Continuous mode uses SAC's existing stochastic exploration, logs rewards every episode,
  and flushes the writer for live TensorBoard graphs. Reward and control mapping are unchanged.
- Every 20,000 steps at the next episode boundary, rotate two complete recovery checkpoints.
  Replay, optimizer moments, entropy tuning and learning counters are saved. Older weights/replay
  checkpoints remain loadable; they lack optimizer state. Checkpoints with an `INCOMPLETE` marker
  are excluded from resume, and metadata is committed with an atomic file replacement.
- Ctrl+C and `runs/STOP_TRAINING` stop before another action, save final state and release controls.
  Existing stop files prevent startup; remove the file to start again. Pending n-step returns are
  discarded on resume to avoid joining different episodes across a game reset.
- Offline tests exercise continuous training beyond its step cap and stall threshold, both rotating
  recovery slots, partial-write exclusion, configuration compatibility, mid-episode file stopping,
  replay retention and optimizer/entropy resume. A failed load never saves a new random policy
  that could be mistaken for the latest trained checkpoint. This does not establish a learned live-game lap.

## Live training analysis, 2026-10-07 23:23 local time

- Confirmed the continuous trainer is active and resumed the previous 10,000-step run.
  Snapshot: 145,664 total actions; 588 completed episodes in this launch; no full lap.
- Latest 50 episodes versus the preceding 50: mean progress 519 m versus 386 m, median
  160 m versus 81 m, mean reward 413 versus 297, weighted lateral RMS 1.47 m versus 1.52 m.
  Driving distance/reward are improving; centerline precision is still below the 1 m target.
- Best episode covers 3,610 m (62.4% of a centerline lap), RMS error 1.24 m, and 59.1% of
  samples within 1 m; it ends at 4.08 m lateral error. The target is the geometric centerline,
  not the game's ideal racing line. Reset positions vary, so these exploratory training windows
  do not substitute for deterministic evaluation from a common start.
- All six instant failures in the last 50 episodes started outside the 4 m lateral limit
  (4.02-4.53 m magnitude). Reset placement is wasting episodes and warrants a separate fix;
  this analysis does not change resets, rewards, controls or the active process.
- Added `scripts/analyze_training.py`: generates standalone trend/trajectory plots and a JSON
  report, with optional `--watch 60` refreshes. It reads completed logs without touching the game.
  Verified actual snapshot output and checkpoint metadata; latest full recovery is step 130,714.

## 2026-10-08: User-selected racing line and smoother steering

- The previous continuous run saved cleanly at 01:08 local time: 299,794 steps, 701 episodes
  including the earlier run, final policy/replay/optimizers. Its CSV contains 23 completed laps,
  9 satisfying the original centerline criteria. Original checkpoints/logs are preserved.
- Monza now defaults to the upstream supplied AC racing reference, copied to
  `data/monza-racing_line.csv` (3,750 points, 5,754.837 m). All points are inside the track ribbon;
  minimum bound margin is 0.392 m. This is the shipped reference, not a car-specific optimal path.
  The new user request supersedes the centerline target in the original design.
- A per-instance environment subclass selects the reference before upstream builds gap/curvature
  observations. The wrapper uses the same path for progress, lateral reward and lap completion.
  Old saved configs default to centerline and unfiltered original steering on evaluation;
  selecting a saved reference never changes another environment's shared overlay.
- Latest interrupted telemetry had roughly 12.2 steering-command reversals/second; RMS step
  change 0.0329 normalized units, 95th-percentile absolute change 0.0699. Original steering-change
  reward was only -1.27 over that 48 s trace, much smaller than its ~1,400 progress return.
- Added steering-only 80 ms exponential rate filtering, deadband 3% of one steering step,
  low-speed limit 450 wheel-deg/s and a limit tapering to 180 wheel-deg/s by 120 km/h. Pedals
  retain their original response. Filter state resets per episode and does not accumulate at lock.
  Baseline/smoke absolute controls bypass it. These are initial tunable values, with a delay tradeoff.
- Raised `w_dsteer` to 10; added normalized rate weight 0.05 and normalized rate-change weight
  0.10. Log actual wheel-rate RMS/max/reversals to TensorBoard and CSV, and steering requests,
  filtered controls, rate limits and reward components to telemetry. New accuracy tags use
  `racing_line/`; legacy runs retain `centerline/`. Analysis and rollout plots use the selected line.
- `--warm-start <checkpoint>` transfers only the actor, uses it to fill fresh replay for 2,000
  samples, then starts new-task learning with fresh critics/optimizers/entropy tuning. New
  experiment counters start at zero. Full replay resume is blocked across target/reward/control
  changes; warm-start collection metadata survives checkpoint/resume. Existing saved actor loading
  was checked separately without acquiring game controls.
- Verification: 24 offline tests pass, including a full fake-client racing-line baseline lap,
  reference-aware observations/reward/logging, filtering through both step APIs, high-speed
  caps in relative and absolute modes, lock/reset behavior, actor-only transfer and fresh replay
  collection, and rejection of full legacy replay under the new task. Loading the actual saved
  299,794-step actor into the current 125-observation/3-action SAC architecture also passed.
  No new live racing-line training/evaluation was launched; the rate limits still need live tuning.

## 2026-12-07: Start/finish-to-start/finish evaluation timing

- User requested a flying-lap time instead of timing from the initial reset. Evaluation now
  drives an untimed approach, starts timing at the first forward normalized-spline wrap at
  start/finish, and finishes at the next forward crossing after a full lap. Lap counters stayed
  zero in recorded AC hotlap telemetry, so the timer does not depend on those counters.
- Crossing timestamps are interpolated between AC plugin samples. A newly changed positive
  `iLastTime` on the finish sample is preferred; stale/delayed out-lap times are ignored.
  Otherwise the reported source is interpolated plugin-clock timing, with 25 Hz sampling
  limitations. Line jitter, reverse crossings, teleports and clock resets cannot create the
  tested false-completion cases. AC-invalidated timed laps are labeled.
- Flying evaluation temporarily disables reference-distance completion only for that rollout;
  training retains its original completion behavior. Approach samples are retained but excluded
  from scored accuracy and plots. Incomplete attempts have no `lap_time_s`. Total attempt
  duration remains `wall_time_s`. The max evaluation budget includes the approach.
- New results go to `model/<checkpoint>/eval_flying/`; historical `eval/` files remain intact.
  `--timing reference` supports the old distance-based test in `eval_reference/`. Evaluation
  options now parse correctly after the checkpoint positional argument.
- Preserved the original presentation PDFs/PPTX as `Historical_Reset_Based_*`. The current
  slide 8 marks flying timing pending while retaining labeled historical tracking evidence;
  rebuilding after a completed `eval_flying` attempt automatically uses the new time and stats.
- Validation: all 38 offline tests pass, including start/finish interpolation with zero lap
  counters, stale native lap times, reverse/jitter/teleport/clock-reset cases, out-lap exclusion,
  failure/timeout handling, CLI output and historical-file preservation, and a full flying lap
  through the real wrapper with the fake car. Replaying historical live telemetry yields one
  start crossing and no completed flying time, correctly refusing to relabel its reset-based
  result. No new live flying-lap measurement has been recorded by this change.

## 2026-12-07: Separate lap-time completion from strict tracking evaluation

- Inspected four real flying-lap attempts. Two stopped off-track on the approach; the latest
  two reached approximately 2,172 m of the timed lap before the wrapper's 4 m reference-error
  guard stopped them. The latest ended at 4.022 m lateral error, 80.7 km/h, zero tyres out,
  no off-track flag, and one correctly detected starting crossing. No timer error was reported.
- Added opt-in `--track-limits-only` for flying evaluation: disable only the reference-deviation
  stopping guard and enforce AC track limits. Model weights and training rules are not changed.
  RMS/max-error goals are still measured; valid timing and strict tracking have distinct status
  fields. The original `success` field continues to mean the strict tracking criteria were met.
  Invalid or off-track laps cannot pass the timing goal. A physical failure can still prevent
  completion; the mode is not a policy improvement or a guarantee of a successful lap.
- Results are isolated in `eval_flying_track_limits/`. The presentation can use a valid completed
  result from either profile and explicitly reports whether tracking criteria were satisfied.
- Five focused evaluation regression checks passed, covering strict/default profile preservation,
  valid timing with failed tracking, rejection of AC-invalid and off-track laps, and real-wrapper
  off-track termination with the reference-deviation guard disabled. No new live result was
  generated automatically while the user was attempting evaluations.
