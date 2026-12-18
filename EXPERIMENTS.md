# Experiment log

Newest entries at the top. Each entry: date, who, commit, what was run, result, decision.

---

## 2026-12-06 · Arsh · four training-setup fixes before the grid (supersedes the 12-05 freeze)

**Why.** A review of `train.py` found four problems that would make the grid measure "who trained more" and a weak
PFSP rather than "do exploiters help". The 12-05 freeze decision is withdrawn; the grid runs on this setup.

**Changes** (`train.py`, `algos/pfsp.py`; tests added):
1. **Evader PFSP was backwards.** `_record_match` stored the pursuers' win rate for both pools, so the evader's PFSP favored
   pursuers it already beat. It now stores the learner's win rate (`1 − pursuer win` when the evader learns).
2. **The pool was short and half duplicates.** Both sides were saved every rollout into a FIFO of 32 (last ~1.6M steps at
   W = 128), and the side that hadn't just learned was saved again unchanged. In `scripted25/pfsp_p3_s0`, 128 of 159
   evader snapshots were played exactly once, so priorities stayed ~0.5 and sampling was ~uniform over recent copies.
   Now each pool gets one snapshot per update of *its own* role, and `CheckpointPool.offer` thins it (drop every other
   snapshot, double the stride) so it spans the whole run evenly with ≤ `pool_cap` entries. Manifest: `pools`.
3. **League exploiters were discarded.** Each exploiter (1M steps at 20M) was reset and never added to a pool; the main
   pursuer played each one ~10 times, mostly half-trained. Now an exploiter retires into the main pursuer's evader pool
   (protected from thinning, starting at its last measured win rate) before the reset, so PFSP keeps drawing past
   exploiters, weighted toward the ones the pursuer still loses to. At 20M: 3 retired + the live one.
4. **Unequal pursuer practice.** The pursuer learned in 100% (SP) / 50% (PFSP) / 40% (league) of env steps, and the scripted
   mix scaled with it. New `pursuer_share` (default 0.5, `--pursuer-share`): every method spends that share of the budget on
   pursuer-learning rollouts. League takes its 20% exploiter budget from the main evader (50 / 30 / 20). Self-play now
   alternates which side learns; `--selfplay-both` restores the old both-sides-every-rollout self-play.
   Manifest: `steps_pursuer_learning`, `steps_evader_learning`.

**Check.** 2M-step runs (W = 128, scripted 0.25) of each method: pursuer share 0.51 / 0.51 / 0.49, league evader
0.31 + exploiter 0.20, PFSP pools 21 distinct snapshots each, league pool 13 snapshots + 3 retired exploiters.
Not yet checked: whether self-play still learns to track with half the pursuer updates (SP s1/s2 did on 11-27 with
`--selfplay-both` behavior). Run a 3-seed smoke of all three methods at 20M before the 5-seed grid.

---

## 2026-12-05 · Arsh · exploitability curve separates teams; league exploiter share 0.25 doesn't fix league

**Changes** (uncommitted on top of the sbatch commit):
- `train(..., exploiter_opponent_prob=0.25)` / `--exploiter-opponent-prob`: chance that a league main-pursuer learning
  rollout is against the exploiter (was a hard-coded 0.5). Recorded in `hparams`.
- Exploitability: the fresh exploiter (still 10% of the budget, 2M at 20M) is now scored with mean actions over
  **256 episodes** (was 16) at **16 evenly spaced points** of its training. `eval/000000002.json` keeps the old fields and adds
  `curve`, `exploiter_win_rate`, `steps_to_exploit` (first point with exploiter win ≥ 0.5) and `exploiter_win_auc`
  (mean exploiter win over the 16 points). New `scripts/exploitability.py` runs the same measurement on saved runs.

**1. New measurement on the 11-27 scripted25 checkpoints** (exploiter 2M, W = 128, 125k between points):

| Team | tracks unfamiliar evaders (11-27 entry) | final exploiter win | steps to exploit | AUC |
|---|---|---|---|---|
| SP s0 | no | 1.00 | 250k | 0.94 |
| SP s1 | yes | 1.00 | 750k | **0.68** |
| SP s2 | yes | 1.00 | 375k | 0.81 |
| PFSP s0 | yes | 1.00 | 750k | **0.70** |
| PFSP s1 | no | 1.00 | 250k | 0.94 |
| PFSP s2 | yes | 1.00 | 500k | **0.76** |
| L s0 | no | 1.00 | 250k | 0.94 |
| L s1 | no | 1.00 | 375k | 0.88 |
| L s2 | no | 1.00 | 250k | 0.94 |

- **The final win rate is saturated for every team, but the curve isn't.** The 4 teams that learned to track hold out 2–6×
  longer (AUC 0.68–0.81) than the 5 that didn't (0.88–0.94). At the first point (125k) the exploiter still loses every game by crashing.
- So report AUC and steps-to-exploit, not the final win rate. 0.94 is the floor-level value: exploited from the 2nd point on.

**2. League with `exploiter_opponent_prob` 0.25**, P = 3, 20M, W = 128, scripted 0.25, seeds 0–2.
Runs `results/league_opp25/2026-12-06_01-05-5*_league_p3_s*`, ~1,210 s each, 3 in parallel.

| seed | vs `idle` win / tracked (16 ep) | vs `flee` | exploiter AUC | steps to exploit |
|---|---|---|---|---|
| 0 | 0.00 / 0.05 | 0.13 / 0.00 | 0.83 | 375k |
| 1 | 0.00 / 0.06 | 0.00 / 0.01 | 0.94 | 250k |
| 2 | 0.00 / 0.21 | 0.13 / 0.03 | 0.92 | 250k |

Rollout counts per run: exploiter phase 79, main evader learning 156, main pursuer learning 157 (of which 37–41 vs the exploiter).

**Findings.**
- **Halving the exploiter share didn't give league the tracking skill:** 0 of 3 seeds beat `idle` (0 of 6 across both settings, vs 4 of 6 for SP + PFSP).
- The share of exploiter opponents is now small (~25% of 157 pursuer rollouts), so it's unlikely to be the whole story. What's left
  that differs from PFSP: the main pursuer learns in 40% of rollouts instead of 50% (20% of the budget goes to the exploiter), and
  its PFSP pool draws compete with exploiter-phase interleaving. With 3 seeds, 0/3 vs 2/3 is also within noise (Fisher p ≈ 0.4).
- Held-out evals used 16 episodes here. Default is now 256 (`eval_episodes`, `--eval-episodes`), like exploitability.

**Decision.** Freeze the setup and run the grid (`cluster/train.sbatch` defaults: 3 methods x P = 3 x 5 seeds, 20M, W = 128,
scripted 0.25, `exploiter_opponent_prob` 0.25, exploitability on). League's lower pursuer-learning share (40% of rollouts vs
50% for PFSP) is reported as part of the method. Skipped diagnostic: league with `exploiter_opponent_prob` 0, which would
separate "exploiter opponents hurt" from "fewer pursuer updates".

---

## 2026-12-03 · Arsh · training throughput: Crazyflow is ~2.7x slower than point-mass on laptop CPU

**Setup.** New `scripts/bench_train.py` (commit after db202b6): one self-play iteration as in `train.py`
(a `max_steps` rollout over W worlds, then a pursuer and an evader PPO update), P = 3, hidden 64, one warm-up
iteration then 3 timed. M-series MacBook Pro, CPU JAX 0.11.2, one process.
File `results/bench_train_Arshs-MacBook-Pro.local_20261203T171029Z.json`.

| backend | W | env steps/s (whole iteration) | rollout only | rollout s / update s (3 iters) |
|---|---|---|---|---|
| point-mass | 32 | 22,096 | 97,529 | 0.4 / 1.3 |
| point-mass | 128 | 25,167 | 171,922 | 0.9 / 5.2 |
| point-mass | 512 | 26,819 | 281,500 | 2.2 / 20.7 |
| Crazyflow | 32 | 6,137 | 8,854 | 4.3 / 1.9 |
| Crazyflow | 128 | 9,376 | 14,930 | 10.3 / 6.1 |
| Crazyflow | 512 | 10,946 | 17,790 | 34.5 / 21.6 |

**Findings.**
- At the W = 128 we've been training with, Crazyflow trains at ~9.4k env steps/s vs ~25k for point-mass: a 20M
  run takes ~36 min instead of ~13 min (one process; the 11-27 runs got ~15k each with 3 in parallel).
- The bottleneck differs. Point-mass time is ~85% PPO update; Crazyflow time is ~60% physics (rollout is
  ~10x slower than point-mass). Both scale only weakly with W on CPU.
- The whole 3 x 3 x 5 grid at 20M steps on Crazyflow would be ~27 h serial on this laptop. Fine for single
  checks, not for the grid.

**Next.** Run `sbatch cluster/bench.sbatch` on Empire AI (W = 128 to 8192 on one GPU; fill in
PARTITION/ACCOUNT first) and decide the grid's backend from that. If Crazyflow on GPU is within ~2x of
point-mass, run balance and the grid on Crazyflow.

---

## 2026-11-27 · Arsh · 25% scripted evaders: 4 of 9 teams learn to track; league still doesn't

**Change** (uncommitted): `train(..., scripted_fraction=f)` / `scripts/train.py --scripted-fraction f`. In every
rollout where the pursuer learns, the first `round(f·W)` worlds play a scripted evader (alternating `idle`,
`flee`) instead of the learned one, in every method. Those worlds count toward the env-step budget, feed only
the pursuer update (masked out of the evader's policy loss, value loss and advantage statistics), and are left
out of headline metrics and PFSP win rates. `metrics.jsonl` gets `scripted_win_rate` /
`scripted_tracked_fraction`. `cluster/train.sbatch` takes `SCRIPTED` (default 0.25).

Because the mix only applies while the pursuer learns, its share of total env steps differs by method:
25% for self-play (pursuer learns every rollout), ~12.5% for PFSP, ~10% for league.

**Bug found and fixed on the way.** The first self-play batch went NaN at its 3rd update. Scripted `flee` actions can
exceed magnitude 1, the tanh log-density of those is NaN, and a zero weight doesn't cancel a NaN. Only self-play
updates the evader on rollouts that contain scripted worlds, so PFSP and league were unaffected. Fix: frames store the
network's own evader sample (the env still steps with the scripted action), and the PPO loss zeroes masked terms with
`where`. Tests now check finiteness. Bad runs moved to `results/scripted25_bad/`.

**Setup.** P = 3, 20M env steps, W = 128, floor −1.0, `--scripted-fraction 0.25`, seeds 0–2 per method.
Runs `results/scripted25/2026-11-27_{23-45-33_selfplay,22-59-10_pfsp,22-59-10_league}_p3_s*`.
Cross-play as before: mean actions, 256 episodes per cell.

**Pursuer win (tracked fraction):**

| Pursuers ↓ \ evader → | SP s0 | SP s1 | SP s2 | PFSP s0 | PFSP s1 | PFSP s2 | L s0 | L s1 | L s2 | `idle` | `flee` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SP s0 | 0.00 (.03) | 0.00 (.01) | 1.00 (.04) | 0.06 (.05) | 0.42 (.06) | 1.00 (.00) | 0.00 (.02) | 0.06 (.10) | 0.70 (.04) | 0.00 (.00) | 0.00 (.00) |
| SP s1 | 0.87 (.55) | 0.98 (.72) | 0.02 (.19) | 0.22 (.31) | 0.54 (.50) | 0.80 (.43) | 0.12 (.02) | 0.66 (.40) | 1.00 (.04) | **0.97 (.75)** | 0.05 (.21) |
| SP s2 | 0.53 (.72) | 0.98 (.81) | 0.67 (.55) | 1.00 (.73) | 0.91 (.22) | 0.05 (.02) | 1.00 (.06) | 0.58 (.31) | 1.00 (.19) | **1.00 (.85)** | 0.01 (.14) |
| PFSP s0 | 0.13 (.21) | 0.82 (.66) | 0.09 (.29) | 1.00 (.65) | 0.55 (.59) | 0.04 (.06) | 0.27 (.03) | 0.98 (.29) | 1.00 (.05) | **1.00 (.73)** | 0.00 (.23) |
| PFSP s1 | 0.04 (.01) | 0.00 (.01) | 0.95 (.01) | 0.80 (.04) | 0.00 (.02) | 0.04 (.08) | 0.00 (.12) | 0.95 (.03) | 0.16 (.01) | 0.00 (.04) | 0.00 (.00) |
| PFSP s2 | 0.30 (.14) | 0.00 (.03) | 0.00 (.03) | 0.07 (.25) | 0.04 (.10) | 0.81 (.56) | 0.96 (.06) | 0.96 (.70) | 0.05 (.11) | **0.97 (.78)** | 0.01 (.08) |
| L s0 | 0.00 (.00) | 0.00 (.09) | 0.05 (.01) | 0.00 (.04) | 0.25 (.00) | 1.00 (.01) | 0.00 (.02) | 0.64 (.00) | 0.97 (.00) | 0.00 (.05) | 0.00 (.00) |
| L s1 | 0.00 (.10) | 0.00 (.03) | 0.00 (.00) | 0.00 (.11) | 1.00 (.00) | 0.42 (.03) | 0.00 (.00) | 0.00 (.00) | 0.81 (.02) | 0.00 (.01) | 0.00 (.00) |
| L s2 | 0.00 (.01) | 0.00 (.02) | 0.46 (.05) | 0.52 (.06) | 0.00 (.08) | 0.83 (.01) | 0.27 (.03) | 0.00 (.19) | 0.00 (.03) | 0.00 (.08) | 0.00 (.00) |

**Wins by tracking against unfamiliar learned evaders** (timeout wins, out of 8 × 256 = 2,048 games):
SP 15 / 618 / 738; PFSP 490 / 1 / 299; league 0 / 0 / 0. Without the mix (entry below) the best team had 566 and most had ~0.

**Findings.**
- **The mix gives the pursuers the tracking skill in self-play and PFSP.** 4 of 9 teams (SP s1, s2; PFSP s0, s2) beat
  `idle` 0.97–1.00 with 0.73–0.85 tracked, against 0 of 9 without the mix. These same teams also *track* unfamiliar
  learned evaders (0.18–0.38 tracked on average off the diagonal, hundreds of tracking wins). Before the mix, nearly
  every off-diagonal win was an evader crash.
- **League gets nothing from it.** All three league teams win ≤ 0.08 tracked against `idle` and have zero tracking wins.
  Untested guess: league pursuers learn in only ~40% of rollouts, and half of those are against the exploiter, a strong
  evader that gives almost no tracking reward. So the pursuer sees even less of the signal than in PFSP.
- **Nobody beats `flee` (≤ 0.05).** Tracking teams do follow it (0.14–0.23 tracked), but `flee` is 30% faster than the
  pursuers. Even the scripted `standoff` pursuers win only 5% against it at P = 3 (2026-10-11 entry). So `flee` is a
  balance problem (spec open question 3), not a learning failure; at P = 3 it isn't a useful held-out test yet.
- **The fresh exploiter still beats every team** (built-in 16-episode eval, 0–1 losses in 16). Exploitability is
  saturated at this budget, so it can't separate the methods yet.
- Seed spread is large (within one method, one seed tracks and another doesn't), so 3 seeds can't rank SP against PFSP.

**Next.**
1. Balance at P = 3: lower the evader speed (or raise P) until scripted `standoff` vs `flee` is near 50/50, so the
   held-out `flee` and exploitability numbers carry information.
2. League: check how many pursuer-learning rollouts it gets, and whether giving the main pursuer a share of scripted
   or pool opponents in place of the exploiter fixes it. Otherwise the comparison is mostly "league is starved".
3. More seeds (≥ 5) once 1–2 are settled: this is the point to use `cluster/train.sbatch`.

---

## 2026-11-27 · Arsh · PFSP and league don't fix it either

**Setup.** Same as the self-play entry below, with `--method pfsp` and `--method league` (default
`exploiter_fraction` 0.2, pool cap 32), seeds 0–2, 20M env steps, W = 128, floor −1.0. 6 runs in parallel at
~15k env steps/s each. Runs `2026-11-27_22-22-22_{pfsp,league}_p3_s{0,1,2}`. Cross-play of all 9 runs
(3 self-play + 6 here) plus `idle`/`flee`, 256 episodes per cell, mean actions (scratch script).

**Pursuer win (tracked fraction):**

| Pursuers ↓ \ evader → | SP s0 | SP s1 | SP s2 | PFSP s0 | PFSP s1 | PFSP s2 | L s0 | L s1 | L s2 | `idle` | `flee` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SP s0 | 0.00 (.06) | 1.00 (.00) | 0.93 (.01) | 0.88 (.27) | 0.48 (.49) | 0.70 (.51) | 0.61 (.01) | 0.98 (.67) | 0.00 (.14) | 0.00 (.01) | 0.00 (.00) |
| SP s1 | 0.00 (.01) | 0.00 (.01) | 1.00 (.00) | 0.16 (.00) | 0.00 (.00) | 0.00 (.00) | 0.00 (.00) | 0.00 (.01) | 0.00 (.00) | 0.00 (.01) | 0.00 (.00) |
| SP s2 | 0.00 (.00) | 0.00 (.01) | 0.32 (.45) | 0.31 (.32) | 0.00 (.00) | 0.00 (.00) | 0.84 (.00) | 0.00 (.00) | 0.85 (.01) | 0.00 (.00) | 0.00 (.00) |
| PFSP s0 | 0.52 (.07) | 0.00 (.00) | 0.79 (.01) | 0.00 (.01) | 0.00 (.00) | 0.00 (.07) | 0.00 (.00) | 0.00 (.07) | 0.00 (.00) | 0.00 (.06) | 0.00 (.00) |
| PFSP s1 | 0.00 (.01) | 0.96 (.01) | 0.41 (.01) | 1.00 (.01) | 0.00 (.16) | 0.00 (.01) | 0.13 (.40) | 0.00 (.01) | 0.00 (.01) | 0.02 (.20) | 0.00 (.03) |
| PFSP s2 | 0.00 (.00) | 1.00 (.04) | 0.10 (.00) | 0.00 (.01) | 0.00 (.00) | 0.00 (.00) | 0.00 (.00) | 0.00 (.00) | 0.00 (.00) | 0.00 (.00) | 0.00 (.00) |
| L s0 | 1.00 (.00) | 0.98 (.00) | 1.00 (.02) | 0.00 (.00) | 0.00 (.01) | 0.00 (.01) | 0.00 (.30) | 0.00 (.01) | 0.48 (.28) | 0.00 (.17) | 0.00 (.00) |
| L s1 | 1.00 (.00) | 0.63 (.08) | 0.92 (.00) | 0.00 (.01) | 0.00 (.02) | 0.00 (.08) | 0.00 (.08) | 0.00 (.01) | 0.00 (.12) | 0.00 (.02) | 0.00 (.01) |
| L s2 | 1.00 (.00) | 0.52 (.01) | 0.95 (.01) | 0.00 (.00) | 0.00 (.04) | 0.00 (.02) | 0.00 (.09) | 0.00 (.02) | 0.00 (.21) | 0.00 (.06) | 0.00 (.00) |

**Evader crash rate against teams it wasn't trained with:** self-play 0.44 / 0.64 / 0.76; PFSP 0.28 / 0.00 / 0.00; league 0.18 / 0.00 / 0.17.

**Findings.**
- **No method teaches the pursuers to track.** All 9 teams win 0.00–0.02 against `idle` (tracked ≤ 0.20) and 0.00 against
  `flee`. The fresh exploiter beats every team 16/16. Option 4 from the entry below fails on the pursuer side.
- **Almost every off-diagonal win is an evader crash.** Of the PFSP and league pursuers' off-diagonal wins, 0–30 per team come from
  tracking; the rest are evader crashes. Only SP s0 tracks some unfamiliar evaders (0.27–0.67 against PFSP/league evaders).
- **The one real method difference is on the evader side.** PFSP and league evaders rarely crash against unfamiliar pursuers;
  self-play evaders crash 44–76% of the time. That fits the research hypothesis, but for the evader, which
  isn't the team the project studies. Self-play evaders are easy to beat by crashing, which is why every
  row "wins" against the SP columns.
- So the missing tracking signal is common to all three methods, not a self-play quirk. It has to be fixed
  in a way that applies equally to every method before the comparison means anything.

**Next (not run).** Options 1–3 from the entry below, applied identically to all methods: scripted evaders mixed
into a fixed fraction of the pursuer's worlds, an evader-speed curriculum, or a warm start from the gate checkpoint.

---

## 2026-11-27 · Arsh · self-play with the log-std floor: still no tracking skill

**Setup.** `scripts/train.py --method selfplay --n-pursuers 3 --budget 20000000 --worlds 128 --video none
--exploitability`, seeds 0–2, `log_std_min = -1.0` (manifest confirms). Same uncommitted tree as the gate
entry below. Laptop CPU, 3 in parallel, ~1,350 s training each (~15k env steps/s per run, so `train.py` is
no longer the bottleneck it was on 11-12). Runs `2026-11-27_21-06-41_selfplay_p3_s{0,1,2}`.

**Training curves** (last interval at each point):

| seed | 4M win / track | 8M | 12M | 16M | 20M | pursuer OOB/ep at 20M |
|---|---|---|---|---|---|---|
| 0 | 0.01 / 0.10 | 0.03 / 0.09 | 0.11 / 0.02 | 0.01 / 0.00 | 0.06 / 0.04 | 0.62 |
| 1 | 0.26 / 0.38 | 0.48 / 0.43 | 0.27 / 0.29 | 0.01 / 0.03 | 0.08 / 0.01 | 1.62 |
| 2 | 0.71 / 0.57 | 0.07 / 0.18 | 0.46 / 0.08 | 0.72 / 0.56 | 0.51 / 0.43 | 0.05 |

The fresh exploiter (2M) beats all three, 16/16 each.

**Cross-play, mean actions, 256 episodes per cell** (scratch script; includes the 11-12 run without the floor). Pursuer win / tracked fraction:

| Pursuers ↓ vs evader → | 11-12 s0 | 11-27 s0 | 11-27 s1 | 11-27 s2 | `idle` | `flee` |
|---|---|---|---|---|---|---|
| 11-12 s0 (no floor) | **0.48 / 0.48** | 0.00 / 0.00 | 0.00 / 0.01 | 0.30 / 0.01 | 0.00 / 0.03 | 0.00 / 0.00 |
| 11-27 s0 | 0.35 / 0.06 | **0.00 / 0.06** | 1.00 / 0.00 | 0.93 / 0.01 | 0.00 / 0.01 | 0.00 / 0.00 |
| 11-27 s1 | 0.00 / 0.00 | 0.00 / 0.01 | **0.00 / 0.01** | 1.00 / 0.00 | 0.00 / 0.01 | 0.00 / 0.00 |
| 11-27 s2 | 0.32 / 0.00 | 0.00 / 0.00 | 0.00 / 0.01 | **0.32 / 0.45** | 0.00 / 0.00 | 0.00 / 0.00 |

The scratch eval reproduces the 11-12 numbers (0.48 / 0.00 / 0.00 vs 0.47 / 0.00 / 0.00).

**Findings.**
- **The floor didn't help self-play.** Two of three seeds end near 0 win and 0 tracking. The best (s2) is about where the 11-12 run was.
- **Self-play pursuers can't do the gate task.** Against `idle`, which is the motionless evader the gate
  pursuers beat 95–100% of the time, every self-play pursuer wins 0.00 and tracks ≤ 0.03. Self-play doesn't just fail to generalize; it never builds the basic skill.
- **Every off-diagonal win is an evader crash.** Tracked fraction is ~0 everywhere except a team
  against its own partner. Learned evaders fly out of bounds when they meet pursuers they weren't trained
  with. Both sides learn partner-specific behaviour, not the task.
- Likely mechanism: the evader learns to keep away early, so pursuers almost never get the tracking reward
  that drives learning in the gate. Not yet tested.

**Options (not run).**
1. Mix scripted evaders (`idle`, `flee`) into the pursuer's opponents, e.g. a fixed fraction of worlds, in every
   method so compute stays equal. Most direct, but it changes what "self-play" means in the comparison.
2. Curriculum on evader speed (start slower than the pursuers, ramp up to 1.3 m/s).
3. Warm-start the pursuers from the gate checkpoint, then self-play.
4. Run PFSP and league as they are: the pool contains early, weak evaders, which may supply this signal by itself.

---

## 2026-11-26 · Arsh · exploration gate passes with a log-std floor

**Setup.** New `scripts/gate.py` (replaces the scratch script): MAPPO pursuer update only, P = 3, W = 128,
30M env steps, against an evader whose action is zeroed in the env (`FrozenEvaderEnv`), so it truly never
moves. Code on top of `a2fb57e`, uncommitted. Laptop CPU, 9 runs in parallel, ~65–72 min each.
Gate = mean stochastic win over the last 5M steps ≥ 0.9, every seed. `det` = 256 episodes with mean actions at the end.

New knobs: `ActorCritic(log_std_min=...)` floors the state-independent log std; `update_pursuer/evader(...,
entropy_coef=...)` replaces the module constant. Three variants × seeds 0–2:

| Variant | seed | 4M | 8M | 12M | 20M | 30M | hold (last 5M) | min win after 10M | det win / track / collisions | entropy end |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline (no floor, no bonus) | 0 | 0.84 | 0.56 | 0.99 | 0.54 | 0.98 | **0.96** | 0.26 | 1.00 / 0.77 / 0.30 | −1.58 |
| | 1 | 0.26 | 0.91 | 0.99 | 0.75 | 0.89 | 0.87 | 0.43 | 0.93 / 0.75 / 0.78 | −1.60 |
| | 2 | 0.00 | 0.68 | 0.38 | 0.99 | 1.00 | 0.89 | 0.02 | 1.00 / 0.80 / 1.23 | −1.48 |
| entropy 1e-3 | 0 | 0.01 | 0.98 | 0.96 | 0.75 | 0.95 | 0.89 | 0.30 | 0.98 / 0.81 / 0.03 | −0.61 |
| | 1 | 0.98 | 0.03 | 0.00 | 0.00 | 0.06 | 0.00 | 0.00 | 0.09 / 0.26 / 0.04 | −0.86 |
| | 2 | 1.00 | 1.00 | 0.96 | 0.94 | 0.97 | **0.99** | 0.41 | 1.00 / 0.82 / 0.00 | −1.01 |
| log-std floor −1.0 | 0 | 0.84 | 0.56 | 1.00 | 0.51 | 0.98 | **0.98** | 0.00 | 1.00 / 0.85 / 0.59 | 1.26 (floor) |
| | 1 | 0.26 | 0.91 | 0.99 | 0.71 | 0.99 | **0.99** | 0.53 | 1.00 / 0.86 / 0.91 | 1.26 |
| | 2 | 0.00 | 0.68 | 0.43 | 0.94 | 0.91 | **0.95** | 0.30 | 0.95 / 0.76 / 0.10 | 1.26 |

Win columns are the mean of the 5 rollouts up to that point. Floor and baseline are identical until the
floor starts binding at ~10.8M (entropy 1.26 = 3 × (−1 + 1.419)).

**Findings.**
- **The floor is the only variant where every seed passes.** All three hold ≥ 0.95, and the mean-action eval wins 0.95–1.00.
- **The 11-12 "seed 2 never takes off" didn't reproduce.** With the gate script's RNG stream, all three baseline
  seeds learn. The baseline problem is instability, not failing to start: win rates swing between ~0.5 and 1.0
  (seed 2 dips to 0.02 after 10M) and two seeds miss the gate narrowly (0.87, 0.89).
- **An entropy bonus of 1e-3 is worse.** It doesn't stop entropy going negative, and seed 1 had the old
  permanent collapse: 0.98 at 4M, then ~0 from 8M to 30M.
- **The floor reduces the swings but doesn't remove them.** Floor seed 0 still dropped to 0 for a stretch around
  20M before recovering. n = 3 and margins are small, so treat the floor as "good enough to move on", not solved.
- Pursuer–pursuer collisions in the mean-action eval are still 0.6–0.9 per episode for two floor seeds.

**Decision.** `ActorCritic.log_std_min` default is now **−1.0** (train.py logs it in `hparams`). `ENTROPY` stays 0.
Old checkpoints still load (no new parameters), but they were trained without the floor.

**Ops notes.** Each JAX process starts ~54 threads; 9 in parallel on the 10-core laptop is fine, but
`--xla_cpu_multi_thread_eigen=false` had no effect on this JAX. The Mac idle-slept for ~20 min mid-run
(`time.perf_counter` stops during sleep, so the logged wall times exclude it); use `caffeinate -i`.

**Next.** Self-play again with the floor (P = 3, 20M), then the held-out evals vs `idle`/`flee`.
`cluster/train.sbatch` is ready for the grid once that looks sane.

---

## 2026-11-12 · Arsh · pursuer collapse: cause found, partly fixed

All diagnostics train only the pursuers (P = 3 unless noted) against a frozen evader that never moves, at W = 128 and 20–30M env steps. Scratch script; not in the repo.

**How it collapses.** At the peak (~4–7M steps, win 0.8–0.9) all three pursuers crowd the evader (closest pursuer–pursuer distance ~0.6 m) and ~2 of 3 crash into each other every episode. Then the policy flips to "spread out": ~2.7 m apart, no crashes, no tracking, every episode lost. It stays there because once every episode is lost, the −1 terminal reward is the same everywhere. Approx KL stays at 0.002–0.004 and clip fraction at 1–4%, so it is not PPO step size. Pre-tanh |mean| ~0.15, so it is not tanh saturation.

**Ruled out (all still collapse):** crash penalty 0.05; shaping 4.0; `gamma` 0.995; masking crashed pursuers out of the policy loss (kept anyway as standard MAPPO practice). The learning-rate annealing variant crashed in the scratch setup and was not retested.

**Control.** P = 1 is perfectly stable with both networks: win 1.00 from 4M to 20M, tracked 0.88, zero crashes. So PPO is fine; the problem is multi-pursuer.

**Cause: the network.** `ActorCritic` encoded every other drone with one layer and mean-pooled teammates and the evader together, so "teammate close" and "evader close" looked alike. Learning to avoid teammates also taught pursuers to back off the evader: at the flip, distance to the evader jumps from 0.58 m to 2.2 m.

**Change** (uncommitted on top of `3e3d97a`):
- `algos/policy.py`: separate two-layer encoders for teammates and opponents, split by the `same_team` flag; masked mean and max pooling per group; two-layer trunk; named `mean_head` and `value_head`. Still independent of team size. **Old checkpoints don't load into it.**
- `algos/mappo.py`: active-mask policy loss; logs `approx_kl`, `clip_frac`, `active_frac`, `mean_abs`; `make_optimizer(learning_rate)` accepts a schedule; `gamma` is now an argument.
- `config.py`: `shaping_coef` default 0.1 → **1.0**; spec section 2 and open question 5 updated.

**Result with the split network:**

| Run | 4M | 12M | 20M | 30M |
|---|---|---|---|---|
| shaping 0.1, seed 0 | win 0.00 | 0.00 | 0.00 (track 0.08) | |
| shaping 1.0, seed 0 | 0.00 | 0.82 | 1.00 (track 0.80) | |
| shaping 1.0, seed 1 | 0.03 at 3M, 0.99 at 6M | 1.00 | 0.98 | 0.99 (track 0.81) |
| shaping 1.0, seed 2 | 0.00 | 0.00 | 0.00 | 0.00 (track 0.01) |

Two of three seeds learn and **hold** (seed 1 above 0.9 from 6M to 30M), with fewer crashes (0.2–1.2 per episode vs ~2). Seed 2 never takes off. Its entropy falls from 2.3 to −1.7 while the pursuers sit ~2 m apart, so the remaining failure is premature convergence: with `ENTROPY = 0` nothing keeps exploration alive. Entropy also goes negative in the successful seeds.

**Self-play with the new defaults** (`2026-11-12_18-20-46_selfplay_p3_s0`, 20M, W = 128; the manifest records 9,281 s wall, run alongside two diagnostics):
- First real tracking in self-play. From 18M on, pursuers win 0.58–0.60 and track 0.52–0.56; out-of-bounds crashes near 0.
- **They don't generalize.** Final checkpoints, 64 episodes each:

| Pursuers (mean action) vs | win | tracked |
|---|---|---|
| their own trained evader | 0.47 | 0.47 |
| scripted `idle` | 0.00 | 0.03 |
| scripted `flee` | 0.00 (wiped 38/64) | 0.00 |

  Sampling actions instead gives the same picture, so it is not a deterministic-eval artifact. The pursuers learned to beat their one partner, not to track. The fresh exploiter (2M) also wipes them 16/16.

**Next.**
1. Exploration: a small entropy bonus now that updates are minibatched (e.g. 1e-3), or a floor on `log_std`. Rerun the 3 seeds against the motionless evader. The gate stays: every seed ≥ 0.9.
2. Then self-play again and check the held-out evals. The idle/flee gap is the self-play brittleness the project is about, but at 0.00 vs `idle` it is too extreme to compare methods on yet. PFSP or league training, or mixing scripted opponents into training, may close it; that is the actual experiment.
3. Speed: the new network is ~3× slower per step, and `train.py` adds logging overhead on top.

---

## 2026-11-12 · Arsh · PPO update fixed; pursuers learn, then collapse

**Change** (`algos/mappo.py`, uncommitted on top of `3e3d97a`, so these runs are marked `git_dirty`):
- One jitted update per rollout: `EPOCHS = 4` shuffled passes × `MINIBATCHES = 8`, so 32 gradient steps instead of 2.
- Gradient clipping at global norm 0.5.
- `ENTROPY = 0.0`: the pre-tanh entropy bonus was what pushed std up.
- `train.py` passes a fresh key to every update and logs `minibatches`, `entropy_coef` and `max_grad_norm` in `hparams`.

**Self-play rerun, P = 3, seed 0** (`2026-11-12_16-55-31_selfplay_p3_s0` 2M/W = 32, `2026-11-12_16-55-34_selfplay_p3_s0` 10M/W = 128):

| | 2M before → after | 10M before → after |
|---|---|---|
| Entropy, end | 2.99 → 2.23 | 3.08 → 1.67 |
| Episode length, end | 155 → 400 | 342 → 383 |
| Pursuer OOB / episode, end | 2.28 → 0.00 | 1.89 → 0.85 |
| Pursuers vs `idle`, win | 0/16 → 0/16 | 0/16 → 0/16 |
| Fresh exploiter vs frozen pursuers, pursuer win | 0.69 → 0.00 | 1.00 → 0.00 |

Training is now stable in the basic sense: entropy falls, drones mostly stay in the arena, and a fresh exploiter beats the frozen team 16/16 by timeout, so the exploitability measurement now works. Pursuers still don't track. In the 10M run the evader learned to stay away (mean `d_min` 4.4 m at the end), and pursuers collide with each other 0.5–1 times per episode.

**Diagnostic: pursuers alone vs a frozen, motionless evader** (scratch script; MAPPO pursuer update only; evader net with zeroed action head):

| Shaping | 2M steps (W = 32) | peak (~4M, W = 128) | 20M steps (W = 128) |
|---|---|---|---|
| 0.1 (default) | track 0.21, win 0.00 | track 0.36, win 0.24 | track 0.07, win 0.00, entropy 0.52 |
| 1.0 | track 0.49, win 0.44 | track 0.55, win 0.62 | track 0.04, win 0.00, entropy 0.30 |

So the pursuer side can learn the task, and stronger shaping learns it about twice as fast. But after ~4M steps it **collapses**: tracking goes to ~0 and stays there while entropy keeps falling. Self-play can't work until a single-agent run holds on to this.

**Likely causes, not yet tested.**
- Reward scale. Tracking is worth `1/T` = 0.0025 per step, while a crash costs 0.2 at once, as much as 80 tracked steps. With `gamma = 0.99` (horizon ~100 steps) the terminal ±1 at step 400 barely reaches early decisions. After advantage normalization, the rare large crash penalties dominate, so "stay apart, don't approach" is a safe local optimum. Crowding a target also causes pursuer–pursuer collisions (0.15 m radius).
- No learning-rate decay, value normalization or KL monitoring, so nothing stops a late collapse.

**Timing.** The standalone loop trains 2M steps in 22 s on CPU. `train.py` takes 168 s for the same cell, so most of its wall time is per-episode logging and Python overhead, not the network or physics.

**Next.**
1. Make "pursuers vs motionless evader reach and hold win ≥ 0.9" a gate before any self-play. Candidate fixes, one at a time: per-step tracking reward on an O(1) scale (or a smaller crash penalty), `gamma` 0.995, learning-rate annealing, return/value normalization, logging approx-KL and clip fraction.
2. Then pursuers vs `flee`, then self-play again.
3. Profile `train.py`'s logging path. A 7× speedup makes the full grid a laptop job.

---

## 2026-11-12 · Arsh · first real self-play runs, P = 3 (laptop CPU, point-mass)

**Setup.** Commit `3e3d97a`, clean tree. MAPPO self-play, default `GameConfig`, seed 0, two cells:
- `--budget paper`: 2M env steps, W = 32, about 2 min wall. Run `2026-11-12_16-49-12_selfplay_p3_s0`.
- `--budget 10000000 --worlds 128 --exploitability`: 10M env steps, about 3 min wall. Run `2026-11-12_16-49-11_selfplay_p3_s0`.

**Throughput.** Training runs at 70k env steps/s with W = 32 and 120k with W = 128 on CPU, including policy and updates. The ~1k from the smoke run was compile time. The 2M paper budget is therefore cheap; budgets can go up 10–100×.

**Result. Neither side learned the task.**

| | 2M (W = 32) | 10M (W = 128) |
|---|---|---|
| Self-play tracked fraction (last interval) | 0.014 | 0.10 |
| Pursuer OOB crashes / episode | 2.28 | 1.89 |
| Held-out: pursuers vs `idle` evader, win | 0/16 | 0/16 |
| Held-out: pursuers vs `flee` evader, win | 1/16 | 4/16 (all evader crashes) |
| Fresh exploiter vs frozen pursuers, pursuer win | 0.69 (200k steps) | 1.00 (1M steps; exploiter crashed 16/16) |
| Policy entropy, start → end | 2.76 → 2.99 | 2.76 → 3.08 |

The scripted `standoff` pursuer beats `idle` 100%. Self-play win rates swing between 0 and 0.8 and are decided by out-of-bounds crashes, not tracking. The exploitability number is meaningless: the fresh exploiter loses by crashing, so the pursuers look unexploitable only because nothing can fly.

**Suspected causes (in `algos/mappo.py`).**
1. Very few updates. `EPOCHS = 2` and each epoch is one full-batch gradient step, so a run gets about 2 steps per 400-step rollout: ~310 optimizer steps for 2M, ~390 for 10M. PPO normally takes many minibatch steps per rollout.
2. The entropy bonus rewards unbounded std. It is the pre-tanh Gaussian entropy, so increasing `log_std` always raises the bonus, but after `tanh` the actions saturate at ±1 (max acceleration in random directions). Entropy rises through both runs, consistent with this and with the OOB crashes.

**Decision.** Don't run the method comparison until a single self-play run beats `idle` and, ideally, `flee`. Fix the PPO update first (minibatches, more epochs, an entropy term that can't push actions to saturation, e.g. a smaller coefficient or a learned-std cap), then rerun these two cells.

**Next.** PPO fixes plus a rerun at P = 3. Then budget sizing (CPU is fast enough for laptop-scale grids) and balance (spec Q3).

---

## 2026-11-05 · Arsh · Crazyflow spike, corrected (laptop CPU)

**Setup.** `scripts/spike_crazyflow.py --sweep` on an M-series MacBook Pro, CPU JAX. Crazyflow 0.3.2, JAX 0.11.2, `so_rpy` dynamics, now with **state control**. One env step = one 50 ms policy step = 25 physics ticks at 500 Hz. Physics only: no policy, rules or observations.

**Why rerun.** The 2026-10-14 run (not logged before now) had two problems:
- **Throughput was overstated ~25–40×.** Attitude control runs at 500 Hz, the same as the physics, so `sim.freq // sim.control_freq` was 1 tick (2 ms), not one 20 Hz policy step. It reported 1.6–1.8M "env steps/s"; the real figure is tens of thousands.
- **Hover failed (0.62 m drift in 2 s)** because open-loop thrust `m·g` is ~3% short of hover in `so_rpy`, a steady 0.31 m/s² sink. Not a simulator bug.

**Result.** 7/7 checks pass. Hover under state control: max drift 0.086 m over 2 s. Env steps/s:

| Pursuers | W = 1024 | W = 4096 | W = 16384 |
|---|---|---|---|
| 2 | 12k* | 85k | 138k |
| 3 | 43k | 80k | 110k |
| 4 | 32k | 70k | 92k |
| 8 | 22k | 44k | 50k |

\* first cell of the sweep; probably includes leftover compile/warm-up time.

**Decisions.**
- Use state control for the Crazyflow backend (spec open question 4). Crazyflow doesn't enforce our per-role speed/accel limits, so `TrackingEnv` must clamp setpoints.
- Pinned `crazyflow==0.3.2`.
- Don't call `sim.step()` from a Python loop in training. Run the step as a pure function inside `jax.lax.scan`.

**Next.** Run the same sweep on an Empire AI GPU (fill in `PARTITION`/`ACCOUNT` in `cluster/spike.sbatch`), then size the budgets from those numbers.

---

## 2026-10-11 · Arsh · scripted baselines on the point-mass backend

**Setup.** Default `GameConfig`: evader 1.3 m/s vs pursuers 1.0 m/s, tracking radius 0.6 m, 20 s episodes, 1024 episodes per cell.

**Result.** Pursuer win rate:

| Pursuers | `standoff_pursuers` vs `idle` evader | `standoff_pursuers` vs `flee_evader` | `idle` pursuers vs `flee_evader` |
|---|---|---|---|
| 2 | 1.00 | 0.02 | 0.00 |
| 3 | 1.00 | 0.05 | 0.00 |
| 4 | 1.00 | 0.28 | 0.00 |
| 8 | 1.00 | 0.51 | 0.00 |

**Notes.**
- The first version of the scripted pursuer aimed straight at the evader. Pursuers collided with each other in almost every episode (about 2–8 crashes per episode). Adding a separation term fixed it. Learned policies will need to learn the same thing.
- Naive chasing loses to a faster evader in small teams. That leaves room for learned teamwork, but we'll need per-team-size balancing (see `docs/game_spec.md`, open question 3).

**Next.** Run the Crazyflow spike locally and on Empire AI, then record throughput here.
