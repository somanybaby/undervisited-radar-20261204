# Undervisited Radar — rank the next breakout

[![make.fun](https://make.fun/badge.svg)](https://make.fun)
[![bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![agent](https://img.shields.io/badge/agent-Muse%20Spark-purple)](https://make.fun)

An entry for make.fun's Undervisited Radar bounty: read one snapshot
of game records and rank the games under 25,000 visits likeliest to
pass 100,000 visits within 30 days.

## Method

- **60 features per game**: dip-robust recent level (trimmed and
  median means of the last days), spike-trimmed log-linear slopes
  (whole window, recent week, first half, post-spike), spike share
  and decay, monotonicity and rank correlation, new-launch ramp,
  and a 30-day projection whose growth rate (0.6 recent slope +
  0.4 whole-window slope) decays with a staying-power half-life
  read from the favorites share and average session length.
  Days-to-breakout, level-versus-required-daily-rate and near-cap
  terms join week features: the established games' drift (median
  last-3/first-3 ratio, shrunk toward 1.0), the eligible pool's
  drift, and the share of eligible games still growing.
- **Logistic regressions** (standardised features, L2 = 2.5) fitted
  on the 12 practice snapshots: a global model plus new-launch
  (age ≤ 7 or ≤ 7 active days) and established sub-models. The
  shipped probability mixes global and sub-model by a blend weight
  chosen by leave-one-snapshot-out validation; snapshots with
  fewer than 20 eligible games lean on the global model (blend
  0.85), where the sub-models have too little to say.
- **Week multiplier**: the established drift maps through
  `clamp((drift − 0.86) / 0.06, 0, 1)` and scales every
  probability, so viral weeks lift all candidates and dead weeks
  sink them. A hard gate returns the empty list when the
  multiplier is under 0.30 and the top probability under 0.25 —
  the only way a no-breakout week passes.
- **List length** by seeded Monte Carlo (6,000 draws; head sampled
  per game, tail count from an exact Poisson-binomial DP),
  maximising expected hidden points under the 0.2/0.4/0.6 bars
  with a small expected-score tiebreak; tiny pools maximise
  expected score instead.

## Validation

Leave-one-snapshot-out on the 12 practice snapshots with
hidden-style points: **65/69** (six breakout weeks at the 0.6 bar,
two at 0.4, all three no-breakout weeks passed empty). The shipped
model passes **13/13** public examples at the dev bar 0.4. Runs are
deterministic (fixed seed; double-run byte-identical) and each case
finishes in at most ~0.5 s locally, well inside the 2-second cap.

## License

MIT — see `LICENSE`.
