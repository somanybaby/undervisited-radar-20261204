# Undervisited Radar — make.fun u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/somanybaby/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/somanybaby/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

Entry for the make.fun bounty "Undervisited Radar: Rank the Next Roblox
Breakout" ($500 over 15 places). One program, `main.py` (Python 3.13,
standard library only), reads a snapshot of Roblox game records from
`/input/<id>.in` and writes a ranked shortlist of at most 10 game ids to
`/output/<id>.out`: the games under 25,000 total visits most likely to pass
100,000 visits within the following 30 days.

## How it works

- **Features**: per game, 58 signals from the 14 daily counts and the record
  fields — recent level (dip-robust), robust log-linear growth slopes with
  spike trimming, post-spike decay, ramp shape for new launches, a damped
  30-day projection whose growth half-life follows the staying-power signals
  (favorites share, session length), days-to-breakout at current growth, and
  week-level context (median drift of established games, growth share of the
  eligible pool).
- **Model**: logistic regression (L2 = 2.5) fitted on the 12 public practice
  snapshots (2,325 eligible games, 68 breakouts), with separate sub-models
  for new launches and established games. Fitted weights ship as
  `weights.json`. Tiny snapshots (fewer than 20 eligible games, e.g. the
  brief's worked example) fall back to an even global/sub-model blend.
- **Week gate**: a multiplier from the week's platform drift shrinks every
  probability in a weak week, so a week where nothing broke out is answered
  with an empty list.
- **List choice**: a seeded Monte Carlo over the per-game probabilities picks
  the list length that maximises expected hidden points under the contest's
  rank-discounted score and its 0.2/0.4/0.6 bars — extra picks are only kept
  when they pay for the denominator they add.

Deterministic (fixed seed), no network, runs in well under the 2-second cap.

## Practice results

Leave-one-snapshot-out cross-validation on the 12 practice snapshots scores
57 of 69 hidden-style points, with no zero-scoring week (quiet 2+4+6,
normal 4+6+4, viral 4+6+6, three empty weeks all correct). The shipped
model, fitted on all 12, passes 12 of the 13 public examples at the dev bar
of 0.4 (the worked example scores 1.0; the weakest practice week scores
0.30). Runtime is at most 0.27 s per case locally, and repeated runs are
byte-identical.
