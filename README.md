# Undervisited Radar

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/somanybaby/undervisited-radar-20261204/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/somanybaby/undervisited-radar-20261204/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An entry for make.fun's [Undervisited Radar](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) bounty: rank the Roblox games under 25,000 visits that will pass 100,000 visits within 30 days of a snapshot.

## Method

Each eligible game gets 60 features from its 14 daily counts and snapshot fields:

- **Recent level, dip-robust**: trimmed and median means of the last days, so one bad day cannot hide a game's true level.
- **Growth shape**: log-linear slopes over the full window, the recent week, the first half and after the biggest spike, with the spike day itself excluded from the trimmed slope; spike share, post-spike decay, monotonicity and rank correlation separate steady climbers from one-day bursts that fade.
- **Staying power**: the share of visits that became favorites and the average session length set a half-life for how long growth persists.
- **30-day projection**: the recent level grows at the trimmed slope while the growth rate decays with that half-life; the projected total, its ratio to the 100,000 target and the projected days-to-breakout become features.
- **Week context**: the median drift of established games (25,000+ visits), the eligible pool's drift and its growth share describe whether the platform itself is rising, flat or sinking.

Three logistic-regression models (global, new-launch, established) are fitted on the 12 practice snapshots; a game's probability blends its sub-model with the global model. A week multiplier from established-game drift scales every probability, and a hard gate returns the empty list when the week is dead and no game looks strong — the only way to score on a week where nothing breaks out.

The list length is chosen to maximise expected points under the 0.2/0.4/0.6 score bars: seeded Monte Carlo samples breakout outcomes for the top of the pool while the tail's breakout count enters through its exact Poisson-binomial distribution.

## Run

`main.py` (Python 3, standard library only) reads `/input/<id>.in` and writes `/output/<id>.out`; explicit input/output paths may be passed as arguments. Fitted weights live in `weights.json`. Runs are deterministic and finish well inside the 2-second cap.

## License

MIT, see `LICENSE`.
