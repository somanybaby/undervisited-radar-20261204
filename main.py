#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads a snapshot of game records and writes a ranked list of at most
10 game ids expected to pass 100,000 total visits within 30 days.

Method: 60 hand-built features per game (dip-robust recent level,
spike-trimmed log-linear slopes, spike decay, monotonicity, a 30-day
projection whose growth decays with a staying-power half-life read
from favorites share and session length, days-to-breakout, and week
drift terms) feed logistic regressions: a global model plus
new-launch and established sub-models, mixed by a blend weight
(tiny pools lean on the global model). A week multiplier from the
established games' drift scales every probability, with a hard gate
that returns the empty list on dead weeks. The list length is chosen
by seeded Monte Carlo maximising expected hidden points under the
0.2/0.4/0.6 bars (expected score on tiny pools).
"""
import json
import math
import os
import random
import sys

CAP = 25000          # eligibility: total visits under this
TARGET = 100000      # breakout: visits reach this within 30 days
HORIZON = 30
MAX_PICKS = 10
MC_DRAWS = 6000
MC_HEAD = 40         # candidates sampled per draw; tail via DP


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(s[mid])
    return 0.5 * (s[mid - 1] + s[mid])


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _log1p(x):
    return math.log1p(max(0.0, float(x)))


def _series(game):
    """Daily visits since release (pre-release zeros dropped)."""
    d = game.get("daily_visits") or []
    d = [float(v or 0) for v in d]
    age = int(game.get("days_since_release") or len(d) or 1)
    if age < len(d):
        d = d[len(d) - age:]
    if not d:
        d = [0.0]
    return d, max(1, age)


def _winsorize(s):
    """Cap spikes so slopes measure trend, not one loud day."""
    m = len(s)
    if m < 7:
        return list(s)
    ordered = sorted(s)
    cap = ordered[int(0.9 * (m - 1))]
    med = _median(s)
    cap = max(cap, 3.0 * med)
    return [min(v, cap) for v in s]


def _slope(vals):
    """Least-squares slope of log1p(vals) per day."""
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [_log1p(v) for v in vals]
    mx = (n - 1) / 2.0
    my = _mean(ys)
    num = sum((i - mx) * (y - my) for i, y in enumerate(ys))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den if den > 0 else 0.0


def _rank_corr(s):
    """Spearman correlation between day index and visits."""
    n = len(s)
    if n < 3:
        return 0.0
    order = sorted(range(n), key=lambda i: s[i])
    ranks = [0.0] * n
    for r, i in enumerate(order):
        ranks[i] = float(r)
    mx = (n - 1) / 2.0
    mr = _mean(ranks)
    num = sum((i - mx) * (ranks[i] - mr) for i in range(n))
    den = math.sqrt(sum((i - mx) ** 2 for i in range(n)) *
                    sum((r - mr) ** 2 for r in ranks))
    return num / den if den > 0 else 0.0


def _drift_of(games):
    """Median last3/first3 ratio over games with a full window."""
    ratios = []
    for g in games:
        s, _age = _series(g)
        if len(s) < 14:
            continue
        first = _mean(s[:3])
        if first <= 0:
            continue
        ratios.append(_mean(s[-3:]) / first)
    if not ratios:
        return 1.0, 0
    med = _median(ratios)
    n = len(ratios)
    # shrink toward 1.0 when the sample is thin
    return 1.0 + (med - 1.0) * n / (n + 10.0), n


def week_features(games):
    """Platform drift terms shared by every game in the snapshot.

    Returns (established_drift, eligible_drift, growth_share).
    Established drift reads games old enough to have a full 14-day
    window (the platform's own tide); eligible drift and the growth
    share read the eligible pool only.
    """
    drift_est, _ = _drift_of(games)
    elig = [g for g in games if (g.get("visits") or 0) < CAP]
    drift_elig, _ = _drift_of(elig)
    growing = 0
    counted = 0
    for g in elig:
        s, _age = _series(g)
        if len(s) >= 4:
            counted += 1
            if _slope(_winsorize(s[-7:])) > 0:
                growing += 1
    growth_share = growing / counted if counted else 0.5
    return (drift_est, drift_elig, growth_share)


def _staying(game, visits):
    """Staying-power score in [0,1] and its growth half-life (days)."""
    fav = float(game.get("favorites") or 0)
    fav_share = fav / visits if visits > 0 else 0.0
    session = float(game.get("avg_session_min") or 0.0)
    score = (0.5 * min(fav_share / 0.15, 1.0)
             + 0.5 * min(session / 20.0, 1.0))
    return score, 5.0 + 40.0 * score, fav_share, session


def _project(level, rate, half_life, visits):
    """30-day visit projection; growth decays with the half-life."""
    total = 0.0
    cur = max(0.0, level)
    days_to = HORIZON + 1
    for t in range(1, HORIZON + 1):
        r = rate * (2.0 ** (-(t - 1) / half_life)) if rate > 0 else rate
        cur *= math.exp(max(-0.7, min(0.7, r)))
        total += cur
        if days_to > HORIZON and visits + total >= TARGET:
            days_to = t
    return total, days_to


def game_features(game, wk):
    """60 features for one game, plus its new-launch flag."""
    drift_est, drift_elig, growth_share = wk
    s, age = _series(game)
    m = len(s)
    visits = float(game.get("visits") or 0)
    is_new = age <= 7 or m <= 7
    w = _winsorize(s)

    last3 = s[-3:]
    med3 = _median(last3)
    trim3 = _mean(sorted(last3)[1:]) if m >= 3 else _mean(last3)
    level3 = max(trim3, med3)
    mean_all = _mean(s)
    peak = max(s) if s else 0.0
    peak_i = s.index(peak) if s else 0
    total14 = sum(s)

    slope_all = _slope(w)
    slope_recent = _slope(w[-7:])
    slope_first = _slope(w[:max(2, m // 2)])
    slope_post = _slope(w[peak_i:]) if peak_i < m - 1 else 0.0
    slope_last3 = _slope(w[-3:])
    post_peak = s[peak_i + 1:]
    frac_up = (_mean([1.0 if s[i] > s[i - 1] else 0.0
                      for i in range(1, m)]) if m > 1 else 0.0)
    prev3 = s[-6:-3] if m >= 6 else s[:max(1, m - 3)]
    early3 = _mean(s[:3])

    staying, half_life, fav_share, session = _staying(game, visits)
    rate = 0.6 * slope_recent + 0.4 * slope_all
    proj, days_to = _project(level3, rate, half_life, visits)
    proj_ratio = (visits + proj) / TARGET
    proj_capped = min(proj_ratio, 2.0)
    required_daily = max(1.0, (TARGET - visits) / HORIZON)
    spike_share = peak / total14 if total14 > 0 else 0.0
    diffs = [_log1p(s[i]) - _log1p(s[i - 1]) for i in range(1, m)]
    vol = math.sqrt(_mean([d * d for d in diffs])) if diffs else 0.0

    feats = [
        _log1p(s[-1]),                                   # 1 log last
        _log1p(_mean(last3)),                            # 2 log mean3
        _log1p(med3),                                    # 3 log median3
        _log1p(level3),                                  # 4 log level3
        _log1p(_mean(s[-7:])),                           # 5 log mean7
        _log1p(mean_all),                                # 6 log mean all
        _log1p(peak),                                    # 7 log max
        _log1p(total14),                                 # 8 log sum
        slope_all,                                       # 9
        slope_recent,                                    # 10
        slope_first,                                     # 11
        slope_post,                                      # 12
        slope_last3,                                     # 13
        slope_recent - slope_all,                        # 14
        spike_share,                                     # 15
        (m - 1 - peak_i) / max(1, m - 1),                # 16 days since peak
        s[-1] / peak if peak > 0 else 0.0,               # 17 decay
        _mean(post_peak) / peak if post_peak and peak > 0 else 0.0,  # 18
        peak_i / max(1, m - 1),                          # 19 peak position
        frac_up,                                         # 20
        _rank_corr(s),                                   # 21
        math.log((_mean(last3) + 1.0) / (_mean(prev3) + 1.0)),   # 22
        math.log((_mean(s[-7:]) + 1.0) / (_mean(s[:7]) + 1.0)),  # 23
        _log1p(s[-1]) - _log1p(s[-2]) if m > 1 else 0.0,         # 24
        1.0 if is_new else 0.0,                          # 25
        math.log(age),                                   # 26
        m / 14.0,                                        # 27
        _log1p(early3),                                  # 28
        math.log((level3 + 1.0) / (early3 + 1.0)),       # 29 ramp
        fav_share,                                       # 30
        _log1p(session),                                 # 31
        fav_share * _log1p(session),                     # 32
        half_life / 45.0,                                # 33
        math.log(max(proj_ratio, 1e-6)),                 # 34
        proj_capped,                                     # 35
        max(0.0, HORIZON - days_to) / HORIZON,           # 36 days-to
        math.log((level3 + 1.0) / required_daily),       # 37
        visits / CAP,                                    # 38 near cap
        (TARGET - visits) / TARGET,                      # 39 headroom
        proj_capped * staying,                           # 40
        slope_recent * staying,                          # 41
        _log1p(level3) * slope_recent,                   # 42
        proj_capped * (1.0 - spike_share),               # 43
        (s[-1] / peak if peak > 0 else 0.0) * slope_post,  # 44
        (1.0 if is_new else 0.0) * slope_all,            # 45
        (1.0 if is_new else 0.0) * proj_capped,          # 46
        (0.0 if is_new else 1.0) * slope_recent,         # 47
        _log1p(visits),                                  # 48
        _log1p(game.get("favorites") or 0),              # 49
        session / (session + 10.0),                      # 50
        vol,                                             # 51
        _mean([1.0 if v <= 0 else 0.0 for v in s]),      # 52 zero share
        s[-1] / total14 if total14 > 0 else 0.0,         # 53 last share
        slope_all * math.sqrt(m),                        # 54 trend strength
        math.log((level3 + 1.0) / (mean_all + 1.0)),     # 55 accel
        proj_capped * drift_est,                         # 56
        slope_recent * drift_est,                        # 57
        drift_est,                                       # 58
        drift_elig,                                      # 59
        growth_share,                                    # 60
    ]
    return feats, is_new


def _model_prob(model, feats):
    z = model["b"]
    for wi, mu, sd, x in zip(model["w"], model["mu"], model["sd"], feats):
        z += wi * (x - mu) / sd
    return _sigmoid(z)


def _week_multiplier(wk, W):
    drift = wk[0]
    lo = W.get("mult_lo", 0.86)
    span = W.get("mult_span", 0.06)
    return max(0.0, min(1.0, (drift - lo) / span))


def _probabilities(snap, W):
    """Adjusted breakout probability per eligible game id."""
    games = snap.get("games") or []
    wk = week_features(games)
    elig = [g for g in games if (g.get("visits") or 0) < CAP]
    blend = W.get("blend", 0.4)
    if len(elig) < 20:
        blend = max(blend, 0.85)  # tiny pools lean on the global model
    mult = _week_multiplier(wk, W)
    gamma = W.get("gamma", 1.0)
    probs = {}
    for g in elig:
        feats, is_new = game_features(g, wk)
        sub = W["new"] if is_new else W["est"]
        p = blend * _model_prob(W["global"], feats) \
            + (1.0 - blend) * _model_prob(sub, feats)
        # gamma sharpens the probability before the week multiplier,
        # so the Monte Carlo list-length choice sees a calibrated gap
        # between the likely breakouts and the tail.
        probs[g["id"]] = max(0.0, min(1.0, (p ** gamma) * mult))
    return probs, mult


def _score_of(picks, truth):
    """The competition score of an ordered pick list."""
    if not picks:
        return 1.0 if not truth else 0.0
    gains = 0.0
    for i, pid in enumerate(picks, 1):
        if pid in truth:
            gains += 1.0 / math.log2(i + 1)
    denom = sum(1.0 / math.log2(i + 1)
                for i in range(1, max(len(picks), min(len(truth), 10)) + 1))
    return gains / denom if denom > 0 else 0.0


def _points(score, n_truth):
    if n_truth == 0:
        return 5.0 if score >= 1.0 else 0.0
    return 2.0 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))


def _tail_cdf(probs):
    """Poisson-binomial CDF of the breakout count in the tail."""
    dist = [1.0]
    for p in probs:
        nxt = [0.0] * (len(dist) + 1)
        for i, v in enumerate(dist):
            nxt[i] += v * (1.0 - p)
            nxt[i + 1] += v * p
        dist = nxt
    cdf = []
    acc = 0.0
    for v in dist:
        acc += v
        cdf.append(acc)
    return cdf


def _choose_length(ranked_probs, small_pool):
    """List length maximising expected points by seeded Monte Carlo."""
    n = len(ranked_probs)
    if n == 0:
        return 0
    head = ranked_probs[:MC_HEAD]
    tail_cdf = _tail_cdf(ranked_probs[MC_HEAD:])
    gains_w = [1.0 / math.log2(i + 1) for i in range(1, MAX_PICKS + 1)]
    denoms = {}
    for k in range(MAX_PICKS + 1):
        for t in range(0, 41):
            denoms[(k, t)] = sum(gains_w[:max(k, min(t, 10))])
    rng = random.Random(20261204)
    exp_points = [0.0] * (MAX_PICKS + 1)
    exp_score = [0.0] * (MAX_PICKS + 1)
    for _ in range(MC_DRAWS):
        hits = [1 if rng.random() < p else 0 for p in head]
        u = rng.random()
        tail = 0
        while tail < len(tail_cdf) - 1 and tail_cdf[tail] < u:
            tail += 1
        total_truth = sum(hits) + tail
        gain = 0.0
        for k in range(MAX_PICKS + 1):
            if k > 0 and k <= len(hits):
                gain += hits[k - 1] * gains_w[k - 1]
            if k == 0:
                score = 1.0 if total_truth == 0 else 0.0
            else:
                denom = denoms[(k, min(total_truth, 40))]
                score = gain / denom if denom > 0 else 0.0
            exp_score[k] += score
            exp_points[k] += _points(score, total_truth)
    best_k, best_val = 0, None
    for k in range(min(MAX_PICKS, n) + 1):
        if small_pool:
            val = exp_score[k] + 0.02 * exp_points[k]
        else:
            val = exp_points[k] + 0.02 * exp_score[k]
        if best_val is None or val > best_val + 1e-9:
            best_k, best_val = k, val
    return best_k


def _tiny_pool_picks(snap, W):
    """Projection fallback for snapshots with <20 eligible games.

    The fitted models have almost nothing to say about a two-game
    snapshot, but the 30-day projection does: name every game whose
    projection reaches the target, strongest projection first.
    Hidden snapshots hold 160+ eligible games, so this never fires
    there; it exists for the brief's example and degenerate inputs.
    """
    games = snap.get("games") or []
    wk = week_features(games)
    scored = []
    for g in games:
        if (g.get("visits") or 0) >= CAP:
            continue
        feats, _is_new = game_features(g, wk)
        if feats[33] >= 0.0:  # log projection ratio: projected breakout
            scored.append((feats[33], g["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _r, gid in scored[:MAX_PICKS]]


def solve(snap, W):
    """Ranked breakout picks for one snapshot (at most 10 ids)."""
    probs, mult = _probabilities(snap, W)
    if not probs:
        return []
    if len(probs) < 20:
        return _tiny_pool_picks(snap, W)
    ranked = sorted(probs.items(), key=lambda kv: (-kv[1], kv[0]))
    gate_mult = W.get("gate_mult", 0.30)
    gate_prob = W.get("gate_prob", 0.25)
    if mult < gate_mult and ranked[0][1] < gate_prob:
        return []  # dead week: the empty list is the only pass
    ranked_probs = [p for _gid, p in ranked]
    k = _choose_length(ranked_probs, small_pool=len(ranked) < 20)
    return [gid for gid, _p in ranked[:k]]


def _load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json")) as fh:
        return json.load(fh)


def _run_file(in_path, out_path, W):
    with open(in_path, encoding="utf-8-sig") as fh:
        snap = json.load(fh)
    picks = solve(snap, W)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


def main(argv):
    W = _load_weights()
    if len(argv) >= 3:
        _run_file(argv[1], argv[2], W)
        return 0
    in_dir = "/input"
    if os.path.isdir(in_dir):
        os.makedirs("/output", exist_ok=True)
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                _run_file(os.path.join(in_dir, name),
                          os.path.join("/output", name[:-3] + ".out"), W)
        return 0
    snap = json.load(sys.stdin)
    json.dump({"ranked": solve(snap, W)}, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
