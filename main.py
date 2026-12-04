#!/usr/bin/env python3
"""Undervisited Radar: predict which under-25,000-visit Roblox games
pass 100,000 visits within 30 days of a snapshot.

Method: 60 hand-built features per game (dip-robust recent level,
spike-trimmed log-linear slopes, spike decay, monotonicity, a 30-day
projection whose growth decays with a staying-power half-life from
favorites share and session length, days-to-breakout, week-drift
features) feed logistic-regression models (global plus new-launch and
established sub-models, blended). A week multiplier from established
games' drift scales the probabilities, with a hard gate that returns
the empty list in dead weeks. The list length maximises expected
hidden points under the 0.2/0.4/0.6 bars, estimated by seeded Monte
Carlo over the top of the pool with an exact Poisson-binomial tail.

Reads /input/<id>.in, writes /output/<id>.out (argv input/output
paths also accepted). Standard library only, deterministic.
"""
import json
import math
import os
import random
import sys

CAP = 25000
TARGET = 100000
HORIZON = 30
SEED = 20261204
DRAWS = 6000
TOP_SAMPLE = 50


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _series(g):
    """The game's 14 daily counts, oldest first, left-padded with
    zeros when a shorter record is given."""
    dv = g.get("daily_visits") or []
    out = []
    for x in dv:
        try:
            out.append(float(x))
        except (TypeError, ValueError):
            out.append(0.0)
    out = out[-14:]
    return [0.0] * (14 - len(out)) + out


def _drift_ratio(dv):
    """Recent level over the opening days for one 14-day series: the
    last 3 days against the first 3. The long contrast is what makes
    a platform-wide slide visible in established games."""
    recent = _mean(dv[-3:])
    opening = _mean(dv[:3])
    if opening <= 0:
        return None
    return recent / opening


def week_features(games):
    """Platform-level signals: established-game drift, eligible-pool
    drift, growth share among eligible games, and the median
    established log-slope. Drift is the median per-game ratio of the
    last 3 days to the first 3, so a few viral games cannot fake a
    platform-wide move."""
    est_ratios, elig_ratios, est_slopes = [], [], []
    elig_total = 0
    elig_growing = 0
    for g in games:
        dv = _series(g)
        r = _drift_ratio(dv)
        if (g.get("visits") or 0) >= CAP:
            if r is not None:
                est_ratios.append(r)
            est_slopes.append(_slope(dv))
        else:
            elig_total += 1
            if r is not None:
                elig_ratios.append(r)
            if _mean(dv[-3:]) > _mean(dv[:3]):
                elig_growing += 1
    drift_est = _median(est_ratios) if est_ratios else (
        _median(elig_ratios) if elig_ratios else 1.0)
    drift_elig = _median(elig_ratios) if elig_ratios else drift_est
    growth_share = elig_growing / elig_total if elig_total else 0.0
    slope_med = _median(est_slopes) if est_slopes else 0.0
    return (drift_est, drift_elig, growth_share, slope_med)

def _slope(dv, lo=0, hi=14, skip=None):
    """Least-squares slope of log1p counts over dv[lo:hi], using
    active (positive) days only; `skip` drops one index (the spike
    day) so a one-day burst cannot tilt the trend."""
    pts = [(i, math.log1p(dv[i])) for i in range(lo, min(hi, len(dv)))
           if dv[i] > 0 and i != skip]
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den <= 0:
        return 0.0
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / den


def _rank_corr(dv, first):
    """Spearman correlation between time and counts over the active
    window starting at index `first`."""
    xs = dv[first:]
    n = len(xs)
    if n < 3:
        return 0.0
    order = sorted(range(n), key=lambda i: xs[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    mt = (n + 1) / 2.0
    mr = _mean(ranks)
    num = sum((t + 1 - mt) * (ranks[t] - mr) for t in range(n))
    den = math.sqrt(sum((t + 1 - mt) ** 2 for t in range(n)) *
                    sum((r - mr) ** 2 for r in ranks))
    return num / den if den > 0 else 0.0


def _project(level, rate, half_life, days=HORIZON):
    """30-day visit sum when daily growth `rate` (log per day) decays
    exponentially with the given half-life scale: the log-level gain
    saturates at rate * half_life."""
    total = 0.0
    cum = 0.0
    for t in range(1, days + 1):
        gain = rate * half_life * (1.0 - math.exp(-t / half_life))
        total += level * math.exp(_clip(gain, -3.0, 6.0))
        cum = total
    return cum


def _days_to_target(visits, level, rate, half_life):
    """First day the projected cumulative visits reach TARGET, or a
    large sentinel when the projection never gets there."""
    cum = float(visits)
    for t in range(1, 121):
        gain = rate * half_life * (1.0 - math.exp(-t / half_life))
        cum += level * math.exp(_clip(gain, -3.0, 6.0))
        if cum >= TARGET:
            return t
    return 121

def game_features(g, wk):
    """60 features for one game plus its new-launch flag. `wk` is the
    week_features tuple for the whole snapshot."""
    dv = _series(g)
    visits = float(g.get("visits") or 0)
    favorites = float(g.get("favorites") or 0)
    session = float(g.get("avg_session_min") or 0)
    age = float(g.get("days_since_release") or 14)

    active_idx = [i for i, x in enumerate(dv) if x > 0]
    act = len(active_idx)
    first = active_idx[0] if active_idx else 13
    is_new = 1.0 if (age <= 7 or act <= 7) else 0.0
    tot14 = sum(dv)
    mx = max(dv) if dv else 0.0
    amax = dv.index(mx) if dv else 13
    med_active = _median([dv[i] for i in active_idx]) if active_idx else 0.0

    last3 = _mean(dv[-3:])
    last7 = _mean(dv[-7:])
    last5 = sorted(dv[-5:])
    trimmed5 = _mean(last5[1:-1]) if len(last5) >= 3 else _mean(last5)
    dip_robust = _mean(last5[1:]) if len(last5) >= 2 else last3
    first3act = _mean([dv[i] for i in active_idx[:3]]) if active_idx else 0.0
    mid = _mean(dv[5:8])
    prev4 = _mean(dv[-7:-3])

    s_all = _slope(dv)
    s_trim = _slope(dv, skip=amax)
    s_post = _slope(dv, lo=amax + 1) if amax < 13 else 0.0
    after = dv[amax + 1:]
    decay = _mean(after) / (mx + 1.0) if after else 1.0

    window = dv[first:]
    inc = sum(1 for a, b in zip(window, window[1:]) if b > a)
    monotonicity = inc / max(1, len(window) - 1)
    run = best_run = 1
    for a, b in zip(window, window[1:]):
        run = run + 1 if b >= a else 1
        best_run = max(best_run, run)
    diffs = [math.log1p(b) - math.log1p(a) for a, b in zip(window, window[1:])]
    vol = math.sqrt(_mean([d * d for d in diffs])) if diffs else 0.0
    dips = sum(1 for x in dv[-7:] if x < 0.5 * med_active) / 7.0

    fav_share = favorites / max(visits, 1.0)
    session_c = min(session, 60.0) / 60.0
    stay = 0.5 * min(fav_share / 0.10, 1.0) + 0.5 * min(session / 30.0, 1.0)

    level = max(dip_robust, 0.0)
    rate = _clip(s_trim, -0.05, 0.35)
    half_life = 3.0 + 25.0 * stay
    proj30 = _project(level, rate, half_life)
    proj_total = visits + proj30
    # Ratios are capped so an extreme projection cannot dominate the
    # linear model through sheer standardised distance.
    proj_ratio = _clip(proj_total / TARGET, 0.0, 3.0)
    pess_ratio = _clip((visits + _project(level, rate, half_life / 2.0)) / TARGET, 0.0, 3.0)
    flat_ratio = _clip((visits + HORIZON * level) / TARGET, 0.0, 3.0)
    days_to = _days_to_target(visits, level, rate, half_life)
    req = max((TARGET - visits) / HORIZON, 1.0)
    level_ratio_raw = level / req
    level_ratio = _clip(level_ratio_raw, 0.0, 3.0)

    drift_est, drift_elig, growth_share, slope_med = wk
    feats = [
        math.log1p(last3), math.log1p(last7), math.log1p(trimmed5),
        math.log1p(_median(dv[-5:])), math.log1p(dip_robust),
        math.log1p(dv[-1]), math.log1p(_mean(dv)),
        s_all, _slope(dv, lo=7), _slope(dv, lo=9), _slope(dv, hi=7),
        s_trim, s_post, s_trim * math.sqrt(act),
        math.log((last3 + 1.0) / (first3act + 1.0)),
        math.log((last3 + 1.0) / (mid + 1.0)),
        math.log((last3 + 1.0) / (prev4 + 1.0)),
        mx / tot14 if tot14 > 0 else 0.0,
        math.log(mx / (med_active + 1.0)),
        (13 - amax) / 14.0, decay, 1.0 if amax >= 11 else 0.0,
        monotonicity, _rank_corr(dv, first),
        best_run / max(1, len(window)), vol, dips,
        math.log1p(age), act / 14.0, is_new,
        math.log1p(dv[first]) if active_idx else 0.0,
        1.0 if age <= 14 else 0.0,
        fav_share, session_c, math.log1p(session), stay,
        fav_share * session_c,
        math.log1p(proj30), proj_ratio,
        _clip(math.log(proj_total / TARGET), -4.0, 2.0),
        1.0 - min(days_to, 60) / 60.0,
        level_ratio, _clip(math.log(level_ratio_raw + 0.01), -4.0, 2.0),
        pess_ratio, flat_ratio,
        visits / CAP, math.log1p(visits),
        _clip(tot14 / max(visits, 1.0), 0.0, 1.0),
        s_trim * stay, level_ratio * stay,
        s_trim * math.log1p(level) / 10.0,
        proj_ratio * min(fav_share * 10.0, 2.0),
        s_all * act / 14.0,
        drift_est, drift_elig, growth_share, slope_med,
        s_trim * (drift_est - 1.0), level_ratio * drift_est,
        proj_ratio * (drift_est - 1.0),
    ]
    return feats, bool(is_new)

GAIN = [1.0 / math.log2(i + 1) for i in range(1, 12)]  # rank 1..11


def _score_of(picks, truth):
    """The competition score: discounted hits over the discounted
    ideal for max(len(picks), min(len(truth), 10)) ranks."""
    if not truth:
        return 1.0 if not picks else 0.0
    earned = sum(GAIN[i] for i, pid in enumerate(picks) if pid in truth)
    denom = sum(GAIN[:max(len(picks), min(len(truth), 10))])
    return earned / denom if denom > 0 else 0.0


def _points(score, n_truth):
    if n_truth == 0:
        return 5.0 if score >= 1.0 else 0.0
    return 2.0 * ((score >= 0.2) + (score >= 0.4) + (score >= 0.6))


def _model_p(model, feats):
    z = model["b"]
    for w, mu, sd, x in zip(model["w"], model["mu"], model["sd"], feats):
        z += w * (x - mu) / sd
    return _sigmoid(z)


def _tail_counts(probs):
    """Exact Poisson-binomial distribution of the breakout count in
    `probs`, capped: returns P(count = c) for c = 0..9 and P(>= 10)."""
    dist = [1.0] + [0.0] * 10
    for p in probs:
        nxt = [0.0] * 11
        for c in range(11):
            if dist[c] == 0.0:
                continue
            nxt[c] += dist[c] * (1.0 - p)
            nxt[min(c + 1, 10)] += dist[c] * p
        dist = nxt
    return dist


DENOM = [sum(GAIN[:m]) for m in range(11)]  # DENOM[m]: ideal gain, m ranks


def _choose_k(probs):
    """List length (0..10) maximising expected hidden points.
    Seeded Monte Carlo samples breakout indicators for the top of
    the pool; the tail beyond the sampled head enters through its
    exact Poisson-binomial count distribution."""
    n = len(probs)
    if n == 0:
        return 0
    head = probs[:TOP_SAMPLE]
    tail = [(c, pc) for c, pc in enumerate(_tail_counts(probs[TOP_SAMPLE:]))
            if pc > 1e-12]
    # Earned-gain thresholds for the 0.2/0.4/0.6 bars, per list
    # length k and capped truth count m = min(n_truth, 10).
    thr = [[(0.2 * DENOM[max(k, m)], 0.4 * DENOM[max(k, m)],
             0.6 * DENOM[max(k, m)]) for m in range(11)] for k in range(11)]
    rng = random.Random(SEED)
    draw = rng.random
    totals = [0.0] * 11
    for _ in range(DRAWS):
        earned = [0.0] * 11
        run = 0.0
        n_head = 0
        for i, p in enumerate(head):
            if draw() < p:
                n_head += 1
                if i < 10:
                    run += GAIN[i]
            if i < 10:
                earned[i + 1] = run
        for k in range(11):
            if k > len(head):
                earned[k] = run
        for c, pc in tail:
            n_truth = n_head + c
            if n_truth == 0:
                totals[0] += pc * 5.0
                continue
            m = n_truth if n_truth < 10 else 10
            for k in range(1, 11):
                e = earned[k]
                t2, t4, t6 = thr[k][m]
                totals[k] += pc * 2.0 * ((e >= t2) + (e >= t4) + (e >= t6))
    best_k, best_v = 0, totals[0]
    for k in range(1, 11):
        if totals[k] > best_v + 1e-9:
            best_k, best_v = k, totals[k]
    return best_k

def solve(snap, W):
    games = snap.get("games") or []
    wk = week_features(games)
    drift = wk[0]
    span = max(float(W.get("mult_span", 0.06)), 1e-6)
    mult = _sigmoid((drift - float(W.get("mult_lo", 0.86))) / span)
    blend = float(W.get("blend", 0.4))
    gamma = float(W.get("gamma", 1.0))
    eligible = [g for g in games if (g.get("visits") or 0) < CAP]
    if not eligible:
        return []
    if len(eligible) < 20:
        # A snapshot this small gives the sub-models and the week
        # context too little to stand on; lean on the global model.
        blend = 0.85
    scored = []
    for g in eligible:
        feats, is_new = game_features(g, wk)
        p_global = _model_p(W["global"], feats)
        p_sub = _model_p(W["new"] if is_new else W["est"], feats)
        p = blend * p_global + (1.0 - blend) * p_sub
        if gamma != 1.0:
            p = p ** gamma
        scored.append((_clip(p * mult, 0.0, 0.999), str(g.get("id"))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [p for p, _ in scored]
    if mult < float(W.get("gate_mult", 0.30)) and \
            probs[0] < float(W.get("gate_prob", 0.25)):
        return []
    k = _choose_k(probs)
    return [gid for _, gid in scored[:k]]


def _fallback(snap):
    """Weight-free ranking by recent level over the daily average a
    breakout needs; only used if the model path fails."""
    games = snap.get("games") or []
    wk = week_features(games)
    rows = []
    for g in games:
        visits = float(g.get("visits") or 0)
        if visits >= CAP:
            continue
        dv = _series(g)
        req = max((TARGET - visits) / HORIZON, 1.0)
        rows.append((_mean(dv[-3:]) / req, str(g.get("id"))))
    rows.sort(key=lambda t: (-t[0], t[1]))
    if wk[0] < 0.90:
        return []
    return [gid for _, gid in rows[:5]]


def _load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "weights.json")) as fh:
        return json.load(fh)


def _run_case(in_path, out_path, W):
    with open(in_path, encoding="utf-8-sig") as fh:
        snap = json.load(fh)
    try:
        picks = solve(snap, W)
    except Exception:
        picks = _fallback(snap)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


def main(argv):
    W = _load_weights()
    if len(argv) >= 3:
        _run_case(argv[1], argv[2], W)
        return 0
    in_dir = argv[1] if len(argv) >= 2 else "/input"
    out_dir = "/output"
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if name.endswith(".in"):
            _run_case(os.path.join(in_dir, name),
                      os.path.join(out_dir, name[:-3] + ".out"), W)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
