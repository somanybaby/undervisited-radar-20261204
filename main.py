import json
import math
import os
import random
import sys


def med(a):
    a = sorted(a)
    n = len(a)
    if n == 0:
        return 0.0
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def slope_fit(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def week_feats(snap):
    games = snap.get("games", [])

    def med_ratio(pool):
        rs = []
        for g in pool:
            dv = g.get("daily_visits", [])
            if len(dv) >= 14:
                w1 = sum(dv[:7])
                w2 = sum(dv[7:14])
                if w1 > 50:
                    rs.append(w2 / w1)
        return (med(rs) if rs else 1.0), rs

    est = [g for g in games if g.get("visits", 0) >= 25000]
    elig = [g for g in games if g.get("visits", 0) < 25000]
    ed, _ = med_ratio(est)
    ld, lrs = med_ratio(elig)
    gs = (sum(1 for r in lrs if r > 1.5) / len(lrs)) if lrs else 0.0
    return {"est_drift": ed, "elig_drift": ld, "grow_share": gs}


def game_feats(g, wk):
    d = [float(x) for x in g.get("daily_visits", [])]
    n = len(d)
    if n == 0:
        d = [0.0]
        n = 1
    V = float(g.get("visits", 0))
    F = float(g.get("favorites", 0))
    S = float(g.get("avg_session_min", 0.0))
    A = float(g.get("days_since_release", n))
    first_nz = next((i for i, x in enumerate(d) if x > 0), n - 1)
    act = d[first_nz:]
    na = len(act)
    l1 = d[-1]
    l3 = sum(d[-3:]) / 3.0
    l7 = sum(d[-7:]) / min(7, n)
    last5 = sorted(d[-5:], reverse=True)
    top3_5 = sum(last5[:3]) / 3.0
    min3 = min(d[-3:])
    mx = max(d)
    argmx = d.index(mx)
    since_spike = (n - 1) - argmx
    xs = list(range(na))
    ys = [math.log(x + 3.0) for x in act]
    sl_all = slope_fit(xs, ys)
    if na >= 5:
        b = sum(ys) / na - sl_all * (sum(xs) / na)
        res = [y - (b + sl_all * x) for x, y in zip(xs, ys)]
        j = max(range(na), key=lambda i: res[i])
        if res[j] > 0.9:
            sl_all = slope_fit([x for i, x in enumerate(xs) if i != j],
                               [y for i, y in enumerate(ys) if i != j])
    if na >= 3:
        b = sum(ys) / na - sl_all * (sum(xs) / na)
        ss_res = sum((y - (b + sl_all * x)) ** 2 for x, y in zip(xs, ys))
        ss_tot = sum((y - sum(ys) / na) ** 2 for y in ys)
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
    else:
        r2 = 0.0
    k = min(7, na)
    xsr = list(range(k))
    ysr = [math.log(x + 3.0) for x in act[-k:]]
    sl_r = slope_fit(xsr, ysr)
    if k >= 5:
        b = sum(ysr) / k - sl_r * (sum(xsr) / k)
        res = [y - (b + sl_r * x) for x, y in zip(xsr, ysr)]
        j = max(range(k), key=lambda i: res[i])
        if res[j] > 0.9:
            sl_r = slope_fit([x for i, x in enumerate(xsr) if i != j],
                             [y for i, y in enumerate(ysr) if i != j])
    if since_spike >= 2:
        seg = d[argmx:]
        post_sl = slope_fit(list(range(len(seg))), [math.log(x + 3.0) for x in seg])
    else:
        post_sl = sl_r
    others = [x for i, x in enumerate(d) if i != argmx]
    spike_mag = mx / (med(others) + 3.0) if others else 1.0
    drop_ratio = l1 / mx if mx > 0 else 1.0
    mono = 0.0
    tr = 0
    for i in range(max(1, n - 6), n):
        tr += 1
        if d[i] >= 0.75 * d[i - 1]:
            mono += 1
    mono = mono / tr if tr else 0.0
    favr = F / max(1.0, V)
    need30 = max(1.0, 100000.0 - V)
    need_day = need30 / 30.0
    if na >= 2:
        ramp = act[-1] / (act[0] + 3.0)
        half = na // 2
        ramp2 = (sum(act[half:]) / max(1, na - half)) / (sum(act[:half]) / max(1, half) + 3.0)
    else:
        ramp = 1.0
        ramp2 = 1.0
    act_mean = sum(act) / max(1, na)
    m0 = math.exp(max(-0.25, min(0.30, sl_r)))
    tau = 5.0 + 60.0 * favr + 0.6 * S
    proj = 0.0
    cur = top3_5
    for t in range(30):
        cur *= 1.0 + (m0 - 1.0) * math.exp(-t / tau)
        proj += cur
    proj_ratio = proj / need30
    m1 = math.exp(max(-0.25, min(0.30, sl_all)))
    proj2 = sum(top3_5 * (m1 ** (t + 1)) for t in range(30)) / need30
    lvl = top3_5 / need_day
    ed = wk["est_drift"]
    ld = wk["elig_drift"]
    gs = wk["grow_share"]
    is_new = 1.0 if A <= 7 else 0.0
    feats = [
        math.log1p(l3), math.log1p(top3_5), math.log1p(l1), math.log1p(min3),
        sl_all, sl_r, sl_r - sl_all, post_sl, r2,
        max(0.0, sl_r - 0.25), max(0.0, 0.05 - sl_r),
        math.log(max(spike_mag, 0.001)), drop_ratio, float(since_spike), mono,
        1.0 if (spike_mag > 3.0 and post_sl < -0.12) else 0.0,
        favr * 10.0, S / 10.0, favr * S, min(3.0, F / (sum(d) + 10.0)),
        math.log1p(A), is_new, math.log1p(act[0]) if act else 0.0,
        math.log(max(ramp, 0.0001)), math.log(max(ramp2, 0.0001)), math.log1p(act_mean),
        math.log1p(V), V / 25000.0, math.log(lvl + 0.01), lvl * sl_r * 10.0,
        math.log1p(proj_ratio), math.log1p(proj2),
        math.log1p(proj_ratio) * favr * 10.0, math.log1p(proj_ratio) * S / 10.0,
        ed, ld, gs, sl_r * ed, math.log1p(proj_ratio) * ld, math.log(lvl + 0.01) * ed,
        float(na), l3 / (l7 + 3.0), mx / (sum(d[-7:]) + 3.0),
        is_new * math.log1p(l3), is_new * math.log(max(ramp, 0.0001)),
    ]
    return feats, (is_new > 0.5 or na <= 7), (sl_r, top3_5, favr, S, need30, V, na, l3)


def extra_feats(g, wk, aux):
    d = [float(x) for x in g.get("daily_visits", [])] or [0.0]
    n = len(d)
    _, top3_5, favr, S, need30, V, na, l3 = aux
    # t_star uses the untrimmed recent slope (matches training features)
    first_nz = next((i for i, x in enumerate(d) if x > 0), n - 1)
    act = d[first_nz:]
    kk = min(7, len(act))
    sl_r = slope_fit(list(range(kk)), [math.log(x + 3.0) for x in act[-kk:]])
    A = float(g.get("days_since_release", n))
    F = float(g.get("favorites", 0))
    m0 = math.exp(max(-0.25, min(0.30, sl_r)))
    tau = 5.0 + 60.0 * favr + 0.6 * S
    cur = top3_5
    acc = 0.0
    t_star = 60.0
    for t in range(60):
        cur *= 1.0 + (m0 - 1.0) * math.exp(-t / tau)
        acc += cur
        if acc >= need30:
            t_star = float(t + 1)
            break
    lvl = top3_5 / (need30 / 30.0)
    ev = min(1.0, (na - 1) / 3.0)
    mx = max(d)
    argmx = d.index(mx)
    others = [x for i, x in enumerate(d) if i != argmx]
    spike_recent = 1.0 if ((n - 1 - argmx) <= 3 and others
                           and mx > 3.0 * (med(others) + 3.0)) else 0.0
    nearcap = (V / 25000.0) * lvl
    up = sum(1 for i in range(max(1, n - 4), n) if d[i] > d[i - 1])
    return [
        math.log(t_star + 1.0), 1.0 if t_star <= 30 else 0.0,
        nearcap, lvl * (1.0 + V / 25000.0),
        ev, ev * math.log1p(l3), (1.0 - ev) * math.log1p(l3),
        spike_recent, float(up),
        math.log1p(top3_5) * wk["est_drift"],
        favr * min(1.0, A / 30.0) * 10.0,
        sl_r * ev, sl_r * (1.0 - ev),
    ]


def sigmoid(z):
    if z < -30:
        return 0.0
    if z > 30:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))


def lr_predict(model, x):
    w = model["w"]
    mu = model["mu"]
    sd = model["sd"]
    z = model["b"]
    for i in range(len(w)):
        z += w[i] * (x[i] - mu[i]) / sd[i]
    return sigmoid(z)


def week_mult(wk, wm):
    a, b, c, dd = wm
    s1 = min(1.0, max(0.03, (wk["est_drift"] - a) / b))
    s2 = min(1.0, max(0.03, (wk["elig_drift"] - c) / dd))
    return s1 * s2


W = [1.0 / math.log2(i + 2) for i in range(10)]
D = [sum(W[:m]) for m in range(11)]
BARS = (0.2, 0.4, 0.6)


def choose_picks(ps, ids):
    # ps: probabilities aligned with ids; returns ranked picks maximizing
    # expected hidden points by seeded Monte Carlo (deterministic).
    n = len(ps)
    if n == 0:
        return []
    order = sorted(range(n), key=lambda i: -ps[i])
    if n < 20:
        # small-pool fallback: maximize expected score directly
        mu_t = sum(ps)
        m_t = int(min(10, max(0, round(mu_t))))
        best_k, best_e = 0, 0.0
        for k in range(1, min(10, n) + 1):
            num = sum(ps[order[i]] * W[i] for i in range(k))
            den = D[max(k, m_t)]
            e = num / den if den > 0 else 0.0
            if e > best_e:
                best_e, best_k = e, k
        if best_e < 0.05:
            return []
        return [ids[order[i]] for i in range(best_k)]
    rng = random.Random(12345)
    nsim = 2500
    # draws[sim] = list of hit weights in rank order (only first 10 ranks matter)
    tcounts = []
    cum_hits = []  # per sim: cumulative weighted hits for k=1..10
    ranked_p = [ps[order[i]] for i in range(n)]
    for _ in range(nsim):
        tc = 0
        ch = []
        run = 0.0
        for i in range(n):
            hit = 1 if rng.random() < ranked_p[i] else 0
            tc += hit
            if i < 10:
                run += hit * W[i]
                ch.append(run)
        tcounts.append(tc)
        cum_hits.append(ch)
    best_k, best_v = 0, -1.0
    for k in range(0, 11):
        tot = 0.0
        for s in range(nsim):
            tc = tcounts[s]
            if tc == 0:
                tot += 5.0 if k == 0 else 0.0
            elif k == 0:
                tot += 0.0
            else:
                m = max(k, min(tc, 10))
                sc = cum_hits[s][k - 1] / D[m]
                tot += 6.0 * sum(1 for b in BARS if sc >= b) / 3.0
        v = tot / nsim
        if v > best_v:
            best_v, best_k = v, k
    return [ids[order[i]] for i in range(best_k)]


def solve(snap, weights):
    wk = week_feats(snap)
    wm = week_mult(wk, weights["wm"])
    blend = weights["blend"]
    games = snap.get("games", [])
    n_elig = sum(1 for g in games if g.get("visits", 0) < 25000)
    if n_elig < 20:
        # Tiny snapshots (e.g. the brief's worked example): sub-model
        # probabilities are unreliable with so little week context,
        # so fall back to an even global/sub-model blend.
        blend = 0.5
    ids = []
    ps = []
    for g in games:
        if g.get("visits", 0) >= 25000:
            continue
        feats, is_new, aux = game_feats(g, wk)
        feats = feats + extra_feats(g, wk, aux)
        pa = lr_predict(weights["all"], feats)
        if is_new:
            p = blend * lr_predict(weights["new"], feats) + (1.0 - blend) * pa
        else:
            p = blend * lr_predict(weights["est"], feats) + (1.0 - blend) * pa
        p = min(0.999, max(0.0, p * wm))
        ids.append(g["id"])
        ps.append(p)
    return choose_picks(ps, ids)


def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "weights.json"), "weights.json"):
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError("weights.json")


def run_one(in_path, out_path, weights):
    with open(in_path, "r", encoding="utf-8-sig") as f:
        snap = json.load(f)
    picks = solve(snap, weights)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ranked": picks}, f)


def main():
    weights = load_weights()
    args = sys.argv[1:]
    if len(args) >= 2:
        run_one(args[0], args[1], weights)
        return
    if os.path.isdir("/input"):
        os.makedirs("/output", exist_ok=True)
        names = sorted(x for x in os.listdir("/input") if x.endswith(".in"))
        for name in names:
            stem = name[:-3]
            run_one(os.path.join("/input", name),
                    os.path.join("/output", stem + ".out"), weights)
        return
    data = sys.stdin.read()
    snap = json.loads(data)
    picks = solve(snap, weights)
    sys.stdout.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
