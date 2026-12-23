"""GT-228: mode-relaxed, repaired and certified AC-MPC dispatch.

Historical GT-227 source remains frozen. Shared certificates are reused verbatim.
"""
from itertools import product
import numpy as np
from .cigre_der import SparseLP, BUS, ETA, TASKMAX, TASK_TAN, ANG, COS, Policy
from .cigre_mv import DEMAND, circuit, check, solve
from .cigre_gt227 import (signed_bounds, certify, Rating, causal_forecast,
                          upper_initial, update_upper, decide as legacy_decide)
from .thermal_gt226 import plant
from .network_dispatch import KNOTS, secants, steady_rises, K_MAX, HOT_MAX, OIL_MAX

def make_plan(
    demand,
    renew,
    tops,
    ambient,
    state,
    soc0,
    remaining,
    hour,
    policy,
    anchors=None,
    radius=0.035,
    *,
    power,
    energy,
    inverter,
    reserve,
    robust=True,
    margin=1.0,
    terminal_hour=None,
    storage_mask=None,
    adaptive=True,
):
    N = len(tops)
    lp = SparseLP()
    shape = (N, 2)
    hours = (hour + np.arange(N)) % 24
    con = np.array([np.isin(np.arange(1, 15), circuit(t).ids) for t in tops])
    bc = con[:, BUS]
    f = lp.var((N, 14), hi=con, cost=-demand.real)
    g = lp.var((N, 14), hi=renew * con if policy.der else 0.0, cost=-0.002)
    normal = np.array([all(t.transformers) and not t.failed_lines for t in tops])
    charge_mode = (demand.real.sum(1) < 0.82 * DEMAND.real.sum()) & normal
    if terminal_hour is not None:
        charge_mode &= hour + np.arange(N) < terminal_hour - 6
    if adaptive:
        charge_mask = np.ones(shape, bool)
        discharge_mask = np.ones(shape, bool)
        if storage_mask is not None:
            charge_mask = storage_mask == 1
            discharge_mask = storage_mask == -1
        if terminal_hour is not None:
            charge_mask &= (hour + np.arange(N) < terminal_hour - 6)[:, None]
    else:
        charge_mask = charge_mode[:, None]
        discharge_mask = ~charge_mask
    ch = lp.var(
        shape,
        hi=power * bc * charge_mask if policy.storage else 0.0,
        cost=0.006,
    )
    dis = lp.var(
        shape,
        hi=power * bc * discharge_mask if policy.storage else 0.0,
        cost=0.006,
    )
    q = lp.var(
        shape,
        lo=-inverter * bc if policy.reactive else 0.0,
        hi=inverter * bc if policy.reactive else 0.0,
    )
    aq = lp.var(shape, hi=inverter * bc if policy.reactive else 0.0, cost=0.0003)
    soc = lp.var(shape, hi=energy if policy.storage else 0.0)
    allowed = (
        ((hours >= 8) & (hours < 22))
        if policy.shift
        else ((hours >= 17) & (hours < 19))
    )
    flex = lp.var(shape, hi=TASKMAX * bc * allowed[:, None], cost=-1.00001)
    k = lp.var(
        shape,
        hi=np.array([t.transformers for t in tops])
        * (K_MAX if policy.dynamic else 1.0),
        cost=1e-5,
    )
    ro = lp.var(shape, cost=1e-7)
    rg = lp.var(shape, cost=1e-7)
    oil = lp.var((4 * N + 1, 2), lo=-100.0, hi=OIL_MAX - margin - 1e-4)
    grad = lp.var((4 * N + 1, 2), hi=150.0)
    mo, bo = secants(1.08 * steady_rises(KNOTS)[0])
    mg, bg = secants(1.10 * steady_rises(KNOTS)[1])
    rates = ((135.0, 225.0), (6.0, 10.0)) if robust else ((180.0,), (8.0,))
    for j in range(2):
        lp.row([(oil[0, j], 1.0)], state[j, 0], True)
        lp.row([(grad[0, j], 1.0)], state[j, 1], True)
        lp.row([(flex[t, j], 1.0) for t in range(N)], remaining[j])
        lp.c[soc[-1, j]] -= reserve
    for t, top in enumerate(tops):
        c = circuit(top)
        idx = c.ids - 1
        n = len(idx)
        anchor = np.zeros(14, complex) if anchors is None else anchors[t]
        if n:
            x = lp.var((2 * n,), lo=-60.0, hi=60.0)
            u = lp.var((2 * n,), hi=60.0, cost=1e-7)
            A, b, K = signed_bounds(top, anchor, radius)
            lp.block(A, np.r_[x, u], b, k[t], K)
            for i, j in enumerate(idx):
                rp = [(x[i], 1.0), (f[t, j], -demand[t, j].real), (g[t, j], 1.0)]
                rq = [(x[n + i], 1.0), (f[t, j], -demand[t, j].imag)]
                if j in BUS:
                    z = int(np.flatnonzero(BUS == j)[0])
                    rp += [(ch[t, z], -1.0), (dis[t, z], 1.0), (flex[t, z], -1.0)]
                    rq += [(q[t, z], 1.0), (flex[t, z], -TASK_TAN)]
                lp.row(rp, -anchor[j].real, True)
                lp.row(rq, -anchor[j].imag, True)
        for j, av in enumerate(top.transformers):
            eq = [(soc[t, j], 1.0), (ch[t, j], -ETA), (dis[t, j], 1 / ETA)]
            if t:
                eq.append((soc[t - 1, j], -1.0))
            lp.row(eq, 0.0 if t else soc0[j], True)
            lp.row([(q[t, j], 1.0), (aq[t, j], -1.0)], 0.0)
            lp.row([(q[t, j], -1.0), (aq[t, j], -1.0)], 0.0)
            for th in ANG:
                lp.row(
                    [
                        (ch[t, j], np.cos(th)),
                        (dis[t, j], -np.cos(th)),
                        (q[t, j], np.sin(th)),
                    ],
                    inverter * COS,
                )
            if av:
                for m, b0 in zip(mo, bo):
                    lp.row([(k[t, j], m), (ro[t, j], -1.0)], -b0)
                for m, b0 in zip(mg, bg):
                    lp.row([(k[t, j], m), (rg[t, j], -1.0)], -b0)
            else:
                lp.row([(ro[t, j], 1.0)], 0.0, True)
                lp.row([(rg[t, j], 1.0)], 0.0, True)
            for z in range(4 * t, 4 * t + 4):
                # Maximum of the fast and slow transitions is convex in
                # current state and equilibrium. Bound both affine branches.
                for tau in rates[0]:
                    b = np.exp(-15 / tau)
                    lp.row(
                        [(oil[z, j], b), (ro[t, j], 1 - b), (oil[z + 1, j], -1.0)],
                        -(1 - b) * ambient[t],
                    )
                for tau in rates[1]:
                    b = np.exp(-15 / tau)
                    lp.row(
                        [(grad[z, j], b), (rg[t, j], 1 - b), (grad[z + 1, j], -1.0)],
                        0.0,
                    )
                for a, b0 in product((z, z + 1), repeat=2):
                    lp.row(
                        [(oil[a, j], 1.0), (grad[b0, j], 1.0)], HOT_MAX - margin - 1e-4
                    )
    # From hour 42, ensure every subsequent step can reach empty by hour 48.
    if terminal_hour is not None:
        for t in range(N):
            for j in range(2):
                lp.row(
                    [(soc[t, j], 1.0)],
                    max(0, terminal_hour - 1 - hour - t) * power / ETA,
                )
    x = lp.solve()
    out = {
        name: x[ids]
        for name, ids in [
            ("f", f),
            ("g", g),
            ("ch", ch),
            ("dis", dis),
            ("q", q),
            ("soc", soc),
            ("flex", flex),
            ("k", k),
            ("oil_bound", oil),
            ("grad_bound", grad),
        ]
    }
    out["s"] = demand * out["f"] - out["g"]
    out["s"][:, BUS] += (
        out["ch"] - out["dis"] + out["flex"] + 1j * (TASK_TAN * out["flex"] - out["q"])
    )
    out["score"] = float(
        np.sum(demand.real * out["f"])
        + 1.00001 * out["flex"].sum()
        + 0.002 * out["g"].sum()
        - 0.006 * (out["ch"] + out["dis"]).sum()
        - 0.0003 * abs(out["q"]).sum()
        + reserve * out["soc"][-1].sum()
    )
    return out


def certified_plan(d, g, tops, a, state, soc, h, rating, margin, terminal_hour,
                   anchors, radius):
    kw = dict(power=rating.power, energy=rating.energy, inverter=rating.inverter,
              reserve=rating.reserve, robust=True, margin=margin,
              terminal_hour=terminal_hour, radius=radius, anchors=anchors)
    args = (d, g, tops, a, state, soc, np.zeros(2), h, Policy("gt228", shift=False))
    p = make_plan(*args, **kw)
    repaired = False
    if np.any((p["ch"] > 1e-7) & (p["dis"] > 1e-7)):
        # Relaxation supplies only a mode proposal; re-solve with one mode
        # per bus/hour. The relaxation itself is never executed if invalid.
        mask = np.where(p["ch"] >= p["dis"], 1, -1)
        p = make_plan(*args, storage_mask=mask, **kw)
        repaired = True
    c = certify(p, tops, a, state, soc, rating, True, margin)
    return p, c, repaired


def decide(d, g, tops, a, state, soc, h, rating, robust=True, margin=1.0,
           terminal_hour=None, adaptive=True):
    if not adaptive:
        return legacy_decide(d, g, tops, a, state, soc, h, rating, robust,
                             margin, terminal_hour, refine=True)
    if not robust or not 0 <= margin <= 10:
        raise ValueError("invalid adaptive controller configuration")
    for n in dict.fromkeys([len(tops), 1]):
        args = (d[:n], g[:n], tops[:n], a[:n], state, soc, h,
                rating, margin, terminal_hour)
        try:
            p, c, r = certified_plan(*args, anchors=None, radius=0.16)
        except RuntimeError:
            if n == 1:
                raise
            continue
        tag = "base" if n == len(tops) else "shortened"
        if r:
            tag += "_repair"
        try:
            x, xc, xr = certified_plan(*args, anchors=p["s"], radius=0.025)
            if x["score"] > p["score"] + 1e-7:
                return x, xc, tag + ("_repair" if xr else "") + "_refined"
        except RuntimeError:
            pass
        return p, c, tag
    raise RuntimeError("no certified plan")


def replay_mpc(
    d, g, tops, a, sensor, mode, margin=1.0, warm=24, horizon=3, terminal_hour=None,
    prefix=None, checkpoint=None,
):
    from time import perf_counter

    if mode not in ("adaptive_low", "adaptive", "reserve_only", "refined") or not 1 <= horizon <= 24:
        raise ValueError("invalid controller or horizon")
    params, offset, bias, noise, lat = sensor
    state = upper_initial(a[0])
    true = np.tile([0.0, 0.0], (2, 1))
    true[:, 0] = a[0] + params[:, 0] * steady_rises(0.55)[0] + offset[:, 0]
    true[:, 1] = params[:, 1] * steady_rises(0.55)[1] + offset[:, 1]
    truth = [true.copy()]
    history = []
    last = np.full(2, -1)
    soc = np.zeros(2)
    rows = []
    rating = Rating(reserve=0.75 if mode in ("adaptive", "reserve_only") else 0.05)
    # Resume ONLY from this same scenario/configuration's verified checkpoint.
    # Reconstruct the controller's causal history and latest delivered stamps.
    if prefix is not None:
        rows = [dict(r) for r in prefix]
        if len(rows) > len(a) or any(r["h"] != i or r["mode"] != mode
                                    for i,r in enumerate(rows)):
            raise ValueError("invalid checkpoint prefix")
        for i,r in enumerate(rows):
            history.append((a[i],tops[i].transformers,
                            np.array([r["curr0"],r["curr1"]])))
            truth.append(np.array([[r[f"true_oil{j}"],r[f"true_grad{j}"]]
                                   for j in range(2)]))
            stamp = np.where(lat[i] >= 0, i-lat[i], -1)
            last = np.maximum(last,stamp)
        if rows:
            r=rows[-1]
            true=truth[-1].copy()
            state=np.array([[r[f"upper_oil{j}"],r[f"upper_grad{j}"]]
                            for j in range(2)])
            soc=np.array([r["soc0"],r["soc1"]])
    for h in range(len(rows),len(a)):
        start = perf_counter()
        # Every variant receives identical timestamped observation rules.
        if mode in ("adaptive", "adaptive_low", "reserve_only", "refined"):
            stamps = np.where(lat[h] >= 0, h - lat[h], -1)
            measurements = np.zeros((2, 2))
            for j, s in enumerate(stamps):
                if s >= 0:
                    measurements[j] = truth[s][j] + bias[j] + noise[s, j]
            state, last = update_upper(state, history, measurements, stamps, last, h)
        pre = max(0.0, float(np.max(true - state)))
        n = min(horizon, len(a) - h)
        p, c, status = decide(
            *causal_forecast(d, g, tops, a, h, n),
            state,
            soc,
            h,
            rating,
            True,
            margin,
            terminal_hour,
            adaptive=mode in ("adaptive", "adaptive_low"),
        )
        r, o, hot, after = c[0]
        used = np.array([max(r["current"][2 * j : 2 * j + 2]) for j in range(2)])
        history.append((a[h], tops[h].transformers, used))
        oil = []
        hp = []
        for j, on in enumerate(tops[h].transformers):
            x, y, o1, h1 = plant(*true[j], used[j], a[h], on, params[j])
            true[j] = [x, y]
            oil.append(o1)
            hp.append(h1)
        truth.append(true.copy())
        ub = max(0.0, float(np.max(true - after)))
        state = after.copy()
        soc = p["soc"][0].copy()
        fixed = solve(p["s"][0], tops[h], "fixed")
        diff = max(abs(r["v"] - fixed["v"]))
        if not fixed["ok"] or diff > 1e-7 or r["balance"] > 1e-6:
            raise RuntimeError("electrical replay mismatch")
        if (
            pre > 1e-7
            or ub > 1e-7
            or max(hp) > HOT_MAX - margin + 1e-7
            or max(oil) > OIL_MAX - margin + 1e-7
        ):
            raise RuntimeError("thermal bound failed")
        row = dict(
            h=h,
            mode=mode,
            score=h >= warm,
            gate_legacy=bool(d[h].real.sum() < 0.82 * DEMAND.real.sum() and all(tops[h].transformers) and not tops[h].failed_lines),
            renew_used=p["g"][0].sum(),
            demand=d[h].real.sum(),
            ens=float(d[h].real @ (1 - p["f"][0])),
            oil=max(oil),
            hot=max(hp),
            over=max(oil) > OIL_MAX + 1e-7 or max(hp) > HOT_MAX + 1e-7,
            over_margin=max(oil) > OIL_MAX - margin + 1e-7
            or max(hp) > HOT_MAX - margin + 1e-7,
            ctrl_hot=hot,
            ctrl_oil=o,
            pre_under=pre,
            post_under=ub,
            vdiff=diff,
            balance=r["balance"],
            soc=soc.sum(),
            charge=p["ch"][0].sum(),
            discharge=p["dis"][0].sum(),
            status=status,
            seconds=perf_counter() - start,
        )
        for j in range(2):
            for name in ("ch", "dis", "q", "soc", "k"):
                row[f"{name if name != 'q' else 'qbat'}{j}"] = p[name][0, j]
            row[f"curr{j}"] = used[j]
            row[f"true_oil{j}"], row[f"true_grad{j}"] = true[j]
            row[f"upper_oil{j}"], row[f"upper_grad{j}"] = state[j]
        for j, z in enumerate(p["s"][0]):
            row[f"p{j+1}"], row[f"q{j+1}"] = z.real, z.imag
        rows.append(row)
        if checkpoint is not None and (len(rows)%168==0 or len(rows)==len(a)):
            checkpoint(rows)
    return rows
