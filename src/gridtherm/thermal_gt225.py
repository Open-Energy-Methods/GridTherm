"""GT-225. Rate envelope for the historical ranked dispatch policy."""

import numpy as np
from numba import njit
from .cigre_reliability_refine import (
    K_MAX,
    HOT_MAX,
    OIL_MAX,
    ETA,
    EMAX,
    PMAX,
    SMAX,
    DEMAND,
    flow,
    select_allocation,
)


@njit(cache=True)
def initial(gains, a):
    return (
        a + gains[:, 0] * 60 * ((1 + 8.67 * 0.55**2) / 9.67) ** 0.8,
        gains[:, 1] * 1.1 * 16.4 * 0.55**1.6,
    )


@njit(cache=True)
def thermal(o, g, k, a, on, oil_gain, grad_gain):
    eo = a + oil_gain * 60 * ((1 + 8.67 * k * k) / 9.67) ** 0.8 if on else a
    eg = grad_gain * 1.1 * 16.4 * k**1.6 if on else 0.0
    po = o
    pg = g
    oil = o
    hot = o + g
    ao = np.exp(-15 / (135.0 if eo >= o else 225.0))
    ag = np.exp(-15 / (6.0 if eg >= g else 10.0))
    for j in range(4):
        no = eo + (po - eo) * ao
        ng = eg + (pg - eg) * ag
        oil = max(oil, no)
        hot = max(hot, max(po, no) + max(pg, ng))
        po = no
        pg = ng
    return po, pg, oil, hot


@njit(cache=True)
def cap(o, g, a, on, dyn, oil_gain, grad_gain):
    if not on:
        return 0.0
    hi = K_MAX if dyn else 1.0
    lo = 0.0
    _, _, oo, hh = thermal(o, g, hi, a, on, oil_gain, grad_gain)
    if oo <= OIL_MAX - 1e-5 and hh <= HOT_MAX - 1e-5:
        return hi
    for i in range(17):
        mid = (lo + hi) / 2
        _, _, oo, hh = thermal(o, g, mid, a, on, oil_gain, grad_gain)
        if oo <= OIL_MAX - 1e-5 and hh <= HOT_MAX - 1e-5:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True)
def dispatch(
    gains,
    amb,
    load,
    renew,
    idx,
    Z,
    C,
    w,
    offset,
    limit,
    conn,
    av,
    dyn,
    der,
    buses,
    warm,
    extra,
    bus_extra,
    firm,
    ranked=True,
    reactive=False,
):
    n = len(amb)
    out = np.zeros((n, 18))
    saved = np.zeros((n, 14), np.complex128)
    soc = np.zeros(2)
    o, g = initial(gains, amb[0])
    loads = np.zeros((n, 2))
    for h in range(n):
        j = idx[h]
        co = conn[j]
        lim = limit[j].copy()
        for a in range(2):
            lim[2 * a : 2 * a + 2] = cap(
                o[a], g[a], amb[h], av[j, a], dyn, gains[a, 0], gains[a, 1]
            )
        req = load[h].copy()
        req[bus_extra] += extra * (1 + 1j * 0.25)
        d = req * co
        rr = renew[h] * co if der else np.zeros(14)
        inj = -rr.astype(np.complex128)
        ch = np.zeros(2)
        dis = np.zeros(2)
        firmuse = 0.0
        qinv = np.zeros(2)
        if firm > 0 and co[bus_extra]:
            firmuse = min(firm, d[bus_extra].real)
            inj[bus_extra] -= firmuse
        f, served, k, mn, mx, ok = select_allocation(
            d, inj, Z[j], C[j], w[j], offset[j], lim, co, ranked
        )
        if not ok:
            rr[:] = 0
            inj[:] = 0
            firmuse = 0.0
            f, served, k, mn, mx, ok = select_allocation(
                d, inj, Z[j], C[j], w[j], offset[j], lim, co, ranked
            )
        if buses[0] >= 0:
            trial = inj.copy()
            if f < 1 - 1e-9:
                for a in range(2):
                    if co[buses[a]]:
                        dis[a] = min(PMAX, soc[a] * ETA)
                        trial[buses[a]] -= dis[a]
                ff, ss, kk, mm, xx, good = select_allocation(
                    d, trial, Z[j], C[j], w[j], offset[j], lim, co, ranked
                )
                if good and ff > f + 1e-9:
                    f = ff
                    served = ss
                    k = kk
                    mn = mm
                    mx = xx
                    inj = trial
                else:
                    dis[:] = 0
            elif req.real.sum() < 0.8 * DEMAND.real.sum():
                for a in range(2):
                    if co[buses[a]]:
                        ch[a] = min(PMAX, (EMAX - soc[a]) / ETA)
                        trial[buses[a]] += ch[a]
                good, kk, mm, xx, v = flow(
                    d + trial, Z[j], C[j], w[j], offset[j], lim, co
                )
                if good:
                    k = kk
                    mn = mm
                    mx = xx
                    inj = trial
                else:
                    ch[:] = 0
        # Trial reactive injections are allowed even at zero SOC; only when
        # energized. For a battery already discharging, preserve P and cap Q
        # using its actual apparent-power rating. Do not mix with charging.
        if reactive and buses[0] >= 0 and f < 1 - 1e-9 and ch.sum() < 1e-9:
            for sign in (1.0, -1.0):
                trial = inj.copy()
                qtrial = np.zeros(2)
                for a in range(2):
                    if co[buses[a]]:
                        qtrial[a] = sign * np.sqrt(max(0.0, SMAX**2 - dis[a] ** 2))
                        trial[buses[a]] -= 1j * (qtrial[a] - qinv[a])
                ff, ss, kk, mm, xx, good = select_allocation(
                    d, trial, Z[j], C[j], w[j], offset[j], lim, co, ranked
                )
                if good and ff > f + 1e-9:
                    f = ff
                    served = ss
                    k = kk
                    mn = mm
                    mx = xx
                    inj = trial
                    qinv = qtrial
        soc += ETA * ch - dis / ETA
        peak_o = -100.0
        peak_h = -100.0
        for a in range(2):
            loads[h, a] = max(k[2 * a], k[2 * a + 1])
            o[a], g[a], oo, hh = thermal(
                o[a],
                g[a],
                max(k[2 * a], k[2 * a + 1]),
                amb[h],
                av[j, a],
                gains[a, 0],
                gains[a, 1],
            )
            peak_o = max(peak_o, oo)
            peak_h = max(peak_h, hh)
        saved[h] = served + inj
        bad = (
            not ok
            or peak_o > OIL_MAX + 1e-7
            or peak_h > HOT_MAX + 1e-7
            or np.min(soc) < -1e-7
            or np.max(soc) > EMAX + 1e-7
        )
        ens = req.real.sum() - served.real.sum()
        out[h] = np.array(
            [
                max(0.0, ens),
                peak_o,
                peak_h,
                mn,
                mx,
                rr.sum(),
                ch.sum(),
                dis.sum(),
                soc.sum(),
                1.0 if bad else 0.0,
                f,
                max(k[:4]),
                max(k[4:] / limit[j, 4:]),
                lim[0],
                lim[2],
                qinv[0],
                qinv[1],
                max(np.sqrt((ch - dis) ** 2 + qinv**2)),
            ]
        )
    if np.any(out[:warm, 9] > 0):
        raise RuntimeError("warm-up physical violation")
    return out, saved, loads


@njit(cache=True)
def physical(a, k, on, params, warm, controller):
    """Continuous maxima and state mismatch for hourly constant inputs.
    Columns per transformer are oil and gradient gains, then time constants (min).
    controller 0 uses fixed time constants, 1 uses the interval envelope.
    """
    if (
        params.shape != (2, 4)
        or not np.isfinite(params).all()
        or warm < 0
        or warm >= len(a)
        or controller not in (0, 1)
    ):
        raise ValueError("invalid replay")
    for j in range(2):
        if not (
            params[j, 0] > 0 and params[j, 1] > 0 and params[j, 2] > params[j, 3] > 0
        ):
            raise ValueError("invalid plant parameters")
    o, g = initial(params, a[0])
    ref = np.array([[1.08, 1.10], [1.08, 1.10]])
    u, v = initial(ref, a[0])
    # oil peak, hot peak, signed maximum end-state underprediction, cooling error, hot violation duration proxy
    out = np.zeros((len(a) - warm, 6))
    for h in range(len(a)):
        oil = hot = under = cooling = -1e9
        excess = 0.0
        count = 0
        for j in range(2):
            b = k[h, j]
            rise = 60 * ((1 + 8.67 * b * b) / 9.67) ** 0.8 if on[h, j] else 0.0
            grad = 1.1 * 16.4 * b**1.6 if on[h, j] else 0.0
            eo = a[h] + params[j, 0] * rise
            eg = params[j, 1] * grad
            to = params[j, 2]
            tg = params[j, 3]
            x = o[j] - eo
            y = g[j] - eg
            no = eo + x * np.exp(-60 / to)
            ng = eg + y * np.exp(-60 / tg)
            peak = max(o[j] + g[j], no + ng)
            if x * y < 0:
                t = np.log(-y * to / (x * tg)) / (1 / tg - 1 / to)
                if 0 < t < 60:
                    peak = max(
                        peak, eo + eg + x * np.exp(-t / to) + y * np.exp(-t / tg)
                    )
            oil = max(oil, o[j], no)
            hot = max(hot, peak)
            ro = a[h] + 1.08 * rise
            rg = 1.10 * grad
            tau_o = (135.0 if ro >= u[j] else 225.0) if controller else 180.0
            tau_g = (6.0 if rg >= v[j] else 10.0) if controller else 8.0
            u[j] = ro + (u[j] - ro) * np.exp(-60 / tau_o)
            v[j] = rg + (v[j] - rg) * np.exp(-60 / tau_g)
            err = no + ng - u[j] - v[j]
            under = max(under, err)
            if x > 0:
                cooling = max(cooling, err)
                count += 1
            excess = max(excess, no - u[j], ng - v[j])
            o[j], g[j] = no, ng
        if h >= warm:
            out[h - warm, 0] = oil
            out[h - warm, 1] = hot
            out[h - warm, 2] = under
            out[h - warm, 3] = max(0.0, cooling)
            out[h - warm, 4] = excess
            out[h - warm, 5] = count
    return out


def scenarios(rep, n=16):
    """Matched marginal samples; dependence changes only via permutations."""
    upper = np.tile([1.08, 1.1, 180.0, 8.0], (2, 1))
    yield "reference", 0, upper
    for name, rates in [
        ("fast", (135, 6)),
        ("slow", (225, 10)),
        ("fast_oil", (135, 10)),
        ("slow_oil", (225, 6)),
    ]:
        p = upper.copy()
        p[:, 2:] = rates
        yield name, 0, p
    rng = np.random.default_rng([225009, rep])
    values = (np.arange(n)[:, None, None] + rng.random((n, 2, 4))) / n
    values = values * [0.16, 0.2, 90.0, 4.0] + [0.92, 0.9, 135.0, 6.0]
    for mode in ("independent", "high_fast", "high_slow"):
        p = np.empty_like(values)
        for j in range(2):
            order = rng.permutation(n)
            for i in range(4):
                ranks = (
                    rng.permutation(n)
                    if mode == "independent"
                    else (n - 1 - order if mode == "high_fast" and i >= 2 else order)
                )
                p[:, j, i] = values[ranks, j, i]
        for draw in range(n):
            yield mode, draw, p[draw].copy()
