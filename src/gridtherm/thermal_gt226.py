"""GT-226. Causal bounded-error temperature observation."""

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
def cap(o, g, a, on, dyn, oil_gain, grad_gain, margin):
    if not on:
        return 0.0
    hi = K_MAX if dyn else 1.0
    lo = 0.0
    _, _, oo, hh = thermal(o, g, hi, a, on, oil_gain, grad_gain)
    if oo <= OIL_MAX - margin - 1e-5 and hh <= HOT_MAX - margin - 1e-5:
        return hi
    for i in range(17):
        mid = (lo + hi) / 2
        _, _, oo, hh = thermal(o, g, mid, a, on, oil_gain, grad_gain)
        if oo <= OIL_MAX - margin - 1e-5 and hh <= HOT_MAX - margin - 1e-5:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=True)
def dispatch(
    gains,
    params,
    offset0,
    bias,
    noise,
    latency,
    policy,
    margin,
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
    truth = np.zeros((n + 1, 2, 2))
    to, tg = initial(params, amb[0])
    truth[0, :, 0] = to + offset0[:, 0]
    truth[0, :, 1] = tg + offset0[:, 1]
    # The initial bound is shared by all policies.
    o += 5.0
    g += 2.0
    telemetry = np.zeros((n, 11))
    telemetry[:, :2] = -1e9
    delivered = np.zeros(2, np.int64)
    delivered[:] = -1
    for h in range(n):
        j = idx[h]
        co = conn[j]
        lim = limit[j].copy()
        for a in range(2):
            # Each supplied latency is -1 (missing) or a known sample age.
            # Out-of-order/duplicate observations must not be used twice.
            stamp = h - latency[h, a]
            updated = False
            if policy and latency[h, a] >= 0 and stamp >= 0 and stamp > delivered[a]:
                delivered[a] = stamp
                obs = truth[stamp, a] + bias[a] + noise[stamp, a]
                # gradient is a hypothetical directly available state estimate.
                # Apply known measurement error bound only in interval observer.
                allowance = 2.0 if policy == 2 else 0.0
                u = obs[0] + allowance
                v = max(0.0, obs[1] + allowance)
                for past in range(stamp, h):
                    u, v, _, _ = thermal(
                        u,
                        v,
                        loads[past, a],
                        amb[past],
                        av[idx[past], a],
                        gains[a, 0],
                        gains[a, 1],
                    )
                o[a] = min(o[a], u)
                g[a] = min(g[a], v)
                updated = True
            telemetry[h, 6 + a] = int(updated)
            telemetry[h, 8 + a] = h - delivered[a] if delivered[a] >= 0 else h + 1
            telemetry[h, 10] = max(
                telemetry[h, 10], truth[h, a, 0] - o[a], truth[h, a, 1] - g[a]
            )
            lim[2 * a : 2 * a + 2] = cap(
                o[a], g[a], amb[h], av[j, a], dyn, gains[a, 0], gains[a, 1], margin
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
            x, y, po, ph = plant(
                truth[h, a, 0], truth[h, a, 1], loads[h, a], amb[h], av[j, a], params[a]
            )
            truth[h + 1, a, 0] = x
            truth[h + 1, a, 1] = y
            telemetry[h, 0] = max(telemetry[h, 0], po)
            telemetry[h, 1] = max(telemetry[h, 1], ph)
            telemetry[h, 2] = max(telemetry[h, 2], x - o[a], y - g[a])
            telemetry[h, 3] = max(telemetry[h, 3], o[a] - x, g[a] - y)
            telemetry[h, 4] += int(
                oo > OIL_MAX - margin + 1e-7 or hh > HOT_MAX - margin + 1e-7
            )
            telemetry[h, 5] += int(po > OIL_MAX + 1e-7 or ph > HOT_MAX + 1e-7)
            peak_o = max(peak_o, oo)
            peak_h = max(peak_h, hh)
        saved[h] = served + inj
        bad = not ok or np.min(soc) < -1e-7 or np.max(soc) > EMAX + 1e-7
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
    return out, saved, loads, telemetry, truth


@njit(cache=True)
def plant(o, g, k, a, on, params):
    eo = a + params[0] * 60 * ((1 + 8.67 * k * k) / 9.67) ** 0.8 if on else a
    eg = params[1] * 1.1 * 16.4 * k**1.6 if on else 0.0
    x, y = o - eo, g - eg
    to, tg = params[2], params[3]
    no = eo + x * np.exp(-60 / to)
    ng = eg + y * np.exp(-60 / tg)
    hot = max(o + g, no + ng)
    if x * y < 0:
        t = np.log(-y * to / (x * tg)) / (1 / tg - 1 / to)
        if 0 < t < 60:
            hot = max(hot, eo + eg + x * np.exp(-t / to) + y * np.exp(-t / tg))
    return no, ng, max(o, no), hot


def experiment_inputs(rep, regime, n, warm):
    if regime not in ("sampled", "stress"):
        raise ValueError(regime)
    rng = np.random.default_rng([226019, rep])
    params = rng.uniform([0.92, 0.9, 135.0, 6.0], [1.08, 1.10, 225.0, 10.0], (2, 4))
    offset = rng.uniform([-5.0, -2.0], [5.0, 2.0], (2, 2))
    bias = rng.uniform(-1.25, 1.25, (2, 2))
    noise = rng.uniform(-0.75, 0.75, (n + 1, 2, 2))
    latency = rng.choice(
        np.array([-1, 0, 1, 2, 3]), size=(n, 2), p=[0.12, 0.15, 0.45, 0.20, 0.08]
    )
    if regime == "stress":
        params = np.tile([1.08, 1.10, 135.0, 6.0], (2, 1))
        offset = np.tile([5.0, 2.0], (2, 1))
        bias[:] = -1.25
        latency = rng.choice(
            np.array([-1, 0, 1, 2, 3]), size=(n, 2), p=[0.25, 0.05, 0.15, 0.25, 0.30]
        )
    # Shared 48-hour blackout at peak synthetic summer, plus individual dropout.
    begin = min(n, warm + 24 * 200)
    latency[begin : begin + 48, :] = -1
    latency[begin + 72 : begin + 96, 0] = -1
    # Delayed records must refer to existing state boundaries.
    latency[latency > np.arange(n)[:, None]] = -1
    return params, offset, bias, noise, latency


POLICIES = {
    "blind": (0, 0.0),
    "point_0K": (1, 0.0),
    "point_2K": (1, 2.0),
    "point_5K": (1, 5.0),
    "interval": (2, 0.0),
}
