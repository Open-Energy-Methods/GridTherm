"""GT-224. Parameterised copy of the ranked annual controller (v0.6.9)."""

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
    ao = np.exp(-15 / 180)
    ag = np.exp(-15 / 8)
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
def replay(gains, amb, available, loads):
    """Fixed-load replay: count conservative bounds separately from endpoint exceedances."""
    o, g = initial(gains, amb[0])
    peaks = np.empty((len(amb), 3))
    for h in range(len(amb)):
        oil = hot = observed = -1e9
        for j in range(2):
            on = available[h, j]
            k = loads[h, j]
            eo = (
                amb[h] + gains[j, 0] * 60 * ((1 + 8.67 * k * k) / 9.67) ** 0.8
                if on
                else amb[h]
            )
            eg = gains[j, 1] * 1.1 * 16.4 * k**1.6 if on else 0.0
            prevx, prevy = o[j], g[j]
            for step in range(5):
                x = eo + (o[j] - eo) * np.exp(-15 * step / 180)
                y = eg + (g[j] - eg) * np.exp(-15 * step / 8)
                oil = max(oil, x)
                observed = max(observed, x + y)
                if step:
                    hot = max(hot, max(prevx, x) + max(prevy, y))
                prevx = x
                prevy = y
            o[j], g[j] = x, y
        peaks[h, 0] = oil
        peaks[h, 1] = hot
        peaks[h, 2] = observed
    return peaks


def gains_for(rep, draw):
    if draw == -2:
        return np.tile([1.08, 1.10], (2, 1))
    if draw == -1:
        return np.ones((2, 2))
    if draw < 0:
        raise ValueError("invalid draw")
    rng = np.random.default_rng(np.random.SeedSequence([224019, rep, draw]))
    return rng.uniform([0.92, 0.90], [1.08, 1.10], size=(2, 2))
