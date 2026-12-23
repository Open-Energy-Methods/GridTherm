"""A4 paired study. Derived from A3 with a finite terminal energy envelope."""

from dataclasses import dataclass
from itertools import product
import numpy as np
from .cigre_der import (
    SparseLP,
    BUS,
    ETA,
    TASKMAX,
    TASK_TAN,
    ANG,
    COS,
    Policy,
    forecast,
    inputs,
)
from .cigre_mv import DEMAND, circuit, check, solve
from .cigre_study import thermal_step
from .network_dispatch import (
    BASE,
    KNOTS,
    secants,
    steady_rises,
    K_MAX,
    HOT_MAX,
    OIL_MAX,
)

from functools import lru_cache
from .cigre_der import signed_bounds as raw_bounds


@lru_cache(maxsize=32)
def zero_bounds(top, radius):
    return raw_bounds(top, np.zeros(14, complex), radius)


def signed_bounds(top, anchor, radius):
    if not np.any(anchor):
        return zero_bounds(top, radius)
    return raw_bounds(top, anchor, radius)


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
    charge_mode &= hour + np.arange(N) < 42
    ch = lp.var(
        shape,
        hi=power * bc * charge_mode[:, None] if policy.storage else 0.0,
        cost=0.006,
    )
    dis = lp.var(
        shape,
        hi=power * bc * (~charge_mode[:, None]) if policy.storage else 0.0,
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
    oil = lp.var((4 * N + 1, 2), lo=-100.0, hi=OIL_MAX - 1e-4)
    grad = lp.var((4 * N + 1, 2), hi=150.0)
    mo, bo = secants(1.08 * steady_rises(KNOTS)[0])
    mg, bg = secants(1.10 * steady_rises(KNOTS)[1])
    ao, ag = np.exp(-15 * BASE.rates()[:2])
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
                lp.row(
                    [(oil[z + 1, j], 1.0), (oil[z, j], -ao), (ro[t, j], -(1 - ao))],
                    (1 - ao) * ambient[t],
                    True,
                )
                lp.row(
                    [(grad[z + 1, j], 1.0), (grad[z, j], -ag), (rg[t, j], -(1 - ag))],
                    0.0,
                    True,
                )
                for a, b0 in product((z, z + 1), repeat=2):
                    lp.row([(oil[a, j], 1.0), (grad[b0, j], 1.0)], HOT_MAX - 1e-4)
    # From hour 42, ensure every subsequent step can reach empty by hour 48.
    for t in range(N):
        for j in range(2):
            lp.row([(soc[t, j], 1.0)], max(0, 47 - hour - t) * power / ETA)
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


@dataclass(frozen=True)
class Rating:
    power: float = 1.0
    energy: float = 3.0
    inverter: float = 1.2
    reserve: float = 0.05

    def __post_init__(self):
        if (
            not np.isfinite(
                [self.power, self.energy, self.inverter, self.reserve]
            ).all()
            or min(self.power, self.energy, self.inverter, self.reserve) < 0
            or self.power > self.inverter
            or self.reserve >= ETA
        ):
            raise ValueError("invalid rating")


def certify(plan, tops, ambient, state, soc, rating):
    state = state.copy()
    soc = soc.copy()
    rows = []
    for t, top in enumerate(tops):
        c = circuit(top)
        limits = c.limit.copy()
        limits[:4] = np.repeat(plan["k"][t], 2)
        r, bad = check(plan["s"][t], top, limits)
        ch, dis, q = (plan[x][t] for x in ("ch", "dis", "q"))
        soc = soc + ETA * ch - dis / ETA
        if (
            bad
            or np.any(ch < -1e-7)
            or np.any(dis < -1e-7)
            or np.any(ch > rating.power + 1e-7)
            or np.any(dis > rating.power + 1e-7)
            or np.any((ch > 1e-7) & (dis > 1e-7))
            or np.any(np.hypot(ch - dis, q) > rating.inverter + 1e-7)
            or np.any(soc < -1e-7)
            or np.any(soc > rating.energy + 1e-7)
            or np.max(abs(soc - plan["soc"][t])) > 1e-7
        ):
            raise RuntimeError("electrical or storage certificate failed")
        oil = []
        hot = []
        for j, av in enumerate(top.transformers):
            state[j], o, h = thermal_step(
                state[j], max(r["current"][2 * j : 2 * j + 2]), ambient[t], av
            )
            oil.append(o)
            hot.append(h)
        if max(oil) > OIL_MAX + 1e-7 or max(hot) > HOT_MAX + 1e-7:
            raise RuntimeError("thermal certificate failed")
        rows.append((r, max(oil), max(hot), state.copy()))
    return rows


def decide(d, g, tops, a, state, soc, h, rating, refine=True):
    policy = Policy("a3", shift=False, reactive=rating.inverter > 0)
    kw = dict(
        power=rating.power,
        energy=rating.energy,
        inverter=rating.inverter,
        reserve=rating.reserve,
    )

    def run(d, g, tops, a, kw, anchor=None, radius=0.16):
        p = make_plan(
            d,
            g,
            tops,
            a,
            state,
            soc,
            np.zeros(2),
            h,
            policy,
            anchors=anchor,
            radius=radius,
            **kw,
        )
        return p, certify(p, tops, a, state, soc, rating)

    try:
        p, c = run(d, g, tops, a, kw)
        status = "base"
    except RuntimeError:
        if np.any(soc > 1e-8):
            raise
        # Preserve SOC; no battery movement or reactive support in fallback.
        p, c = run(d[:1], g[:1], tops[:1], a[:1], dict(kw, power=0.0, inverter=0.0))
        return p, c, "fallback"
    if refine:
        try:
            n, nc = run(d, g, tops, a, kw, p["s"], 0.025)
            if n["score"] > p["score"] + 1e-7:
                p, c, status = n, nc, "refined"
        except RuntimeError:
            status = "refinement_rejected"
    return p, c, status


CONFIG = dict(
    bare=Rating(0, 0, 0),
    reactive=Rating(0, 0, 1.2),
    nominal=Rating(),
    larger_s=Rating(1, 3, 2.4),
    larger_p=Rating(2, 3, 2.4),
    larger_e=Rating(2, 6, 2.4),
)
EVENTS = ("none", "T1", "line")
SEEDS = dict(dev=[8100], holdout=list(range(9100, 9106)))


def episode(seed, event, config, initial=None):
    if event not in EVENTS:
        raise ValueError(event)
    d, g, _, a, state = inputs("hot", "none", seed=seed, hours=48)
    tops = inputs("hot", event, seed=seed, hours=48)[2]
    warm = initial is None
    if not warm:
        state = np.array(initial, float)
    soc = np.zeros(2)
    rows = []
    for h in (range(24) if warm else range(24, 48)):
        rating = CONFIG["bare" if warm else config]
        df, gf, tf, af = forecast(d, g, tops, a, h, min(h + 3, 24 if warm else 48))
        p, c, status = decide(df, gf, tf, af, state, soc, h, rating, False)
        r, o, hot, state = c[0]
        soc = p["soc"][0].copy()
        fixed = solve(p["s"][0], tops[h], "fixed")
        diff = max(abs(r["v"] - fixed["v"]))
        if (
            not fixed["ok"]
            or not np.isfinite([diff, r["balance"], hot, o, *soc]).all()
            or diff > 1e-7
            or r["balance"] > 1e-6
        ):
            raise RuntimeError("failed independent numerical replay")
        row = dict(
            seed=seed,
            event=event,
            config=config,
            h=h,
            ens=float(d[h].real @ (1 - p["f"][0])),
            oil=o,
            hot=hot,
            balance=r["balance"],
            vdiff=diff,
            status=status,
            ambient=a[h],
            demand=d[h].real.sum(),
            renew=g[h].sum(),
            used=p["g"][0].sum(),
        )
        for j in range(2):
            for name in ("ch", "dis", "q", "soc", "k"):
                row[f"{name}_b{j}"] = p[name][0, j]
            row[f"oil_end{j}"], row[f"grad_end{j}"] = state[j]
        for j, x in enumerate(p["s"][0]):
            row[f"p{j+1}"], row[f"q{j+1}"] = x.real, x.imag
        rows.append(row)
    if np.max(abs(soc)) > 1e-7:
        raise RuntimeError("terminal mismatch")
    return rows, state
