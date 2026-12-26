"""Forward particle filter over infection events.

Particles are infection-time vectors grown in time order. Observed times are hard
constraints. Survival of never-infected contacts is charged as soon as someone is
infected. The guided proposal (guide > 0) raises the transmission probability
(a) for people we know must be infected, as their remaining contacts run out, and
(b) for possible infectors of an observed case that does not yet have one
(lookahead). guide = 0 is the unguided (bootstrap-like) proposal. twist > 0 adds
an auxiliary resampling potential exp(twist * number infected).
"""
import numpy as np
from numba import njit
from .data import INF, SEED_TIME, reduce_network
from .mcmc import accumulate, seed_rng, _outside

@njit(cache=True)
def _count(seg, lo, hi):
    """Number of sorted times in [lo, hi)."""
    return np.searchsorted(seg, hi) - np.searchsorted(seg, lo)

@njit(cache=True)
def _filter(tau, logw, t, u, v, starts, obs_tau, ptr, at, an, xptr, xt, beta, D, guide, twist):
    P, M = tau.shape
    lq = np.log1p(-beta)
    cnt = np.zeros(M, np.int64)
    touched = np.zeros(M, np.int64)
    due = np.flatnonzero(obs_tau >= 0)
    due = due[np.argsort(obs_tau[due])]
    nd = len(due)
    ready = np.zeros((P, M), np.bool_)    # observed case already has a live infector
    d = 0
    resamples = 0
    ninf = np.ones(P, np.int64)           # infected so far (the index case)
    latest = np.full(P, SEED_TIME)        # most recent infection time
    for s in range(len(starts) - 1):
        lo, hi = starts[s], starts[s + 1]
        now = t[lo]
        d_end = d
        while d_end < nd and obs_tau[due[d_end]] <= now:
            d_end += 1
        for p in range(P):
            if logw[p] == -np.inf:
                continue
            if ninf[p] < M and latest[p] + D < now:
                logw[p] = -np.inf          # extinct before explaining everyone
                continue
            nt = 0
            for e in range(lo, hi):
                a, b = u[e], v[e]
                for flip in range(2):
                    if flip == 1:
                        a, b = v[e], u[e]
                    if tau[p, a] < now and now <= tau[p, a] + D and tau[p, b] == INF:
                        if cnt[b] == 0:
                            touched[nt] = b
                            nt += 1
                        cnt[b] += 1
            for i in range(nt):
                b = touched[i]
                k = cnt[b]
                cnt[b] = 0
                pk = -np.expm1(k * lq)
                if obs_tau[b] >= 0:
                    if now == obs_tau[b]:
                        logw[p] += np.log(pk) + lq * _outside(b, now, xptr, xt, D)
                        tau[p, b] = now
                        ninf[p] += 1
                        latest[p] = now
                    elif now < obs_tau[b]:
                        logw[p] += k * lq
                    continue
                q = beta
                if guide > 0:
                    mine = at[ptr[b]:ptr[b + 1]]
                    q = max(q, min(0.5, guide / max(_count(mine, now, t[len(t) - 1] + 1), 1)))
                    for j in range(d_end, nd):          # lookahead
                        c = due[j]
                        when = obs_tau[c]
                        if when - D > now or ready[p, c]:
                            continue
                        m = np.searchsorted(mine, when)
                        while m < len(mine) and mine[m] == when:
                            if an[ptr[b] + m] == c:
                                left = max(_count(mine, now, when), 1)
                                q = max(q, min(0.5, guide / left))
                            m += 1
                qk = -np.expm1(k * np.log1p(-q))
                if np.random.random() < qk:
                    logw[p] += np.log(pk) - np.log(qk) + lq * _outside(b, now, xptr, xt, D)
                    tau[p, b] = now
                    ninf[p] += 1
                    latest[p] = now
                    if guide > 0:
                        for i2 in range(ptr[b], ptr[b + 1]):
                            c = an[i2]
                            if at[i2] > now and at[i2] == obs_tau[c] and at[i2] <= now + D:
                                ready[p, c] = True
                else:
                    logw[p] += k * lq - k * np.log1p(-q)
            for j in range(d, d_end):
                if tau[p, due[j]] == INF:
                    logw[p] = -np.inf
        d = d_end
        # auxiliary resampling: favour particles closer to explaining everyone,
        # then divide the preference back out of the weight
        lv = logw + twist * ninf
        top = lv.max()
        if top == -np.inf:
            return -1
        w = np.exp(lv - top)
        ess = w.sum() ** 2 / (w ** 2).sum()
        if ess < P / 2:
            cum = np.cumsum(w) / w.sum()
            pos = (np.random.random() + np.arange(P)) / P
            idx = np.minimum(np.searchsorted(cum, pos), P - 1)
            tau[:, :] = tau[idx]
            ready[:, :] = ready[idx]
            ninf[:] = ninf[idx]
            latest[:] = latest[idx]
            logw[:] = -twist * ninf
            resamples += 1
    return resamples

def run_smc(net, obs, beta, D, particles=2000, guide=2.0, seed=0, twist=1.0):
    """Returns (P, mean infection time, diagnostics), or (None, None, diag) if
    every particle became inconsistent with the observations."""
    rng = np.random.default_rng(seed)
    seed_rng(seed)
    R = reduce_network(net, obs.infected, obs.obs_tau)
    M = len(R.ids)
    local = np.full(net.n, -1, np.int64); local[R.ids] = np.arange(M)
    m = (local[net.u] >= 0) & (local[net.v] >= 0)
    t, u, v = net.t[m], local[net.u[m]], local[net.v[m]]
    starts = np.flatnonzero(np.r_[True, t[1:] != t[:-1], True])
    tau = np.full((particles, M), INF, np.int64)
    known = np.flatnonzero(R.obs_tau == SEED_TIME)
    seeds = (np.repeat(known[:1], particles) if len(known)
             else rng.choice(np.flatnonzero(R.obs_tau == -2), particles))
    tau[np.arange(particles), seeds] = SEED_TIME
    logw = np.array([_outside(s, SEED_TIME, R.xptr, R.xt, D) for s in seeds]) * np.log1p(-beta)
    res = _filter(tau, logw, t, u, v, starts, R.obs_tau, R.ptr, R.at, R.an,
                  R.xptr, R.xt, beta, D, guide, twist)
    if res >= 0:
        logw[(tau == INF).any(1)] = -np.inf
    if res < 0 or not np.isfinite(logw.max()):
        return None, None, {"failed": True, "unique": 0, "ess": 0.0}
    w = np.exp(logw - logw.max()); w /= w.sum()
    P = np.zeros((M, M + 1)); tsum = np.zeros(M)
    alive = np.flatnonzero(w > 0)
    for p in alive:
        accumulate(P, tsum, w[p], tau[p], R.ptr, R.at, R.an, D)
    uniq = len(np.unique(tau[alive], axis=0))
    return P, tsum, {"failed": False, "unique": uniq, "ess": float(1 / (w ** 2).sum()),
                     "resamples": int(res)}
