"""Data-augmentation MCMC over hidden infection times (the reference sampler).

State: infection time of every infected person. Each hidden time is Gibbs-sampled
from its exact full conditional over that person's contact times; a Metropolis
move changes the index case; optionally beta is updated too. The infector is
integrated out: given the times it is uniform over the contacts at that instant.
"""
import numpy as np
from numba import njit
from .data import INF, SEED_TIME, reduce_network

HARD = -1e7   # log-probability of an infection with no infector (effectively zero)

@njit(cache=True)
def seed_rng(s):
    np.random.seed(s)

@njit(cache=True)
def _f(k, beta, f0):
    """log P(infected at an instant | k infectious contacts at that instant)."""
    return f0 if k == 0 else np.log(-np.expm1(k * np.log1p(-beta)))

@njit(cache=True)
def _k_at(w, when, skip, tau, ptr, at, an, D):
    a, b = ptr[w], ptr[w + 1]
    i = a + np.searchsorted(at[a:b], when)
    k = 0
    while i < b and at[i] == when:
        x = an[i]
        if x != skip and tau[x] < when and when <= tau[x] + D:
            k += 1
        i += 1
    return k

@njit(cache=True)
def _outside(x, start, xptr, xt, D):
    """Contacts of x with never-infected people while infectious from `start`."""
    seg = xt[xptr[x]:xptr[x + 1]]
    return np.searchsorted(seg, start + D, side="right") - np.searchsorted(seg, start, side="right")

@njit(cache=True)
def loglik(tau, ptr, at, an, xptr, xt, beta, D, f0):
    lq = np.log1p(-beta)
    total = 0.0
    for w in range(len(tau)):
        tw = tau[w]
        total += lq * _outside(w, tw, xptr, xt, D)
        k = 0
        for i in range(ptr[w], ptr[w + 1]):
            t = at[i]
            if t > tw:
                break
            x = an[i]
            if tau[x] < t and t <= tau[x] + D:
                if t < tw:
                    total += lq
                else:
                    k += 1
        if tw != INF and tw != SEED_TIME:
            total += _f(k, beta, f0)
    return total

@njit(cache=True)
def conditional(v, tau, ptr, at, an, xptr, xt, beta, D, f0):
    """Candidate times for v and their unnormalised log posterior, others fixed.
    Cost is linear in v's contacts, using prefix sums and difference arrays."""
    a, b = ptr[v], ptr[v + 1]
    m = b - a
    lq = np.log1p(-beta)
    cand = np.empty(m, np.int64)
    score = np.zeros(m)
    nc = 0
    exposures = 0
    i = a
    while i < b:                       # v's own side
        t = at[i]
        k = 0
        while i < b and at[i] == t:
            x = an[i]
            if tau[x] < t and t <= tau[x] + D:
                k += 1
            i += 1
        cand[nc] = t
        score[nc] = lq * exposures + _f(k, beta, f0)
        exposures += k
        nc += 1
    cand = cand[:nc]
    score = score[:nc]
    pref = np.zeros(m + 1, np.int64)   # contacts that expose a still-susceptible partner
    diff = np.zeros(nc + 1)
    base = 0.0
    for l in range(m):                 # effect of v on its partners
        t = at[a + l]
        w = an[a + l]
        tw = tau[w]
        pref[l + 1] = pref[l] + (1 if t < tw else 0)
        if t == tw:
            k = _k_at(w, t, v, tau, ptr, at, an, D)
            without = _f(k, beta, f0)
            gain = _f(k + 1, beta, f0) - without
            base += without
            lo = np.searchsorted(cand, t - D)
            hi = np.searchsorted(cand, t)
            diff[lo] += gain
            diff[hi] -= gain
    lo = 0
    hi = 0
    run = 0.0
    for c in range(nc):
        while lo < m and at[a + lo] <= cand[c]:
            lo += 1
        while hi < m and at[a + hi] <= cand[c] + D:
            hi += 1
        run += diff[c]
        score[c] += lq * (pref[hi] - pref[lo] + _outside(v, cand[c], xptr, xt, D)) + run + base
    return cand, score

@njit(cache=True)
def _draw(score):
    top = score.max()
    cum = np.cumsum(np.exp(score - top))
    return min(np.searchsorted(cum, np.random.random() * cum[-1], side="right"), len(score) - 1)

@njit(cache=True)
def _logz(v, tau, ptr, at, an, xptr, xt, beta, D, f0):
    """log of the posterior mass summed over all of v's times (plus candidates)."""
    cand, score = conditional(v, tau, ptr, at, an, xptr, xt, beta, D, f0)
    j = np.argmax(score)
    old = tau[v]
    tau[v] = cand[j]
    ref = loglik(tau, ptr, at, an, xptr, xt, beta, D, f0)
    tau[v] = old
    z = ref + np.log(np.exp(score - score[j]).sum())
    return z, cand, score

@njit(cache=True)
def sweep(tau, hidden, seed_box, ptr, at, an, xptr, xt, beta, D, f0, seed_moves):
    order = np.random.permutation(len(hidden))
    for o in order:
        v = hidden[o]
        if v == seed_box[0]:
            continue
        cand, score = conditional(v, tau, ptr, at, an, xptr, xt, beta, D, f0)
        tau[v] = cand[_draw(score)]
    for _ in range(seed_moves):
        s = seed_box[0]
        if tau[s] != SEED_TIME or len(hidden) < 2:
            break
        s_hidden = False
        for h in hidden:
            if h == s:
                s_hidden = True
        if not s_hidden:          # index case's time was observed: it is known
            break
        v = hidden[np.random.randint(len(hidden))]
        if v == s:
            continue
        old_v = tau[v]
        tau[v] = SEED_TIME
        z_new, cand, score = _logz(s, tau, ptr, at, an, xptr, xt, beta, D, f0)
        tau[v] = old_v
        z_old, _c, _s = _logz(v, tau, ptr, at, an, xptr, xt, beta, D, f0)
        if np.log(np.random.random()) < z_new - z_old:
            tau[v] = SEED_TIME
            tau[s] = cand[_draw(score)]
            seed_box[0] = v

@njit(cache=True)
def accumulate(P, tsum, weight, tau, ptr, at, an, D):
    """Add one (weighted) sample to the infector-probability matrix P[M, M+1].
    Column M means 'index case / no infector'."""
    M = len(tau)
    for w in range(M):
        tw = tau[w]
        tsum[w] += weight * tw
        k = 0 if tw == SEED_TIME else _k_at(w, tw, -1, tau, ptr, at, an, D)
        if k == 0:
            P[w, M] += weight
            continue
        i = ptr[w] + np.searchsorted(at[ptr[w]:ptr[w + 1]], tw)
        while i < ptr[w + 1] and at[i] == tw:
            x = an[i]
            if tau[x] < tw and tw <= tau[x] + D:
                P[w, x] += weight / k
            i += 1

@njit(cache=True)
def _beta_stats(tau, ptr, at, an, xptr, xt, D):
    """Number of failed exposures and, per infection, the number of infectors."""
    fails = 0
    ks = np.zeros(len(tau), np.int64)
    n = 0
    for w in range(len(tau)):
        tw = tau[w]
        fails += _outside(w, tw, xptr, xt, D)
        for i in range(ptr[w], ptr[w + 1]):
            t = at[i]
            if t >= tw:
                break
            x = an[i]
            if tau[x] < t and t <= tau[x] + D:
                fails += 1
        if tw != SEED_TIME:
            k = _k_at(w, tw, -1, tau, ptr, at, an, D)
            if k > 0:
                ks[n] = k
                n += 1
    return fails, ks[:n]

def update_beta(beta, tau, R, D, rng, step=0.25):
    """Metropolis step on log(beta); prior uniform in log(beta) on [1e-6, 0.5]."""
    fails, ks = _beta_stats(tau, R.ptr, R.at, R.an, R.xptr, R.xt, D)
    def lp(b):
        return fails * np.log1p(-b) + np.log(-np.expm1(ks * np.log1p(-b))).sum()
    new = beta * np.exp(step * rng.standard_normal())
    if 1e-6 < new < 0.5 and np.log(rng.random()) < lp(new) - lp(beta):
        return new
    return beta

def initial_state(R, rng):
    M = len(R.ids)
    tau = R.obs_tau.copy()
    hidden = np.flatnonzero(R.obs_tau == -2).astype(np.int64)
    for v in hidden:
        times = np.concatenate([R.at[R.ptr[v]:R.ptr[v + 1]], R.xt[R.xptr[v]:R.xptr[v + 1]]])
        tau[v] = times[rng.integers(len(times))]
    known = np.flatnonzero(R.obs_tau == SEED_TIME)
    seed = int(known[0]) if len(known) else int(rng.choice(hidden))
    tau[seed] = SEED_TIME
    assert len(tau) == M
    return tau, hidden, np.array([seed], np.int64)

LADDER = (-9.0, -6.0, -4.0, -2.5)   # hotter replicas tolerate unexplained infections

@njit(cache=True)
def n_orphans(tau, ptr, at, an, D):
    n = 0
    for w in range(len(tau)):
        tw = tau[w]
        if tw != SEED_TIME and _k_at(w, tw, -1, tau, ptr, at, an, D) == 0:
            n += 1
    return n

def run_mcmc(net, obs, beta, D, chains=3, burn=300, samples=700, seed=0,
             log_eps=HARD, seed_moves=2, learn_beta=False, ladder=LADDER):
    """Returns (P, mean infection time, diagnostics).

    Each chain is a parallel-tempering ladder; only the cold replica is recorded,
    and its target is the exact posterior when log_eps == HARD. log_eps > HARD
    allows rare unexplained infections (used when the model is deliberately
    wrong). ladder=() gives the plain single-site sampler."""
    rng = np.random.default_rng(seed)
    seed_rng(seed)
    Rn = reduce_network(net, obs.infected, obs.obs_tau)
    A = (Rn.ptr, Rn.at, Rn.an)
    X = (Rn.xptr, Rn.xt)
    M = len(Rn.ids)
    levels = [log_eps] + [x for x in ladder if x > log_eps]
    R = len(levels)
    Ps, Ts, traces, betas, infeasible, tried, accepted = [], [], [], [], 0, 0, 0
    for c in range(chains):
        states = []
        for r in range(R):
            states.append(initial_state(Rn, rng))
        hidden = states[0][1]
        taus = [st[0] for st in states]; boxes = [st[2] for st in states]
        b = 10 ** rng.uniform(-3, -1) if learn_beta else beta
        P = np.zeros((M, M + 1)); tsum = np.zeros(M); trace = []; kept = 0
        for it in range(burn + samples):
            for r in range(R):
                f0 = levels[r]
                if r == 0 and it < burn // 2:
                    f0 = max(log_eps, -12.0)   # help the cold replica find a valid state
                sweep(taus[r], hidden, boxes[r], *A, *X, b, D, f0, seed_moves)
            if R > 1 and it >= burn // 2:
                orph = [n_orphans(taus[r], *A, D) for r in range(R)]
                for r in range(it % 2, R - 1):
                    tried += 1
                    d = (levels[r] - levels[r + 1]) * (orph[r + 1] - orph[r])
                    if np.log(rng.random()) < d:
                        accepted += 1
                        taus[r], taus[r + 1] = taus[r + 1], taus[r]
                        boxes[r], boxes[r + 1] = boxes[r + 1], boxes[r]
                        orph[r], orph[r + 1] = orph[r + 1], orph[r]
            if learn_beta:
                b = update_beta(b, taus[0], Rn, D, rng)
            if it >= burn:
                accumulate(P, tsum, 1.0, taus[0], *A, D)
                trace.append(taus[0][hidden].mean() if len(hidden) else 0.0)
                betas.append(b)
        if log_eps == HARD and n_orphans(taus[0], *A, D):
            infeasible += 1
        Ps.append(P / samples); Ts.append(tsum / samples); traces.append(trace)
    Ps = np.array(Ps)
    diag = {"rhat": rhat(np.array(traces)), "infeasible_chains": infeasible,
            "chain_tv": float(np.mean([0.5 * np.abs(Ps[i] - Ps[j]).sum(1).mean()
                                       for i in range(chains) for j in range(i)]))
                        if chains > 1 else float("nan"),
            "swap_rate": accepted / tried if tried else float("nan"),
            "beta_mean": float(np.mean(betas))}
    return Ps.mean(0), np.mean(Ts, 0), diag

def rhat(x):
    """Split R-hat of a (chains, draws) array."""
    h = x.shape[1] // 2
    s = np.concatenate([x[:, :h], x[:, h:2 * h]])
    w = s.var(1, ddof=1).mean()
    if w == 0:
        return 1.0
    return float(np.sqrt((h - 1) / h + s.mean(1).var(ddof=1) / w))
