"""The samplers are checked against brute-force enumeration on small networks."""
import itertools
import numpy as np
import pytest
from hiddenpaths.data import make_network, reduce_network, INF, SEED_TIME
from hiddenpaths.sim import draw_outbreak, observe, simulate
from hiddenpaths.mcmc import loglik, conditional, run_mcmc, HARD
from hiddenpaths.smc import run_smc

def tiny(seed, n=6, m=40, span=60):
    r = np.random.default_rng(seed)
    return make_network("tiny", r.integers(0, span, m), r.integers(0, n, m), r.integers(0, n, m), n)

def reference_loglik(net, tau, beta, D):
    """Likelihood written directly from the model definition, sharing no code with
    the samplers. Returns -inf for impossible histories."""
    rows = {}
    for t, u, v in zip(net.t.tolist(), net.u.tolist(), net.v.tolist()):
        for a, b in ((u, v), (v, u)):
            if tau[a] < t <= tau[a] + D and t <= tau[b]:
                rows[(b, t)] = rows.get((b, t), 0) + 1
    ll, explained = 0.0, set()
    for (b, t), k in rows.items():
        if t < tau[b]:
            ll += k * np.log1p(-beta)
        else:
            ll += np.log(1 - (1 - beta) ** k); explained.add(b)
    need = {x for x in range(net.n) if SEED_TIME < tau[x] < INF}
    return ll if need <= explained else -np.inf

def exact_posterior(net, obs, beta, D):
    inf = obs.infected; M = len(inf)
    local = {int(x): i for i, x in enumerate(inf)}
    choices = []
    for x in inf:
        if obs.obs_tau[x] != -2:
            choices.append([int(obs.obs_tau[x])])
        else:
            choices.append([SEED_TIME] + sorted(set(net.at[net.ptr[x]:net.ptr[x + 1]].tolist())))
    P = np.zeros((M, M + 1)); Z = 0.0
    tau = np.full(net.n, INF, np.int64)
    for combo in itertools.product(*choices):
        if sum(c == SEED_TIME for c in combo) != 1:
            continue
        tau[inf] = combo
        ll = reference_loglik(net, tau.tolist(), beta, D)
        if not np.isfinite(ll):
            continue
        w = np.exp(ll); Z += w
        for j, x in enumerate(inf):
            if tau[x] == SEED_TIME:
                P[j, M] += w; continue
            a, b = net.ptr[x], net.ptr[x + 1]
            who = [y for t, y in zip(net.at[a:b], net.an[a:b])
                   if t == tau[x] and tau[y] < t <= tau[y] + D]
            for y in who:
                P[j, local[int(y)]] += w / len(who)
    return P / Z

def cases(k=12):
    found, s = [], 0
    while len(found) < k:
        net = tiny(s)
        out, rng = draw_outbreak(net, 0.35, 25, s, min_size=4)
        if (out.tau < INF).sum() <= 5:
            found.append((net, observe(out, 0.25 if len(found) % 2 else 0.0, rng)))
        s += 1
    return found

CASES = cases()

def tv(a, b):
    return 0.5 * np.abs(a - b).sum(1).max()

@pytest.mark.parametrize("i", range(len(CASES)))
def test_mcmc_matches_enumeration(i):
    net, obs = CASES[i]
    truth = exact_posterior(net, obs, 0.35, 25)
    P, _, _ = run_mcmc(net, obs, 0.35, 25, chains=4, burn=500, samples=15000, seed=i)
    assert tv(P, truth) < 0.04

@pytest.mark.parametrize("i", range(len(CASES)))
def test_smc_matches_enumeration(i):
    net, obs = CASES[i]
    truth = exact_posterior(net, obs, 0.35, 25)
    P, _, d = run_smc(net, obs, 0.35, 25, particles=100_000, seed=i)
    assert not d["failed"]
    assert tv(P, truth) < 0.04

def test_tempering_is_needed():
    """Regression: without tempering the single-site sampler misses whole regions."""
    net, obs = CASES[0]
    truth = exact_posterior(net, obs, 0.35, 25)
    plain, _, _ = run_mcmc(net, obs, 0.35, 25, chains=4, burn=500, samples=15000, seed=1, ladder=())
    assert tv(plain, truth) > 0.04

def test_conditional_equals_full_likelihood():
    """The linear-time Gibbs conditional must equal brute-force re-evaluation, and
    the reduced-network likelihood must equal the reference one."""
    for s in range(20):
        net = tiny(s, n=10, m=150, span=40)
        out, rng = draw_outbreak(net, 0.2, 12, s, min_size=5)
        ids = np.flatnonzero(out.tau < INF)
        R = reduce_network(net, ids, np.full(net.n, -2))
        args = (R.ptr, R.at, R.an, R.xptr, R.xt)
        tau = out.tau[ids].copy()
        assert np.isclose(loglik(tau, *args, 0.2, 12, HARD),
                          reference_loglik(net, out.tau.tolist(), 0.2, 12))
        for v in np.flatnonzero(tau >= 0):
            cand, sc = conditional(v, tau, *args, 0.2, 12, -10.0)
            full = []
            for c in cand:
                t2 = tau.copy(); t2[v] = c
                full.append(loglik(t2, *args, 0.2, 12, -10.0))
            assert np.ptp(sc - np.array(full)) < 1e-8

def test_unguided_and_guided_smc_agree():
    net, obs = CASES[1]
    truth = exact_posterior(net, obs, 0.35, 25)
    P, _, _ = run_smc(net, obs, 0.35, 25, particles=200_000, guide=0, seed=3)
    assert tv(P, truth) < 0.05

def test_simulation_is_time_respecting():
    net = tiny(3, n=12, m=300, span=100)
    for s in range(50):
        o = simulate(net, 0.2, 20, np.random.default_rng(s))
        for x in np.flatnonzero(o.parent >= 0):
            p = o.parent[x]
            assert o.tau[p] < o.tau[x] <= o.tau[p] + 20
            assert ((net.t == o.tau[x]) & (((net.u == x) & (net.v == p)) | ((net.v == x) & (net.u == p)))).any()
