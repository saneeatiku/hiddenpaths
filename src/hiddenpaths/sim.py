"""Discrete-time SIR on a temporal network, and the observation model."""
from dataclasses import dataclass
import numpy as np
from .data import INF, SEED_TIME

@dataclass
class Outbreak:
    tau: np.ndarray      # infection time per node (INF if never infected)
    parent: np.ndarray   # infector per node (-1 for index case and never infected)
    seed: int

def simulate(net, beta, D, rng, seed=None, gamma_shape=None):
    """A contact at time t transmits with probability beta if one side was infected
    at tau with tau < t <= tau + duration and the other is susceptible.
    duration = D, or Gamma(gamma_shape) with mean D (misspecification test)."""
    seed = int(rng.integers(net.n)) if seed is None else seed
    dur = (np.full(net.n, D, float) if gamma_shape is None
           else rng.gamma(gamma_shape, D / gamma_shape, net.n))
    tau = np.full(net.n, INF, np.int64); tau[seed] = SEED_TIME
    parent = np.full(net.n, -1, np.int64)
    t, u, v = net.t.tolist(), net.u.tolist(), net.v.tolist()
    tl, dl = tau.tolist(), dur.tolist()
    i, m = 0, len(t)
    while i < m:
        now, hits = t[i], {}
        while i < m and t[i] == now:
            for a, b in ((u[i], v[i]), (v[i], u[i])):
                if tl[a] < now <= tl[a] + dl[a] and tl[b] == INF and rng.random() < beta:
                    hits.setdefault(b, []).append(a)
            i += 1
        for b, who in hits.items():          # simultaneous infectors: pick one uniformly
            tl[b] = now
            parent[b] = who[int(rng.integers(len(who)))]
    return Outbreak(np.array(tl, np.int64), parent, seed)

@dataclass
class Observation:
    infected: np.ndarray   # ids of everyone ever infected (known, e.g. from serology)
    obs_tau: np.ndarray    # per node: observed infection time, or -2 if hidden

def observe(out, rho, rng):
    """Reveal the infection time of a random fraction rho of infected people."""
    infected = np.flatnonzero(out.tau < INF)
    obs = np.full(len(out.tau), -2, np.int64)
    k = int(round(rho * len(infected)))
    chosen = rng.permutation(infected)[:k]
    obs[chosen] = out.tau[chosen]
    return Observation(infected, obs)

def draw_outbreak(net, beta, D, seed_int, min_size=10, gamma_shape=None):
    """Deterministic in seed_int: redraw until the outbreak reaches min_size."""
    rng = np.random.default_rng(seed_int)
    while True:
        out = simulate(net, beta, D, rng, gamma_shape=gamma_shape)
        if (out.tau < INF).sum() >= min_size:
            return out, rng
