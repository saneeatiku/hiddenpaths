"""Baselines that need no epidemic model. All see the same observations as the
samplers. Each returns an (M, M+1) matrix; column M means 'index case'."""
import heapq
import numpy as np
from .data import INF, SEED_TIME

def _setup(net, obs):
    inf = obs.infected
    local = {int(x): i for i, x in enumerate(inf)}
    return inf, local, len(inf)

def _partners(net, obs, x, local):
    """Contacts of x with other infected people, up to x's observed time if known."""
    a, b = net.ptr[x], net.ptr[x + 1]
    t, y = net.at[a:b], net.an[a:b]
    m = np.isin(y, obs.infected)
    if obs.obs_tau[x] >= 0:
        m &= t <= obs.obs_tau[x]
    return t[m], y[m]

def earliest_contact(net, obs):
    """Blame the infected person met first."""
    inf, local, M = _setup(net, obs)
    P = np.zeros((M, M + 1))
    for j, x in enumerate(inf):
        t, y = _partners(net, obs, x, local)
        if obs.obs_tau[x] == SEED_TIME or len(t) == 0:
            P[j, M] = 1; continue
        first = y[t == t[0]]
        for w in first:
            P[j, local[int(w)]] = 1 / len(first)
    return P

def contact_share(net, obs):
    """Probability proportional to the number of contacts with each infected person."""
    inf, local, M = _setup(net, obs)
    P = np.zeros((M, M + 1))
    for j, x in enumerate(inf):
        t, y = _partners(net, obs, x, local)
        if obs.obs_tau[x] == SEED_TIME or len(t) == 0:
            P[j, M] = 1; continue
        for w in y:
            P[j, local[int(w)]] += 1 / len(y)
    return P

def _foremost(net, obs, s, D, local):
    """Earliest-arrival time-respecting tree from s, honouring observed times."""
    arrive, parent, heap = {int(s): SEED_TIME}, {}, [(SEED_TIME, int(s), -1)]
    done = set()
    while heap:
        tx, x, px = heapq.heappop(heap)
        if x in done:
            continue
        done.add(x); parent[x] = px
        a, b = net.ptr[x], net.ptr[x + 1]
        times, others = net.at[a:b], net.an[a:b]
        i = np.searchsorted(times, tx, side="right")
        j = np.searchsorted(times, tx + D, side="right")
        for t, y in zip(times[i:j].tolist(), others[i:j].tolist()):
            if y not in local or y in done:
                continue
            o = obs.obs_tau[y]
            if o != -2 and t != o:
                continue
            if t < arrive.get(y, INF):
                arrive[y] = t
                heapq.heappush(heap, (t, y, x))
    return parent, sum(arrive[x] for x in done)

def foremost_tree(net, obs, D):
    """Choose the index case whose earliest-arrival tree explains most people
    (ties: smallest total arrival time)."""
    inf, local, M = _setup(net, obs)
    known = inf[obs.obs_tau[inf] == SEED_TIME]
    cands = known[:1] if len(known) else inf[obs.obs_tau[inf] == -2]
    best = None
    for s in cands:
        par, total = _foremost(net, obs, s, D, local)
        key = (len(par), -total)
        if best is None or key > best[0]:
            best = (key, par)
    fallback = earliest_contact(net, obs)
    P = np.zeros((M, M + 1))
    for j, x in enumerate(inf):
        px = best[1].get(int(x))
        if px is None:
            P[j] = fallback[j]
        else:
            P[j, M if px < 0 else local[px]] = 1
    return P
