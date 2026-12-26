"""Sampled backward time-respecting walks (one person at a time).

From person j, repeatedly pick the contact that infected the current person,
going strictly back in time, until reaching an index case. Contacts are weighted
geometrically (earlier opportunities are likelier first successes). The first
step of each completed walk is a vote for j's infector. Unlike SMC and MCMC this
ignores the joint constraints between people and the never-infected.
"""
import numpy as np
from numba import njit
from .data import INF, SEED_TIME, reduce_network
from .mcmc import seed_rng

@njit(cache=True)
def _walks(votes, infected, local, obs_tau, ptr, at, an, beta, D, K):
    M = len(infected)
    lq = np.log1p(-beta)
    visited = np.zeros(M, np.bool_)
    wmax = 0
    for x in infected:
        wmax = max(wmax, ptr[x + 1] - ptr[x])
    weight = np.zeros(wmax + 1)
    who = np.zeros(wmax + 1, np.int64)
    when = np.zeros(wmax + 1, np.int64)
    for j in range(M):
        for _ in range(K):
            visited[:] = False
            x = infected[j]
            upper = INF
            first = M
            step = 0
            while True:
                visited[local[x]] = True
                lower = SEED_TIME if upper == INF else upper - D
                n = 0
                rank = 0
                total = 0.0
                for i in range(ptr[x], ptr[x + 1]):
                    t = at[i]
                    if t >= upper:
                        break
                    y = an[i]
                    if local[y] < 0:
                        continue
                    r = rank
                    rank += 1
                    if t < lower or visited[local[y]]:
                        continue
                    if obs_tau[x] != -2 and t != obs_tau[x]:
                        continue
                    if obs_tau[y] != -2 and not (obs_tau[y] < t and t <= obs_tau[y] + D):
                        continue
                    weight[n] = np.exp(r * lq) if obs_tau[x] == -2 else 1.0
                    total += weight[n]
                    who[n] = y
                    when[n] = t
                    n += 1
                can_seed = lower <= SEED_TIME and (obs_tau[x] == -2 or obs_tau[x] == SEED_TIME)
                p_seed = 0.0
                if can_seed:
                    p_seed = 1.0 if n == 0 else 1.0 / M
                elif n == 0:
                    break                       # dead end: discard the walk
                if np.random.random() < p_seed:
                    votes[j, first] += 1
                    break
                r2 = np.random.random() * total
                c = 0.0
                pick = n - 1
                for i in range(n):
                    c += weight[i]
                    if r2 < c:
                        pick = i
                        break
                if step == 0:
                    first = local[who[pick]]
                step += 1
                x = who[pick]
                upper = when[pick]

def run_walks(net, obs, beta, D, K=500, seed=0):
    seed_rng(seed)
    R = reduce_network(net, obs.infected, obs.obs_tau)
    M = len(R.ids)
    ident = np.arange(M)
    votes = np.zeros((M, M + 1))
    _walks(votes, ident, ident, R.obs_tau, R.ptr, R.at, R.an, beta, D, K)
    tot = votes.sum(1, keepdims=True)
    return np.where(tot > 0, votes / np.maximum(tot, 1), 1.0 / (M + 1))
