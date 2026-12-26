"""Scoring against the simulated truth."""
import numpy as np
from .data import INF

def truth_index(out, obs):
    M = len(obs.infected)
    local = np.full(len(out.tau), M); local[obs.infected] = np.arange(M)
    p = out.parent[obs.infected]
    return np.where(p < 0, M, local[p])

def score(P, out, obs, rng=None):
    """Point predictions are the most probable infector; ties broken at random."""
    rng = np.random.default_rng(0) if rng is None else rng
    M = len(obs.infected)
    y = truth_index(out, obs)
    pred = np.argmax(P + rng.random(P.shape) * 1e-9, axis=1)
    child = np.flatnonzero(y < M)                  # everyone except the index case
    hidden = child[obs.obs_tau[obs.infected[child]] == -2]
    Q = P[child]; yc = y[child]; r = np.arange(len(child))
    onehot = np.zeros_like(Q); onehot[r, yc] = 1
    smooth = 0.999 * Q + 0.001 / (M + 1)
    order = np.argsort(-(Q + rng.random(Q.shape) * 1e-12), axis=1)
    srt = np.take_along_axis(Q, order, 1)
    size = (np.cumsum(srt, 1) < 0.9 - 1e-9).sum(1) + 1
    rank = np.argmax(order == yc[:, None], 1)
    chain = []
    for j in child:
        a, b, seen, ok = j, j, set(), True
        while b < M and y[b] != M or (a < M and pred[a] != M):
            if a >= M or b >= M or a in seen or pred[a] != y[a]:
                ok = False; break
            seen.add(a); a, b = pred[a], y[b]
        chain.append(ok and a == b)
    seed_col = P[:, M] + rng.random(M) * 1e-9
    true_seed = int(np.flatnonzero(y == M)[0])
    correct = (pred[child] == yc)
    return {
        "size": M,
        "acc": float(correct.mean()),
        "acc_hidden": float((pred[hidden] == y[hidden]).mean()) if len(hidden) else np.nan,
        "chain": float(np.mean(chain)),
        "seed_acc": float(np.argmax(seed_col) == true_seed),
        "brier": float(((Q - onehot) ** 2).sum(1).mean()),
        "logloss": float(-np.log(smooth[r, yc]).mean()),
        "expected_acc": float(Q.max(1).mean()),
        "cover90": float((rank < size).mean()),
        "set90": float(size.mean()),
        "conf": np.round(Q[r, pred[child]], 4).tolist(),
        "hit": correct.astype(int).tolist(),
    }

def time_mae(tmean, out, obs):
    """Mean absolute error (hours) of posterior-mean time for hidden, non-index people."""
    x = obs.infected
    m = (obs.obs_tau[x] == -2) & (out.parent[x] >= 0)
    return float(np.abs(tmean[m] - out.tau[x][m]).mean() / 3600) if m.any() else np.nan

def ece(conf, hit, bins=10):
    conf = np.asarray(conf); hit = np.asarray(hit)
    b = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum(abs(hit[b == k].mean() - conf[b == k].mean()) * (b == k).mean()
                     for k in range(bins) if (b == k).any()))
