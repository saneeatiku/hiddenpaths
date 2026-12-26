"""Temporal contact networks in a compact (CSR) form that numba can use."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

INF = 1 << 60          # "never infected"
SEED_TIME = -1         # the index case is infectious from just before the first contact

@dataclass
class Network:
    name: str
    n: int
    t: np.ndarray      # contact times (seconds from first contact), sorted
    u: np.ndarray
    v: np.ndarray
    ptr: np.ndarray    # CSR: contacts of node x are at[ptr[x]:ptr[x+1]]
    at: np.ndarray     # contact time, sorted within each node
    an: np.ndarray     # partner

def make_network(name, t, u, v, n=None):
    t = np.asarray(t, np.int64); u = np.asarray(u, np.int64); v = np.asarray(v, np.int64)
    lo, hi = np.minimum(u, v), np.maximum(u, v)
    keep = lo != hi
    rows = np.unique(np.stack([t[keep], lo[keep], hi[keep]], 1), axis=0)  # sorted by time
    t, u, v = rows[:, 0], rows[:, 1], rows[:, 2]
    n = int(max(u.max(), v.max()) + 1) if n is None else n
    src = np.concatenate([u, v]); dst = np.concatenate([v, u]); tt = np.concatenate([t, t])
    order = np.lexsort((dst, tt, src))
    ptr = np.zeros(n + 1, np.int64)
    np.add.at(ptr, src + 1, 1)
    return Network(name, n, t, u, v, np.cumsum(ptr), tt[order], dst[order])

def load(name, root="data"):
    """name is 'hospital' or 'primaryschool'. Node identifiers are relabelled 0..n-1."""
    raw = np.loadtxt(Path(root) / f"{name}.dat", usecols=(0, 1, 2), dtype=np.int64)
    ids, inv = np.unique(raw[:, 1:], return_inverse=True)
    inv = inv.reshape(-1, 2)
    return make_network(name, raw[:, 0] - raw[:, 0].min(), inv[:, 0], inv[:, 1], len(ids))

def refine(net, f):
    """Split every contact into f consecutive sub-contacts (times multiplied by f).
    With beta/f and D*f the same outbreak remains valid while events grow f-fold."""
    t = np.concatenate([net.t * f + i for i in range(f)])
    return make_network(f"{net.name}/{f}", t, np.tile(net.u, f), np.tile(net.v, f), net.n)

def thin(net, keep, rng):
    """Keep each contact with probability `keep` (models missing sensor data)."""
    m = rng.random(len(net.t)) < keep
    return make_network(net.name, net.t[m], net.u[m], net.v[m], net.n)

@dataclass
class Reduced:
    """The network restricted to what the likelihood needs once we know who was
    ever infected. People are relabelled 0..M-1 (order of `ids`). Contacts with
    never-infected people only matter through how many fall inside each person's
    infectious window, so they are stored as a sorted list of times."""
    ids: np.ndarray
    ptr: np.ndarray      # CSR over infected-infected contacts
    at: np.ndarray
    an: np.ndarray
    xptr: np.ndarray     # CSR over times of contacts with never-infected people
    xt: np.ndarray
    obs_tau: np.ndarray  # observed time per infected person, -2 if hidden

def reduce_network(net, ids, obs_tau):
    ids = np.asarray(ids, np.int64)
    local = np.full(net.n, -1, np.int64); local[ids] = np.arange(len(ids))
    ptr, xptr, at, an, xt = [0], [0], [], [], []
    for x in ids:
        t = net.at[net.ptr[x]:net.ptr[x + 1]]
        y = local[net.an[net.ptr[x]:net.ptr[x + 1]]]
        at.append(t[y >= 0]); an.append(y[y >= 0]); xt.append(t[y < 0])
        ptr.append(ptr[-1] + int((y >= 0).sum())); xptr.append(xptr[-1] + int((y < 0).sum()))
    return Reduced(ids, np.array(ptr, np.int64), np.concatenate(at).astype(np.int64),
                   np.concatenate(an).astype(np.int64), np.array(xptr, np.int64),
                   np.concatenate(xt).astype(np.int64), np.asarray(obs_tau, np.int64)[ids])
