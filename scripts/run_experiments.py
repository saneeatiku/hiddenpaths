"""Resumable experiment runner.  python scripts/run_experiments.py main|robust|particles|scaling
Each finished (condition, outbreak) is appended to results/<name>.jsonl and skipped
on the next call. --budget stops cleanly after that many seconds."""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from hiddenpaths.data import load, refine, thin, INF
from hiddenpaths.sim import draw_outbreak, observe, Outbreak, Observation
from hiddenpaths.mcmc import run_mcmc
from hiddenpaths.smc import run_smc
from hiddenpaths.walks import run_walks
from hiddenpaths.heuristics import earliest_contact, contact_share, foremost_tree
from hiddenpaths.metrics import score, time_mae

H = 3600
NETS = {"hospital": 0.005, "primaryschool": 0.004}     # beta per 20 s contact
D = 24 * H                                             # infectious period
SMC = dict(particles=4000, guide=8.0, twist=2.5)
LOG_EPS = float(np.log(1e-6))                          # used under misspecification
ROBUST = ["correct", "beta_half", "beta_double", "beta_learned", "D_half", "D_double",
          "gamma_durations", "missing_20pct"]

def setup(net, beta, k, rho, condition="correct"):
    """Outbreak k and its observations; identical for every method."""
    shape = 3.0 if condition == "gamma_durations" else None
    out, _ = draw_outbreak(net, beta, D, 1000 + k, gamma_shape=shape)
    obs = observe(out, rho, np.random.default_rng([k, int(rho * 100)]))
    return out, obs

def timed(f):
    t = time.perf_counter(); r = f()
    return r, time.perf_counter() - t

def evaluate(net, out, obs, beta, k, methods, seen=None, b_inf=None, d_inf=D, mcmc_kw=None):
    seen = net if seen is None else seen          # the network the inference sees
    b = beta if b_inf is None else b_inf
    res = {}
    share = contact_share(seen, obs)
    for m in methods:
        extra, tmean = {}, None
        if m == "earliest":
            P, sec = timed(lambda: earliest_contact(seen, obs))
        elif m == "contact_share":
            P, sec = timed(lambda: contact_share(seen, obs))
        elif m == "foremost":
            P, sec = timed(lambda: foremost_tree(seen, obs, d_inf))
        elif m == "walks":
            P, sec = timed(lambda: run_walks(seen, obs, b, d_inf, seed=k))
        elif m == "smc":
            (P, tmean, extra), sec = timed(lambda: run_smc(seen, obs, b, d_inf, seed=k, **SMC))
            if P is None:
                P = share                        # documented fallback
        elif m == "mcmc":
            kw = dict(chains=2, burn=300, samples=600, seed=k); kw.update(mcmc_kw or {})
            (P, tmean, extra), sec = timed(lambda: run_mcmc(seen, obs, b, d_inf, **kw))
        r = score(P, out, obs)
        r.update(extra); r["seconds"] = sec
        if tmean is not None:
            r["time_mae_h"] = time_mae(tmean, out, obs)
        res[m] = r
    return res

def tasks(name):
    if name == "main":
        for k in range(30):
            for net in NETS:
                for rho in (0.0, 0.1, 0.25, 0.5):
                    yield dict(net=net, k=k, rho=rho)
    elif name == "robust":
        for k in range(20):
            for net in NETS:
                if net == "primaryschool" and k >= 10:
                    continue
                for c in ROBUST:
                    yield dict(net=net, k=k, condition=c)
    elif name == "particles":
        for k in range(10):
            for net in NETS:
                yield dict(net=net, k=k)
    elif name == "scaling":
        for k in range(4):
            for net in NETS:
                for f in (1, 2, 4, 8):
                    yield dict(net=net, k=k, factor=f)

def run_one(name, task, cache):
    base = cache.setdefault(task["net"], load(task["net"], ROOT / "data"))
    beta, k = NETS[task["net"]], task["k"]
    all_methods = ["earliest", "contact_share", "foremost", "walks", "smc", "mcmc"]
    if name == "main":
        out, obs = setup(base, beta, k, task["rho"])
        return evaluate(base, out, obs, beta, k, all_methods)
    if name == "robust":
        c = task["condition"]
        out, obs = setup(base, beta, k, 0.25, c)
        kw, seen, b, d = {}, base, beta, D
        if c != "correct":
            kw["log_eps"] = LOG_EPS
        if c == "beta_half": b = beta / 2
        if c == "beta_double": b = beta * 2
        if c == "beta_learned": kw = {"learn_beta": True}
        if c == "D_half": d = D // 2
        if c == "D_double": d = D * 2
        if c == "missing_20pct": seen = thin(base, 0.8, np.random.default_rng([k, 9]))
        return evaluate(base, out, obs, beta, k, ["foremost", "walks", "mcmc"],
                        seen=seen, b_inf=b, d_inf=d, mcmc_kw=kw)
    if name == "particles":
        out, obs = setup(base, beta, k, 0.25)
        ref, _, refd = run_mcmc(base, obs, beta, D, chains=2, burn=300, samples=1500, seed=k + 77)
        res = {"reference": dict(score(ref, out, obs), **refd)}
        for n in (500, 2000, 8000, 32000):
            (P, _, d), sec = timed(lambda: run_smc(base, obs, beta, D, particles=n,
                                                   guide=SMC["guide"], twist=SMC["twist"], seed=k))
            r = dict(d, seconds=sec)
            if P is not None:
                r.update(score(P, out, obs))
                r["tv_to_reference"] = float(0.5 * np.abs(P - ref).sum(1).mean())
            res[f"smc_{n}"] = r
        return res
    if name == "scaling":
        f = task["factor"]
        net = refine(base, f)
        # same outbreak and same observations at every factor; only the events grow
        o, ob = setup(base, beta, k, 0.25)
        scale = lambda x: np.where((x >= 0) & (x < INF), x * f, x)
        out = Outbreak(scale(o.tau), o.parent, o.seed)
        obs = Observation(ob.infected, scale(ob.obs_tau))
        res = evaluate(net, out, obs, beta / f, k, all_methods, d_inf=D * f,
                       mcmc_kw=dict(chains=1, burn=100, samples=200))
        res["_meta"] = {"events": int(len(net.t)), "infected": int(len(obs.infected))}
        return res

def warmup():
    net = load("hospital", ROOT / "data")
    out, obs = setup(net, 0.005, 999, 0.25)
    evaluate(net, out, obs, 0.005, 0, ["walks", "smc", "mcmc"],
             mcmc_kw=dict(chains=1, burn=2, samples=6, learn_beta=True))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["main", "robust", "particles", "scaling"])
    ap.add_argument("--budget", type=float, default=1e9)
    a = ap.parse_args()
    start = time.time()
    path = ROOT / "results" / f"{a.name}.jsonl"
    done = set()
    if path.exists():
        done = {json.dumps(json.loads(l)["task"], sort_keys=True) for l in path.open()}
    todo = [t for t in tasks(a.name) if json.dumps(t, sort_keys=True) not in done]
    if todo:
        warmup()
    cache, longest = {}, 0.0
    for i, t in enumerate(todo):
        if time.time() - start + longest * 1.2 > a.budget:
            break
        t0 = time.time()
        res = run_one(a.name, t, cache)
        longest = max(longest * 0.9, time.time() - t0)
        with path.open("a") as f:
            f.write(json.dumps({"task": t, "methods": res}) + "\n")
    else:
        i = len(todo)
    print(f"{a.name}: {len(done) + i} done, {len(todo) - i} remaining, {time.time() - start:.0f}s")
