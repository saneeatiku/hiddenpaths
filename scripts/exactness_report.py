"""Distance to the exact posterior on small enumerable networks."""
import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
import numpy as np
from test_exactness import cases, exact_posterior, run_mcmc, run_smc
from hiddenpaths.walks import run_walks
from hiddenpaths.heuristics import earliest_contact, contact_share, foremost_tree

res = {}
for i, (net, obs) in enumerate(cases(30)):
    T = exact_posterior(net, obs, 0.35, 25)
    P = {"earliest": earliest_contact(net, obs), "contact_share": contact_share(net, obs),
         "foremost": foremost_tree(net, obs, 25), "walks": run_walks(net, obs, 0.35, 25, K=5000, seed=i),
         "smc": run_smc(net, obs, 0.35, 25, particles=50000, seed=i)[0],
         "mcmc": run_mcmc(net, obs, 0.35, 25, chains=4, burn=500, samples=8000, seed=i)[0],
         "mcmc_no_tempering": run_mcmc(net, obs, 0.35, 25, chains=4, burn=500, samples=8000, seed=i, ladder=())[0]}
    for m, p in P.items():
        res.setdefault(m, []).append(np.nan if p is None else 0.5 * np.abs(p - T).sum(1).mean())
lines = ["method,mean_tv,max_tv,networks"] + [
    f"{m},{np.nanmean(v):.4f},{np.nanmax(v):.4f},{int(np.isfinite(v).sum())}" for m, v in res.items()]
(ROOT / "results" / "exactness.csv").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
