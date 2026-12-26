"""Choose the SMC proposal (guide) and potential (twist) on tuning seeds only."""
import sys, time; sys.path.insert(0, "src")
import numpy as np
from hiddenpaths.data import load
from hiddenpaths.sim import draw_outbreak, observe
from hiddenpaths.smc import run_smc

D = 86400
for name, beta in (("hospital", 0.005), ("primaryschool", 0.004)):
    net = load(name)
    cases = []
    for s in range(100, 112):
        out, rng = draw_outbreak(net, beta, D, s)
        cases.append((out, observe(out, 0.25, rng)))
    for guide in (2, 4, 8):
        for twist in (1.5, 2, 2.5):
            t = time.time()
            d = [run_smc(net, o, beta, D, 1000, guide=guide, twist=twist, seed=1)[2] for _, o in cases]
            ok = [x for x in d if not x["failed"]]
            print(name, f"guide={guide} twist={twist} success={len(ok)}/{len(d)}",
                  f"medianESS={np.median([x['ess'] for x in ok]) if ok else 0:.1f} {time.time()-t:.0f}s", flush=True)
