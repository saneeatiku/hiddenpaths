"""Choose beta per network from outbreak sizes alone (tuning seeds < 1000)."""
import sys; sys.path.insert(0, "src")
import numpy as np
from hiddenpaths.data import load
from hiddenpaths.sim import simulate

for name, D in (("hospital", 24 * 3600), ("primaryschool", 24 * 3600)):
    net = load(name)
    for beta in (0.001, 0.002, 0.003, 0.005, 0.01):
        sizes = np.array([(simulate(net, beta, D, np.random.default_rng(s)).tau < 1 << 60).sum()
                          for s in range(150)])
        big = sizes[sizes >= 10]
        print(name, net.n, beta, f"P(size>=10)={len(big)/len(sizes):.2f}",
              f"median={np.median(big) if len(big) else 0:.0f}",
              f"IQR={np.percentile(big,[25,75]) if len(big) else 0}")
