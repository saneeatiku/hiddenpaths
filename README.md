# hiddenpaths: who infected whom on temporal contact networks?

A reproducible benchmark of infector attribution under partial observation, with
emphasis on **calibrated** probabilities. SocioPatterns hospital and primary-school
contacts, simulated SIR outbreaks, MCMC, SMC, time-respecting walks and heuristics.

| Infector correct (25% of times observed) | Hospital | Primary school |
|---|---|---|
| MCMC (tempered) | 51% | 55% |
| SMC (with fallback) | 45% | 41% |
| Time-respecting walks | 43% | 41% |
| Best heuristic (contact share) | 28% | 29% |

Full write-up: [paper/REPORT.md](paper/REPORT.md). All tables: [results/SUMMARY.md](results/SUMMARY.md).

## Reproduce
```bash
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py                 # pinned mirror, checksummed
pytest -q                                       # exactness tests, about 1 min
python scripts/exactness_report.py
for x in main robust particles scaling; do python scripts/run_experiments.py $x; done
python scripts/analyze.py
```
The runner skips results already saved, so **move `results/*.jsonl` aside first**
to recompute from scratch. Allow a few hours on one CPU core. Outbreaks and
samplers are seeded; timings depend on hardware.

## Layout
    src/hiddenpaths/  data, simulator, mcmc, smc, walks, heuristics, metrics
    tests/            checks against brute-force enumeration
    scripts/          download, tuning, experiments, analysis
    results/ figures/ saved outputs
    docs/             research plan and deviations

## Before you use it
Outbreaks are simulated. Do not use this to assign blame to real people: see
[ETHICS.md](ETHICS.md). Data terms: [DATA.md](DATA.md).

## AI assistance
Code, experiments and text were produced with Claude (Anthropic). Review them
before presenting this work as your own research, and follow your venue's
disclosure rules.
