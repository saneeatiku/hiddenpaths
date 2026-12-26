# Changes made after the research plan was written
1. MCMC: parallel tempering added after enumeration showed the single-site sampler was wrong.
2. SMC: added pruning, lookahead and an auxiliary potential after it failed on real data; settings chosen on seeds 100–111 (`results/smc_tuning.txt`).
3. The likelihood was restricted to the ever-infected subnetwork (exact; speed).
4. MCMC runs shortened to fit a one-core machine (main: 2 chains x 600 sweeps).
5. Fewer outbreaks in secondary studies: robustness 20 hospital / 10 school; particle study 10 per network (reference 2 x 1,500 sweeps).
6. Scaling design replaced. Tiling the contact sequence also changed outbreak size, so it was discarded and contacts were split instead, keeping the outbreak fixed.
