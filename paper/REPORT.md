# How well can we recover who infected whom on real contact networks?
*A calibration-focused benchmark on two SocioPatterns networks with simulated SIR outbreaks*

## Summary
We simulate outbreaks on real face-to-face contact data, hide most infection times
and ask six methods to name each person's infector with a probability. A
data-augmentation MCMC sampler with parallel tempering was the most accurate
(51% hospital, 55% primary school with 25% of times observed) and was close to
calibrated. Much remains uncertain: for people whose infection time was hidden,
it was right about 40% of the time. A forward particle filter (SMC) was not
clearly better than simple backward walks and was overconfident.

## 1. Question and contribution
Given who was ever infected and a few infection times, can SMC or sampled
time-respecting walks recover the infector of each person, with probabilities
that can be trusted?

This is **not a new inference method**. Belief propagation for epidemic histories
on temporal contacts (Braunstein & Ingrosso 2016; Altarelli et al. 2014), Monte
Carlo source estimators (Antulov-Fantulin et al. 2015), Bayesian outbreak
reconstruction (Jombart et al. 2014) and recent comparisons of source-detection
methods on temporal networks already exist. What this repository adds:

1. infector attribution scored for **calibration** as well as accuracy;
2. samplers checked against **exact enumeration**;
3. two documented failure modes that ordinary diagnostics miss;
4. a runnable benchmark with every per-outbreak result saved.

Our literature search was brief and not systematic, so we make no priority claim.

## 2. Data and generative model
| Network | People | Contact records (20 s) | beta per contact | Infectious period D |
|---|---|---|---|---|
| Hospital ward | 75 | 32,424 | 0.005 | 24 h |
| Primary school | 242 | 125,773 | 0.004 | 24 h |

A contact at time *t* transmits with probability beta if one person was infected
at tau with tau < t <= tau + D and the other is susceptible. One index case,
uniformly chosen, is infectious from just before the first record. With several
simultaneous successful contacts the infector is one of them at random.

**Observed:** the complete set of people ever infected; the exact infection time
of a random fraction rho of them (0, 0.1, 0.25, 0.5); D and beta (except in
robustness runs); and the time (not the identity) of the index infection.
Outbreaks with fewer than 10 infections are redrawn. This selection depends only
on observed data, so it does not bias the posterior.

## 3. Methods
- **earliest**: blame the infected person met first.
- **contact_share**: probability proportional to contacts with each infected person.
- **foremost**: earliest-arrival time-respecting tree from the best index case.
- **walks**: 500 backward time-respecting walks per person, ignoring joint constraints.
- **smc**: 4,000 particles, guided proposal with lookahead, auxiliary potential,
  pruning of impossible particles. If all particles die, contact_share is used.
- **mcmc**: Gibbs updates of hidden infection times, an index-case move, and
  parallel tempering over the penalty for unexplained infections. 2 chains, 300
  burn-in, 600 recorded sweeps in the main experiment.

## 4. Protocol
beta was chosen from outbreak sizes on seeds 0–149. SMC settings were chosen on
seeds 100–111. Evaluation uses seeds 1000 onwards. Every method sees the same
outbreak and observations. The main experiment has 30 outbreaks per network and
observed fraction. Intervals are bootstrap intervals over outbreaks. All tables
are in `results/SUMMARY.md`.

## 5. Results
### 5.1 Verification
On 30 small networks (6 people, 40 contacts) mean total variation distance from the
exact posterior was 0.0037 (MCMC), 0.0044 (SMC), 0.24 (walks), 0.37
(contact_share), 0.49 (foremost) and 0.60 (earliest). See `results/exactness.csv`.

### 5.2 Accuracy and calibration (25% of times observed)
| Method | Accuracy H | Accuracy PS | Brier H | Brier PS | ECE H | ECE PS |
|---|---|---|---|---|---|---|
| mcmc | 0.51 | 0.55 | 0.59 | 0.56 | 0.025 | 0.022 |
| smc | 0.45 | 0.41 | 0.73 | 0.81 | 0.176 | 0.218 |
| walks | 0.43 | 0.41 | 0.69 | 0.69 | 0.071 | 0.113 |
| contact_share | 0.28 | 0.29 | 0.84 | 0.84 | 0.056 | 0.070 |
| foremost | 0.24 | 0.24 | 1.52 | 1.53 | 0.769 | 0.778 |
| earliest | 0.11 | 0.17 | 1.75 | 1.61 | 0.864 | 0.805 |

H = hospital, PS = primary school. ECE is computed on the top choice. For
foremost and earliest, which output certainty, the large ECE is expected.
MCMC beat every other method in paired comparisons on accuracy and Brier score
(95% intervals exclude zero). contact_share has a low ECE but little accuracy:
calibration alone does not show a method is informative.

MCMC's 90% candidate sets covered the true infector 92% (H) and 94% (PS) of the
time, with 5–6 candidates on average. It recovered the whole chain back to the
index case for 13% and 20% of people.

![accuracy](../figures/accuracy.png)
![calibration](../figures/calibration.png)

### 5.3 SMC
SMC returned no posterior in 10/120 hospital and 48/120 school runs. Where it did,
it still trailed MCMC on the same runs (Brier 0.78 vs 0.63, and 0.75 vs 0.55).
With 32,000 particles its mean distance from the MCMC reference was still 0.22
(H) and 0.30 (PS), against 0.04–0.05 between reference chains. Success fell as
outbreaks grew. This applies to **this** filter; particle MCMC, resample-move or
a better lookahead might do much better.

### 5.4 Robustness (MCMC accuracy, 25% observed)
| Condition | Hospital (20 outbreaks) | School (10 outbreaks) |
|---|---|---|
| correct | 0.52 | 0.58 |
| beta halved / doubled | 0.52 / 0.52 | 0.58 / 0.57 |
| beta learned | 0.52 | 0.59 |
| D halved | 0.36 | 0.41 |
| D doubled | 0.50 | 0.54 |
| gamma-distributed durations | 0.46 | 0.54 |
| 20% of contacts missing | 0.47 | 0.53 |

Assuming too short an infectious period was by far the most damaging error
(ECE also rose to 0.20 and 0.12). When in doubt, a longer D was the safer choice.
Misspecified runs allow rare unexplained infections (1e-6).

### 5.5 Runtime
The same outbreak was kept while each contact was split into 1, 2, 4 and 8
sub-contacts. Runtime of walks, SMC and MCMC grew about linearly with events
(exponents 0.88–1.01). See `figures/runtime.png`. This isolates event count; it
does not measure scaling with population or outbreak size.

## 6. Hypotheses
- **H1** (temporal samplers beat heuristics): supported.
- **H2** (exact sampler is calibrated): largely supported.
- **H3** (SMC degrades as events grow): **not supported as stated.** With the
  outbreak fixed, adding events showed no clear trend in SMC failure (4 outbreaks,
  weak test). Failure tracked the number of infected people instead, an
  exploratory finding.
- **H4** (much uncertainty is intrinsic): consistent with the data. MCMC's mean
  top probability (0.52, 0.54) matched its accuracy (0.51, 0.55). This holds
  under this model and observation scheme, and MCMC only approximates the posterior.

## 7. Two failure modes worth knowing
1. **Agreeing chains can all be wrong.** Single-site MCMC could not reach valid
   histories that need several times changed at once. Split R-hat was about 1.00.
   Enumeration exposed it, and tempering fixed it on the test networks (maximum
   distance over 30 networks: 0.007 with tempering, 0.14 without).
2. **Dead particles can keep full weight.** If an outbreak goes extinct in a
   particle and this is only checked at the end, resampling never removes it.

## 8. Limitations
- Simulated outbreaks; no validation against real transmission data.
- Complete knowledge of who was infected, no false positives or missed cases.
- SIR without a latent period; index infection time known.
- Short MCMC runs: median distance between two chains about 0.08; 3–6% of runs
  had R-hat > 1.1. Tempering swap rates were low (4–8%).
- Accuracy pools people with observed and hidden times (both are in SUMMARY.md).
- Chain recovery uses each person's most probable infector, not a joint tree.
- Two networks, short recordings, one disease parameter setting each.
- No belief-propagation baseline (the most important missing comparison).

## 9. Changes from the research plan
The plan is in `docs/RESEARCH_PLAN.md`; changes are in `docs/DEVIATIONS.md`.

## References
1. Vanhems P. et al. (2013). Estimating potential infection transmission routes in hospital wards using wearable proximity sensors. *PLoS ONE* 8:e73970.
2. Stehlé J. et al. (2011). High-resolution measurements of face-to-face contact patterns in a primary school. *PLoS ONE* 6:e23176.
3. Braunstein A., Ingrosso A. (2016). Inference of causality in epidemics on temporal contact networks. *Sci. Rep.* 6:27538.
4. Altarelli F. et al. (2014). Bayesian inference of epidemics on networks via belief propagation. *Phys. Rev. Lett.* 112:118701.
5. Antulov-Fantulin N. et al. (2015). Identification of patient zero in static and temporal networks. *Phys. Rev. Lett.* 114:248701.
6. Jombart T. et al. (2014). Bayesian reconstruction of disease outbreaks by combining epidemiologic and genomic data. *PLoS Comput. Biol.* 10:e1003457.
7. Finding Patient Zero in Temporal Contact Networks: A Comparative Study. arXiv:2611.23175.
