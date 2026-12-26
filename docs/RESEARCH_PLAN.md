# Research plan (written before the main experiments were run)

## Question
Given the final outbreak and a few infection times, how well can we recover who
infected whom on a real temporal contact network, and are the stated
probabilities trustworthy?

## Hypotheses
- H1. Posterior samplers that respect temporal order beat contact-order and
  contact-count heuristics on infector accuracy and Brier score.
- H2. Under the correct model, an exact sampler is calibrated (stated confidence
  matches observed accuracy).
- H3. Forward sequential Monte Carlo (SMC) degrades as the number of contact
  events grows (weight degeneracy).
- H4. Even the exact posterior leaves most infectors uncertain: the limit is the
  information in the data, not only the algorithm.

## Primary outcomes
Infector (parent) accuracy and multiclass Brier score on non-index infected
people, on two SocioPatterns networks, with 25% of infection times observed.

## Secondary outcomes
Full-chain recovery, index-case accuracy, expected calibration error, 90%
credible-set coverage and size, runtime against number of events.

## Analysis
Paired bootstrap over outbreaks (the outbreak, not the person, is the unit).
Outbreaks with fewer than 10 infections are excluded; this selection depends only
on observed data (final infection status), so it does not bias a posterior.
Tuning seeds (< 1000) are disjoint from evaluation seeds (>= 1000).
