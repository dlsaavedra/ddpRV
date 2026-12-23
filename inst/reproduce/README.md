# Reproducing the numerical results

Run the scripts from a copy of this directory (`inst/reproduce`); on NLHPC see `slurm/array.slurm`. Each script processes one
or more *tasks*; locally pass task numbers as arguments, on NLHPC submit a SLURM
array (`slurm/array.slurm`). Every Monte Carlo replicate is saved as an RDS file
and skipped if it already exists, so runs can be resumed and split freely.
Replicate `r` uses `set.seed(r)` before generating its data.

| Manuscript object | Script | Tasks | Approximate cost* |
|---|---|---|---|
| Figure 4, Figures S1–S3 (Scenario 1, all configurations) | `scenario1.R` | 384 | ~3 s per chain at n = 400; 38,400 chains |
| Table 2, Tables S1–S13 (Scenario 2, p = 20; Womack, Bernoulli, beta-binomial) | `scenario2.R` | 48 | ~2 min per 50,000-iteration chain at n = 1,600 |
| Scenario 2 with p = 50 (Version 4) | `DDPRV_P=50 scenario2.R` | 48 | to be benchmarked |
| Figure 5, Tables 3–4, Figure S4 (Scenario 3) | `scenario3.R` | 4 | ~15 s per chain at n = 1,600 |
| Tables 5–6, Figures 6, S5–S10, sensitivity (EEG), null and full starts | `eeg.R` | 24 | ~2–3 h per 50,000-iteration chain (T = 500, one move every 50 iterations) |
| EEG posterior model probabilities by enumeration (32 models, SMC marginal likelihoods) | `eeg_evidence.R` | 64 × R (R = 4 runs) | ~30 min per run with N = 512 particles (to be benchmarked) |
| Mixing check before the full simulation runs | `check_mixing.R` | 21 | 5–7 min per chain at n = 800 |
| Aggregation into tables | `make_tables.R` | — | seconds |

*Single core, measured in development with the Version 3 sampler; the Version 4
sampler adds about 2T sweeps per annealed move (T = min(1000, max(50, n/5)),
one move every 20 iterations by default). To be benchmarked on NLHPC.
Every configuration should be checked by running chains from the null and the
full model (`fit_ddp_chains()`, `compare_chains()`).

Environment variables: `DDPRV_CHUNKS` (split each setting of a scenario script into that many single-core tasks), `DDPRV_TASK_OFFSET` (added to the array index, to submit long arrays in pieces), `DDPRV_EVIDENCE_N` (particles, default 512),
`DDPRV_EVIDENCE_RUNS` (independent runs per model, default 4), `DDPRV_RESULTS` (output directory), `DDPRV_SIGNS_S1`
(`alternating`, as stated in the manuscript, or `original`, the random signs of
the original code), `DDPRV_P` (20 or 50), `DDPRV_S3_DESIGN` (`random` or
`quantile`).
