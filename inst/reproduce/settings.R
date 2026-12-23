# Common settings for the reproduction scripts (Version 3 of the manuscript).
suppressPackageStartupMessages(library(ddpRV))
RESULTS <- Sys.getenv("DDPRV_RESULTS", "results")       # output directory
CORES   <- as.integer(Sys.getenv("SLURM_CPUS_PER_TASK", "1"))
if (requireNamespace("future", quietly = TRUE)) {
  if (CORES > 1) future::plan(future::multicore, workers = CORES) else future::plan(future::sequential)
}
PRIOR   <- ddp_prior(mu0 = 0, tau = 10, a_sigma2 = 2, b_sigma2 = 1, a_M = 0.1, b_M = 0.1)
# Version 4 sampler (direct Laplace sampler with annealed model moves); the
# annealing length T defaults to min(1000, max(50, n / 5)), one move every 20
# iterations. MCMC_V3 reproduces the algorithm of Version 3.
MCMC_S1 <- ddp_mcmc(n_iter = 10000, burn = 2000, thin = 3)
MCMC_S2 <- ddp_mcmc(n_iter = 50000, burn = 2000, thin = 3)
MCMC_S3 <- ddp_mcmc(n_iter = 10000, burn = 2000, thin = 3)
MCMC_EEG <- ddp_mcmc(n_iter = 50000, burn = 2000, thin = 3, n_anneal = 500, anneal_every = 50)
MCMC_V3 <- ddp_mcmc_v3(n_iter = 10000, burn = 2000, thin = 3)
REPS    <- 1:100
# Signs of the coefficients in Scenario 1: "alternating" as stated in the
# manuscript, or "original" for the random signs (seed 1000) of the old code.
SIGNS_S1 <- Sys.getenv("DDPRV_SIGNS_S1", "alternating")
# Task numbers. DDPRV_TASK_OFFSET is added to the SLURM array index, so that
# arrays longer than the cluster's MaxArraySize can be submitted in pieces.
task_id <- function() as.integer(Sys.getenv("SLURM_ARRAY_TASK_ID", "1")) +
  as.integer(Sys.getenv("DDPRV_TASK_OFFSET", "0"))
# Single-core chunks: with DDPRV_CHUNKS = k, each setting of a scenario script is
# split into k tasks that share its replicates (task t -> setting ceiling(t / k)).
# Replicates already computed are skipped, so chunked and unchunked runs mix.
CHUNKS <- as.integer(Sys.getenv("DDPRV_CHUNKS", "1"))
split_task <- function(t) {
  setting <- (t - 1) %/% CHUNKS + 1
  chunk <- (t - 1) %% CHUNKS + 1
  list(setting = setting, reps = REPS[cut(seq_along(REPS), CHUNKS, labels = FALSE) == chunk])
}
