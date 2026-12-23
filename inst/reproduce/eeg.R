# EEG application: both bands, Laplace and Gaussian kernels, and the sensitivity
# analysis (Version 4), each from the null and from the full model (24 tasks). Each fit is saved as an RDS file.
source("settings.R")   # run from inst/reproduce
out <- file.path(RESULTS, "eeg"); dir.create(out, recursive = TRUE, showWarnings = FALSE)
grid <- rbind(
  expand.grid(band = c("alpha", "beta"), kernel = c("laplace", "gaussian"), zeta0 = 1, b_sigma2 = 1,
              stringsAsFactors = FALSE),
  expand.grid(band = c("alpha", "beta"), kernel = "laplace", zeta0 = c(0.5, 2), b_sigma2 = 1,
              stringsAsFactors = FALSE),
  expand.grid(band = c("alpha", "beta"), kernel = "laplace", zeta0 = 1, b_sigma2 = c(0.1, 10),
              stringsAsFactors = FALSE))
# every configuration is run from the null and from the full model
grid <- merge(grid, data.frame(start = c("null", "full")))
args <- commandArgs(trailingOnly = TRUE)
tasks <- if (length(args)) as.integer(args) else task_id()
for (t in tasks) {
  g <- grid[t, ]
  f <- file.path(out, sprintf("eeg_%s_%s_zeta%s_b%s_%s.rds", g$band, g$kernel, g$zeta0, g$b_sigma2, g$start))
  if (file.exists(f)) next
  pr <- PRIOR; pr$b_sigma2 <- g$b_sigma2
  fit <- run_eeg(g$band, kernel = g$kernel, model_prior = model_prior_womack(g$zeta0), prior = pr,
                 mcmc = MCMC_EEG, seed = 1, init = ddp_init(gamma = rep(as.integer(g$start == "full"), 5)))
  saveRDS(fit, f)
}
