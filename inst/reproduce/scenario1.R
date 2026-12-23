# Scenario 1: 2 families x 2 indexings x 3 sample sizes x 32 configurations = 384 settings,
# each with 100 replicates. One task per setting (array 1-384), or, with DDPRV_CHUNKS = k,
# k single-core tasks per setting (array 1-384k).
source("settings.R")   # run from inst/reproduce
grid <- expand.grid(config = 1:32, n = c(200, 400, 800), index = c("tail", "scale"),
                    family = c("frechet", "gpd"), stringsAsFactors = FALSE)
args <- commandArgs(trailingOnly = TRUE)
tasks <- if (length(args)) as.integer(args) else task_id()
for (t in tasks) {
  st <- split_task(t); g <- grid[st$setting, ]
  run_scenario1(g$n, g$family, g$index, configs = g$config, reps = st$reps,
                out_dir = file.path(RESULTS, "scenario1"), signs = SIGNS_S1,
                prior = PRIOR, mcmc = MCMC_S1)
  for (crit in c("AIC", "BIC"))
    run_vgam_benchmark(1, g$n, g$family, g$index, crit, configs = g$config, reps = st$reps,
                       out_dir = file.path(RESULTS, "oracle"), signs = SIGNS_S1)
}
