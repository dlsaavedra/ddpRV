# Scenario 3: Fréchet mixture with a binary predictor. 4 sample sizes (k tasks each with DDPRV_CHUNKS = k).
source("settings.R")   # run from inst/reproduce
ns <- c(200, 400, 800, 1600)
DESIGN <- Sys.getenv("DDPRV_S3_DESIGN", "random")   # or "quantile"
args <- commandArgs(trailingOnly = TRUE)
tasks <- if (length(args)) as.integer(args) else task_id()
for (t in tasks) {
  st <- split_task(t)
  run_scenario3(ns[st$setting], reps = st$reps, out_dir = file.path(RESULTS, "scenario3"),
                design = DESIGN, prior = PRIOR, mcmc = MCMC_S3)
}
