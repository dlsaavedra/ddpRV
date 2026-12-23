# Scenario 2: p = 20 (and p = 50 for Version 4). Tasks: 2 families x 2 indexings x
# 4 sample sizes x 3 model-space priors = 48 settings, each with 100 replicates.
# One task per setting (array 1-48), or k single-core tasks per setting with DDPRV_CHUNKS = k.
source("settings.R")   # run from inst/reproduce
priors <- list(womack = model_prior_womack(1), bernoulli = model_prior_bernoulli(0.5),
               betabinom = model_prior_betabinom(1, 1))
grid <- expand.grid(n = c(200, 400, 800, 1600), index = c("tail", "scale"),
                    family = c("frechet", "gpd"), prior = names(priors), stringsAsFactors = FALSE)
P <- as.integer(Sys.getenv("DDPRV_P", "20"))
args <- commandArgs(trailingOnly = TRUE)
tasks <- if (length(args)) as.integer(args) else task_id()
for (t in tasks) {
  st <- split_task(t); g <- grid[st$setting, ]
  run_scenario2(g$n, g$family, g$index, reps = st$reps, p = P,
                out_dir = file.path(RESULTS, paste0("scenario2_p", P)),
                model_prior = priors[[g$prior]], prior = PRIOR, mcmc = MCMC_S2,
                keep_trace = (g$prior == "womack"))
  if (g$prior == "womack") for (crit in c("AIC", "BIC"))
    run_vgam_benchmark(2, g$n, g$family, g$index, crit, reps = st$reps, p = P,
                       out_dir = file.path(RESULTS, paste0("oracle_p", P)))
}
