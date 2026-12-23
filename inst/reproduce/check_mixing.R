# Mixing check of the Version 4 sampler before the full simulation runs.
# For the largest sample size of each scenario, 20 replicates are fitted twice,
# from the null and from the full model, with the default annealing length T and
# with 3T. A replicate passes if the two chains agree on the highest posterior
# probability model and on every inclusion probability within 0.1.
#
# Tasks (SLURM array 1-21, or task numbers as arguments):
#   1-16  Scenario 1 (n = 800): 2 families x 2 indexings x 4 configurations
#   17-20 Scenario 2 (n = 1600, p = 20): 2 families x 2 indexings
#   21    Scenario 3 (n = 1600, random design)
# Run without arguments outside SLURM to print the summary.
#
# Single-core mode (DDPRV_CHECK_SPLIT=1): one task per replicate and annealing
# length, 840 tasks (rep fastest, then T, then setting), which start sooner on a
# busy cluster. Files already computed are skipped; `Rscript check_mixing.R missing`
# prints the ids of the single-core tasks still to run.
source("settings.R")   # run from inst/reproduce
out <- file.path(RESULTS, "check_mixing"); dir.create(out, recursive = TRUE, showWarnings = FALSE)
REPS_CHECK <- 1:20

s1 <- expand.grid(scenario = 1, n = 800, family = c("frechet", "gpd"), index = c("tail", "scale"),
                  config = as.character(c(2, 11, 22, 32)), stringsAsFactors = FALSE)
s2 <- expand.grid(scenario = 2, n = 1600, family = c("frechet", "gpd"), index = c("tail", "scale"),
                  config = "-", stringsAsFactors = FALSE)
s3 <- data.frame(scenario = 3, n = 1600, family = "frechet_mix", index = "scale", config = "-")
grid <- rbind(s1, s2, s3)

two_starts <- function(y, X, mcmc) {
  p <- ncol(X)
  fits <- lapply(list(null = rep(0L, p), full = rep(1L, p)), function(g)
    fit_ddp(y, X, model_prior = model_prior_womack(1), prior = PRIOR, mcmc = mcmc, init = ddp_init(gamma = g)))
  incl <- sapply(fits, inclusion_probs)
  if (is.null(dim(incl))) incl <- matrix(incl, nrow = 1)
  list(inclusion = incl, hpm = sapply(fits, function(f) paste(hpm(f), collapse = "")),
       max_diff = max(abs(incl[, 1] - incl[, 2])),
       agree = identical(hpm(fits[[1]]), hpm(fits[[2]])) && max(abs(incl[, 1] - incl[, 2])) <= 0.1,
       acceptance = sapply(fits, acceptance_rates), seconds = sapply(fits, function(f) f$elapsed))
}

SPLIT <- identical(Sys.getenv("DDPRV_CHECK_SPLIT"), "1")
split_grid <- expand.grid(rep = REPS_CHECK, Tm = c(1, 3), setting = seq_len(nrow(grid)))
file_of <- function(t, Tm, reps) {
  g <- grid[t, ]; T0 <- as.integer(min(1000, max(50, round(g$n / 5))))
  file.path(out, sprintf("chk_s%d_%s_%s_cfg%s_T%d_rep%03d.rds", g$scenario, g$family, g$index, g$config, T0 * Tm, reps))
}
args <- commandArgs(trailingOnly = TRUE)
if (identical(args, "missing")) {
  miss <- which(!file.exists(mapply(file_of, split_grid$setting, split_grid$Tm, split_grid$rep)))
  cat(paste(miss, collapse = ","), "\n"); quit(save = "no")
}
tasks <- if (length(args)) as.integer(args) else if (nzchar(Sys.getenv("SLURM_ARRAY_TASK_ID"))) task_id() else integer(0)
jobs <- if (SPLIT) split_grid[tasks, ] else
  do.call(rbind, lapply(tasks, function(t) expand.grid(rep = REPS_CHECK, Tm = c(1, 3), setting = t)))
for (t in unique(jobs$setting)) {
  g <- grid[t, ]
  n <- g$n
  T0 <- as.integer(min(1000, max(50, round(n / 5))))
  for (Tm in unique(jobs$Tm[jobs$setting == t])) {
    reps <- jobs$rep[jobs$setting == t & jobs$Tm == Tm]
    mc <- if (g$scenario == 2) MCMC_S2 else MCMC_S1
    mc$n_anneal <- T0 * Tm
    files <- file_of(t, Tm, reps)
    if (g$scenario == 1) {
      d <- sim_design(n, 5); beta <- scenario_beta(5, all_models(5)[as.integer(g$config), ], SIGNS_S1)
      gen <- function(r) { set.seed(r); list(y = sim_regression(d$X, beta, g$family, g$index)$y, X = d$X) }
    } else if (g$scenario == 2) {
      d <- sim_design(n, 20); beta <- scenario_beta(20, c(rep(1, 5), rep(0, 15)), "scenario2")
      gen <- function(r) { set.seed(r); list(y = sim_regression(d$X, beta, g$family, g$index)$y, X = d$X) }
    } else {
      gen <- function(r) {
        set.seed(r); x <- sample(c(0, 1), n, replace = TRUE)
        list(y = r_frechet_mix(x, mix_pars_v3()), X = matrix(x, ncol = 1, dimnames = list(NULL, "x1")))
      }
    }
    ddpRV:::run_replicates(reps, files, function(r) {
      dat <- gen(r)
      c(list(task = t, rep = r, T = T0 * Tm), g, two_starts(dat$y, dat$X, mc))
    })
  }
}

# Summary (run after all tasks): proportion of replicates in which the chains agree
if (length(args) == 0 && identical(Sys.getenv("SLURM_ARRAY_TASK_ID"), "")) {
  res <- lapply(list.files(out, full.names = TRUE), readRDS)
  if (length(res)) {
    tab <- do.call(rbind, lapply(res, function(r) data.frame(scenario = r$scenario, family = r$family,
      index = r$index, config = r$config, T = r$T, agree = r$agree, max_diff = r$max_diff,
      minutes = sum(r$seconds) / 60)))
    print(aggregate(cbind(agree, max_diff, minutes) ~ scenario + family + index + config + T, tab, mean))
  }
}
