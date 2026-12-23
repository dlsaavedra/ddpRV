# Monte Carlo drivers for the simulation study (Section 6) and the application
# (Section 7). Every replicate is saved as one RDS file and skipped if it
# already exists, so runs can be interrupted, resumed, split across SLURM array
# tasks and run in parallel with future.apply. Replicate r always uses
# set.seed(r) before generating the data, so results do not depend on the
# worker that runs it.

run_replicates <- function(reps, files, fun, parallel = TRUE) {
  todo <- which(!file.exists(files))
  one <- function(j) {
    res <- fun(reps[j])
    saveRDS(res, files[j])
    invisible(NULL)
  }
  if (length(todo) > 0) {
    if (parallel && requireNamespace("future.apply", quietly = TRUE)) {
      future.apply::future_lapply(todo, one, future.seed = NULL)
    } else lapply(todo, one)
  }
  invisible(files)
}

#' Coefficients of Scenarios 1 and 2
#'
#' @param p Number of predictors.
#' @param active 0/1 vector of active predictors (length p).
#' @param signs `"alternating"`, giving \eqn{(1, -1, 1, \ldots)} as stated in the
#'   manuscript for Scenario 1, `"scenario2"`, giving
#'   \eqn{(-1, 1, -1, 1, -1, -1, 0, \ldots)}, or a numeric vector of length
#'   `p + 1` (for example `sim_design(n, p)$signs`, the random signs of the
#'   original code).
#' @return Coefficient vector of length `p + 1`, intercept first.
#' @export
scenario_beta <- function(p, active, signs = "alternating") {
  if (is.character(signs)) {
    s <- switch(signs,
      alternating = rep(c(1, -1), length.out = p + 1),
      scenario2 = c(-1, 1, -1, 1, -1, -1, rep(0, max(0, p - 5)))[seq_len(p + 1)],
      stop("Unknown signs."))
  } else s <- signs
  s * c(1, active)
}

#' Run Scenario 1 (all configurations of five predictors)
#'
#' For each configuration of active predictors and each replicate, generates
#' data from the Fréchet or GPD regression, fits the model and saves the
#' posterior probability of each of the \eqn{2^p} models and the selected model.
#'
#' @param n Sample size.
#' @param family `"frechet"` or `"gpd"`.
#' @param index `"tail"` or `"scale"`.
#' @param configs Indices of the configurations (rows of `all_models(p)`).
#' @param reps Replicate indices (seeds).
#' @param out_dir Directory for the per-replicate RDS files.
#' @param p Number of predictors.
#' @param signs Coefficient signs, see [scenario_beta()].
#' @param kernel,model_prior,prior,mcmc Passed to [fit_ddp()].
#' @param parallel Use `future.apply` across replicates.
#' @return Invisibly, the paths of the result files.
#' @export
run_scenario1 <- function(n, family = c("frechet", "gpd"), index = c("tail", "scale"),
                          configs = 1:32, reps = 1:100, out_dir = "results/scenario1", p = 5,
                          signs = "alternating", kernel = "laplace",
                          model_prior = model_prior_womack(1), prior = ddp_prior(),
                          mcmc = ddp_mcmc(10000, 2000, 3), parallel = TRUE) {
  family <- match.arg(family); index <- match.arg(index)
  d <- sim_design(n, p)
  if (identical(signs, "original")) signs <- d$signs
  models <- all_models(p)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  for (cf in configs) {
    beta <- scenario_beta(p, models[cf, ], signs)
    files <- file.path(out_dir, sprintf("s1_%s_%s_%s_n%d_cfg%02d_rep%03d.rds", kernel, family, index, n, cf, reps))
    run_replicates(reps, files, function(r) {
      set.seed(r)
      y <- sim_regression(d$X, beta, family, index)$y
      fit <- fit_ddp(y, d$X, kernel = kernel, model_prior = model_prior, prior = prior, mcmc = mcmc)
      list(scenario = 1, n = n, family = family, index = index, config = cf, rep = r,
           gamma_true = models[cf, ], probs = prob_of_models(fit, models), hpm = hpm(fit),
           acceptance = acceptance_rates(fit)[["anneal"]], elapsed = fit$elapsed)
    }, parallel = parallel)
  }
  invisible(out_dir)
}

#' Run Scenario 2 (twenty predictors)
#'
#' @inheritParams run_scenario1
#' @param beta Coefficients (intercept first); default from [scenario_beta()]
#'   with `signs = "scenario2"`.
#' @param keep_trace Save the per-iteration traces of the model size and log
#'   conditional marginal likelihood (for diagnostics).
#' @export
run_scenario2 <- function(n, family = c("frechet", "gpd"), index = c("tail", "scale"), reps = 1:100,
                          out_dir = "results/scenario2", p = 20, beta = NULL, kernel = "laplace",
                          model_prior = model_prior_womack(1), prior = ddp_prior(),
                          mcmc = ddp_mcmc(50000, 2000, 3), keep_trace = FALSE, parallel = TRUE) {
  family <- match.arg(family); index <- match.arg(index)
  d <- sim_design(n, p)
  if (is.null(beta)) beta <- scenario_beta(p, rep(1, p), "scenario2")
  gamma_true <- as.integer(beta[-1] != 0)
  tag <- paste0(model_prior$type, if (!is.null(model_prior$zeta0)) model_prior$zeta0 else "")
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  files <- file.path(out_dir, sprintf("s2_%s_%s_%s_%s_p%d_n%d_rep%03d.rds", kernel, tag, family, index, p, n, reps))
  run_replicates(reps, files, function(r) {
    set.seed(r)
    y <- sim_regression(d$X, beta, family, index)$y
    fit <- fit_ddp(y, d$X, kernel = kernel, model_prior = model_prior, prior = prior, mcmc = mcmc)
    g <- hpm(fit)
    list(scenario = 2, n = n, p = p, family = family, index = index, prior = tag, rep = r,
         gamma_true = gamma_true, hpm = g, class = classify_model(g, gamma_true),
         confusion = confusion_counts(g, gamma_true), inclusion = inclusion_probs(fit),
         acceptance = acceptance_rates(fit)[["anneal"]], n_visited = fit$n_visited,
         elapsed = fit$elapsed, sec_per_iter = fit$elapsed / mcmc$n_iter,
         trace = if (keep_trace) fit$trace else NULL)
  }, parallel = parallel)
}

#' Run the VGAM benchmarks of Scenarios 1 and 2
#'
#' @inheritParams run_scenario1
#' @param scenario 1 or 2.
#' @param criterion `"AIC"` or `"BIC"`.
#' @export
run_vgam_benchmark <- function(scenario = 1, n, family = c("frechet", "gpd"), index = c("tail", "scale"),
                               criterion = c("AIC", "BIC"), configs = 1:32, reps = 1:100,
                               out_dir = "results/vgam", p = if (scenario == 1) 5 else 20,
                               signs = if (scenario == 1) "alternating" else "scenario2", parallel = TRUE) {
  family <- match.arg(family); index <- match.arg(index); criterion <- match.arg(criterion)
  d <- sim_design(n, p)
  if (identical(signs, "original")) signs <- d$signs
  models <- if (scenario == 1) all_models(p) else matrix(1, 1, p)
  if (scenario == 2) configs <- 1
  colnames(d$X) <- paste0("x", seq_len(p))
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  for (cf in configs) {
    beta <- scenario_beta(p, models[cf, ], signs)
    gamma_true <- as.integer(beta[-1] != 0)
    files <- file.path(out_dir, sprintf("vgam_s%d_%s_%s_%s_n%d_cfg%02d_rep%03d.rds", scenario, criterion, family, index, n, cf, reps))
    run_replicates(reps, files, function(r) {
      set.seed(r)
      y <- sim_regression(d$X, beta, family, index)$y
      st <- vgam_stepwise(y, d$X, family, criterion)
      g <- st$gamma
      list(scenario = scenario, n = n, family = family, index = index, criterion = criterion,
           config = cf, rep = r, gamma_true = gamma_true, hpm = g,
           class = if (is.null(g)) NA else classify_model(g, gamma_true),
           confusion = if (is.null(g)) NA else confusion_counts(g, gamma_true), n_failed = st$n_failed)
    }, parallel = parallel)
  }
  invisible(out_dir)
}

#' Run Scenario 3 (Fréchet mixture with a binary predictor)
#'
#' Saves, for each replicate, the posterior mean and 95\% bands of the
#' log-survival function and of the density on fixed grids, the effective tail
#' index at the levels `y0`, the conditional quantiles at `probs` (with 95\%
#' intervals) for both groups, and the corresponding quantities from a
#' single Fréchet fit with `VGAM`.
#'
#' @inheritParams run_scenario1
#' @param pars Mixture parameters, see [mix_pars_v3()].
#' @param design `"random"` (binary predictor drawn once with seed 1000 and
#'   responses drawn independently in each replicate) or `"quantile"` (for each
#'   group, responses at the mixture quantiles of equally spaced levels up to
#'   0.999, as described in Version 3).
#' @param y0 Levels for the effective tail index.
#' @param probs Levels for the quantiles.
#' @param vgam Also fit the VGAM Fréchet benchmark.
#' @export
run_scenario3 <- function(n, reps = 1:100, out_dir = "results/scenario3", pars = mix_pars_v3(),
                          design = c("random", "quantile"), y0 = 10^(2:5),
                          probs = c(0.95, 0.99, 0.995, 0.999), kernel = "laplace",
                          model_prior = model_prior_womack(1), prior = ddp_prior(),
                          mcmc = ddp_mcmc(10000, 2000, 3), vgam = TRUE, parallel = TRUE) {
  design <- match.arg(design)
  set.seed(1000)
  s <- sample(c(0, 1), n, replace = TRUE)
  X <- matrix(s, ncol = 1, dimnames = list(NULL, "x1"))
  qgrid <- c(seq(0.8, 0.99, by = 0.005), seq(0.991, 0.999, by = 0.001))
  grids <- lapply(0:1, function(g) q_frechet_mix(qgrid, g, pars))
  bulk <- lapply(0:1, function(g) seq(1e-3, q_frechet_mix(0.9, g, pars), length.out = 200))
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  files <- file.path(out_dir, sprintf("s3_%s_%s_n%d_rep%03d.rds", kernel, design, n, reps))
  run_replicates(reps, files, function(r) {
    set.seed(r)
    y <- if (design == "random") r_frechet_mix(s, pars) else {
      ys <- numeric(n)
      for (g in 0:1) { ids <- which(s == g); ys[ids] <- q_frechet_mix(seq(0, 0.999, length.out = length(ids) + 2)[-c(1, length(ids) + 2)], g, pars) }
      ys
    }
    fit <- fit_ddp(y, X, kernel = kernel, model_prior = model_prior, prior = prior, mcmc = mcmc)
    out <- list(scenario = 3, n = n, rep = r, design = design, probs_model = prob_of_models(fit, all_models(1)),
                groups = list())
    for (g in 0:1) {
      sv <- predict_survival(fit, g, grids[[g + 1]])
      dn <- predict_density(fit, g, bulk[[g + 1]])
      out$groups[[g + 1]] <- list(
        survival = list(grid = grids[[g + 1]], mean = sv$mean, lower = sv$lower, upper = sv$upper,
                        truth = s_frechet_mix(grids[[g + 1]], g, pars)),
        density = list(grid = bulk[[g + 1]], mean = dn$mean, lower = dn$lower, upper = dn$upper,
                       truth = d_frechet_mix(bulk[[g + 1]], g, pars)),
        tail_index = tail_index_eff(fit, g, y0),
        quantile = c(predict_quantile(fit, g, probs)[c("probs", "predictive", "median", "mean", "lower", "upper")],
                     list(truth = q_frechet_mix(probs, g, pars))))
    }
    if (vgam) {
      st <- tryCatch(oracle_fit(pmax(y, 0.1), X, "x1", "frechet"), error = function(e) NULL)
      out$vgam <- if (is.null(st)) NULL else lapply(0:1, function(g) {
        pr <- vgam_predict(st, c(x1 = g), "frechet", probs = probs, grid = grids[[g + 1]])
        list(quantile = pr$quantile, survival = pr$survival)
      })
    }
    out
  }, parallel = parallel)
}

#' EEG data
#'
#' Spectral power of alpha- and beta-band electroencephalography recordings
#' of 30 participants under six conditions (Palacios Ramirez et al., 2025).
#'
#' @format A data frame with 7,506 rows: `alpha` and `beta` (spectral power,
#'   \eqn{\mu V^2}), `condition` (factor with levels Mathematics, Relaxation,
#'   Music, Color, Video, Relax and think), `id` and `time`.
"eeg"

#' Fit the EEG application
#'
#' @param band `"alpha"` or `"beta"`.
#' @param kernel,model_prior,prior,mcmc Passed to [fit_ddp()].
#' @param seed Seed.
#' @param init Initial values, see [ddp_init()]; chains are run from the null and
#'   the full model to check convergence.
#' @return A `ddpsel` fit, with predictors the indicators of each condition
#'   relative to Mathematics.
#' @export
run_eeg <- function(band = c("alpha", "beta"), kernel = "laplace", model_prior = model_prior_womack(1),
                    prior = ddp_prior(), mcmc = ddp_mcmc(50000, 2000, 3, n_anneal = 500, anneal_every = 50),
                    seed = 1, init = ddp_init()) {
  band <- match.arg(band)
  X <- stats::model.matrix(~ condition, data = ddpRV::eeg)[, -1]
  colnames(X) <- sub("^condition", "", colnames(X))
  set.seed(seed)
  fit_ddp(ddpRV::eeg[[band]], X, kernel = kernel, model_prior = model_prior, prior = prior, mcmc = mcmc,
          init = init)
}

#' Collect saved replicate results
#'
#' @param out_dir Directory with RDS files.
#' @param pattern Regular expression selecting files.
#' @return A list of results.
#' @export
collect_results <- function(out_dir, pattern = "\\.rds$") {
  files <- list.files(out_dir, pattern = pattern, full.names = TRUE)
  lapply(files, readRDS)
}

#' Tables of the simulation study
#'
#' `table_model_class()` gives the frequency of M1--M4 by sample size
#' (Table 2 and Tables S1--S7); `table_confusion()` the average confusion
#' counts (Tables S8--S13); `pixel_matrix()` the Monte Carlo average of the
#' posterior probabilities (or the frequency of selection) of each model for
#' each true configuration (Figure 4 and Figures S1--S3).
#'
#' @param results List of replicate results from [collect_results()].
#' @param what For `pixel_matrix()`, `"prob"` (average posterior probability)
#'   or `"hpm"` (frequency of selection).
#' @name sim_tables
NULL

#' @rdname sim_tables
#' @export
table_model_class <- function(results) {
  df <- data.frame(n = sapply(results, `[[`, "n"),
                   class = sapply(results, function(r) if (is.null(r$class)) NA else r$class))
  tab <- table(factor(df$class, levels = c("M1", "M2", "M3", "M4")), df$n)
  sweep(tab, 2, colSums(tab), "/")
}

#' @rdname sim_tables
#' @export
table_confusion <- function(results) {
  ns <- sort(unique(sapply(results, `[[`, "n")))
  sapply(ns, function(nn) {
    rr <- results[sapply(results, `[[`, "n") == nn]
    rowMeans(sapply(rr, `[[`, "confusion"))
  }, simplify = TRUE) |> `colnames<-`(paste0("n=", ns))
}

#' @rdname sim_tables
#' @export
pixel_matrix <- function(results, what = c("prob", "hpm")) {
  what <- match.arg(what)
  p <- length(results[[1]]$gamma_true)
  models <- all_models(p)
  cfg <- sapply(results, `[[`, "config")
  out <- matrix(0, nrow(models), nrow(models), dimnames = list(gamma_string(models), gamma_string(models)))
  for (cf in sort(unique(cfg))) {
    rr <- results[cfg == cf]
    out[cf, ] <- if (what == "prob") rowMeans(sapply(rr, `[[`, "probs")) else
      as.numeric(table(factor(sapply(rr, function(r) gamma_string(r$hpm)), levels = gamma_string(models)))) / length(rr)
  }
  out
}
