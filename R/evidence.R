#' Marginal likelihood of a model by sequential Monte Carlo
#'
#' Estimates \eqn{\log m(z \mid x, \gamma)} for the Laplace kernel. The default
#' method (`"data"`) adds the observations one at a time, in a random order,
#' to a population of `N` particles (a particle filter for the Dirichlet
#' process mixture): each new observation is allocated among the occupied
#' components and `m_aux` fresh components from the base measure, the weight
#' of a particle is an unbiased estimate of the one-step predictive density,
#' and when the effective sample size falls below `ess_frac * N` the particles
#' are resampled and moved by `n_moves` sweeps of the direct Laplace sampler on
#' the observations added so far. Method `"tempering"` instead raises the
#' likelihood to a power that increases from 0 to 1; it tends to lose
#' components at large `n` and is kept for comparison. In both cases the
#' estimate of \eqn{m} is unbiased; the Monte Carlo error is assessed by
#' repeating the run with different seeds. With few predictors, posterior
#' model probabilities follow by enumerating all models ([model_probs_smc()]),
#' which avoids moves between models.
#'
#' @param y Positive responses.
#' @param X Predictor matrix (without intercept).
#' @param gamma 0/1 vector of included predictors.
#' @param prior Hyperparameters, see [ddp_prior()].
#' @param N Number of particles.
#' @param ess_frac Resampling threshold (data method) or target effective
#'   sample size (tempering method), as a fraction of `N`.
#' @param n_moves Sweeps of the sampler at each resampling time or temperature.
#' @param m_aux Auxiliary components from the base measure.
#' @param M Fixed concentration parameter; `NULL` (default) gives it its
#'   gamma prior.
#' @param scale_y Standardize the log-response, as in [fit_ddp()]. All models
#'   compared must use the same standardization.
#' @param method `"data"` or `"tempering"`.
#' @param max_steps Maximum number of temperatures (tempering method).
#' @param seed Random seed (also determines the order of the observations).
#' @param M_ref Shape and rate of the gamma reference distribution of `M` at
#'   \eqn{\lambda = 0} (tempering method).
#' @param n_split_merge Data method: at each move, number of merge-split updates
#'   of the allocations in the augmented representation (latent scales drawn
#'   given the component parameters, which are then integrated out); 0 uses only
#'   the direct sampler.
#' @return A list with `log_evidence` (on the scale of the standardized
#'   log-response, which cancels in Bayes factors) and diagnostics.
#' @export
evidence_smc <- function(y, X, gamma, prior = ddp_prior(), N = 64, ess_frac = 0.5, n_moves = 2,
                         m_aux = 3, M = NULL, scale_y = TRUE, method = c("data", "tempering"),
                         max_steps = 5000, seed = 1, M_ref = c(2, 2), n_split_merge = 10) {
  method <- match.arg(method)
  n <- length(y)
  X <- check_X(X, n); p <- ncol(X)
  z <- log(y)
  zs <- if (scale_y) (z - mean(z)) / stats::sd(z) else z
  hyper <- c(prior[c("tau", "a_sigma2", "b_sigma2", "a_M", "b_M")], list(mu0 = rep_len(prior$mu0, p + 1)))
  gamma <- as.integer(gamma); stopifnot(length(gamma) == p)
  with_seed(seed, {
    t0 <- proc.time()[["elapsed"]]
    out <- if (method == "data") {
      ord <- sample.int(n) - 1L
      .smc_data_lap_cpp(zs, cbind(1, X), hyper, gamma, ord, as.integer(N), ess_frac, as.integer(n_moves),
                        as.integer(m_aux), is.null(M), if (is.null(M)) 1 else M, as.integer(n_split_merge))
    } else {
      .smc_evidence_lap_cpp(zs, cbind(1, X), hyper, gamma, as.integer(N), ess_frac, as.integer(n_moves),
                            as.integer(m_aux), is.null(M), if (is.null(M)) 1 else M, as.integer(max_steps),
                            M_ref[1], M_ref[2])
    }
    out$elapsed <- proc.time()[["elapsed"]] - t0
  })
  if (method == "tempering" && !out$completed) warning("The tempering did not reach lambda = 1; increase max_steps.")
  out$gamma <- gamma
  out
}

#' Posterior model probabilities by enumeration and SMC marginal likelihoods
#'
#' @inheritParams evidence_smc
#' @param model_prior Prior on the model space.
#' @param models Matrix of models (rows); default all \eqn{2^p} models.
#' @param n_rep Independent SMC runs per model; their estimates of \eqn{m} are
#'   averaged on the natural scale.
#' @param ... Passed to [evidence_smc()].
#' @return A data frame with one row per model: log marginal likelihood (and
#'   its standard error across runs), log prior and posterior probability.
#' @export
model_probs_smc <- function(y, X, model_prior = model_prior_womack(1), prior = ddp_prior(),
                            models = NULL, n_rep = 2, ...) {
  p <- ncol(as.matrix(X))
  if (is.null(models)) models <- as.matrix(all_models(p))
  lps <- log_prior_by_size(model_prior, p)
  rows <- lapply(seq_len(nrow(models)), function(r) {
    g <- models[r, ]
    le <- sapply(seq_len(n_rep), function(k) evidence_smc(y, X, g, prior = prior, seed = 1000 * r + k, ...)$log_evidence)
    data.frame(model = paste(g, collapse = ""), size = sum(g),
               log_evidence = logsumexp(le) - log(n_rep),
               se = if (n_rep > 1) stats::sd(le) / sqrt(n_rep) else NA_real_,
               log_prior = lps[sum(g) + 1])
  })
  tab <- do.call(rbind, rows)
  lpost <- tab$log_evidence + tab$log_prior
  tab$prob <- exp(lpost - logsumexp(lpost))
  tab[order(-tab$prob), ]
}
