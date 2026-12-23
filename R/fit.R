#' Hyperparameters of the LDDP mixture
#'
#' Base measure \eqn{\beta \mid \sigma^2 \sim N(\mu_0, \tau\sigma^2 I)},
#' \eqn{\sigma^2 \sim IG(a_{\sigma^2}, b_{\sigma^2})}, and concentration
#' parameter \eqn{M \sim Gamma(a_M, b_M)} (shape and rate). Defaults are those
#' of Section 6.1 of the manuscript (Version 3).
#'
#' @param mu0 Prior mean of the coefficients; a scalar (recycled) or a vector of
#'   length `p + 1` (intercept first).
#' @param tau Prior variance multiplier of the coefficients.
#' @param a_sigma2,b_sigma2 Shape and scale of the inverse-gamma prior on the
#'   kernel scale \eqn{\sigma^2}.
#' @param a_M,b_M Shape and rate of the gamma prior on \eqn{M}.
#' @examples
#' # Intercept and two slopes, with prior mean 2 for the concentration M.
#' ddp_prior(mu0 = c(0, 0, 0), tau = 5, a_sigma2 = 3, b_sigma2 = 1,
#'           a_M = 2, b_M = 1)
#' @return A list.
#' @export
ddp_prior <- function(mu0 = 0, tau = 10, a_sigma2 = 2, b_sigma2 = 1, a_M = 0.1, b_M = 0.1) {
  stopifnot(tau > 0, a_sigma2 > 0, b_sigma2 > 0, a_M > 0, b_M > 0)
  list(mu0 = mu0, tau = tau, a_sigma2 = a_sigma2, b_sigma2 = b_sigma2, a_M = a_M, b_M = b_M)
}

#' MCMC settings
#'
#' The default sampler (Version 4) combines the Gibbs updates of Version 3 with
#' three moves that make it mix at large sample sizes: an annealed joint move
#' of the model indicator with the allocations (and, for the augmented Laplace
#' sampler, the latent scales); sequentially allocated merge-split updates of
#' the allocations (Gaussian kernel and augmented Laplace sampler); and, for the
#' Laplace kernel, updates of the component parameters with the exact Laplace
#' likelihood. [ddp_mcmc_v3()] gives the algorithm of Version 3.
#'
#' @param n_iter Total number of iterations.
#' @param burn Number of initial iterations discarded.
#' @param thin Keep every `thin`-th iteration after burn-in.
#' @param n_gamma_flips Number of single-coordinate Metropolis-Hastings updates
#'   of the model indicator per iteration, conditional on the allocations
#'   (Version 3; not used by the direct Laplace sampler).
#' @param keep_alloc Store component allocations?
#' @param alloc_thin Additional thinning of stored allocations.
#' @param verbose Print progress every 1000 iterations.
#' @param update_M,update_v Update the concentration parameter and the latent
#'   scales (set to `FALSE` only for testing; the sampler then targets the
#'   conditional posterior given their initial values).
#' @param anneal_every Perform the annealed joint move every `anneal_every`
#'   iterations (0 switches it off).
#' @param n_anneal Number of annealing steps \eqn{T}; `NULL` gives
#'   `min(1000, max(50, round(n / 5)))`.
#' @param anneal_tmin Smallest positive value of the prior-variance factor
#'   \eqn{t}; default `0.1 / (n tau)`.
#' @param n_split_merge Number of merge-split updates per iteration.
#' @param n_split_merge_anneal Number of merge-split updates within each
#'   annealing step.
#' @param exact_theta Augmented Laplace sampler: add an update of the component
#'   parameters with the latent scales integrated out.
#' @param laplace_method Laplace kernel: `"direct"` keeps the component
#'   parameters in the state and uses the Laplace likelihood (Algorithm 8 of
#'   Neal, 2000, for the allocations); `"augmented"` uses the normal-exponential
#'   representation with latent scales and integrates out the component
#'   parameters (Version 3).
#' @param m_aux Number of auxiliary components in Algorithm 8.
#' @param ... Further settings, for testing.
#' @return A list.
#' @export
ddp_mcmc <- function(n_iter = 10000, burn = 2000, thin = 3, n_gamma_flips = 1,
                     keep_alloc = FALSE, alloc_thin = 10, verbose = FALSE,
                     update_M = TRUE, update_v = TRUE,
                     anneal_every = 20, n_anneal = NULL, anneal_tmin = NULL,
                     n_split_merge = 5, n_split_merge_anneal = 1,
                     exact_theta = TRUE, laplace_method = c("direct", "augmented"), m_aux = 3, ...) {
  laplace_method <- match.arg(laplace_method)
  stopifnot(n_iter > burn, thin >= 1, n_gamma_flips >= 0, alloc_thin >= 1,
            anneal_every >= 0, is.null(n_anneal) || n_anneal >= 2)
  list(n_iter = as.integer(n_iter), burn = as.integer(burn), thin = as.integer(thin),
       n_gamma_flips = as.integer(n_gamma_flips), keep_alloc = keep_alloc,
       alloc_thin = as.integer(alloc_thin), verbose = verbose,
       update_M = update_M, update_v = update_v,
       anneal_every = as.integer(anneal_every), n_anneal = if (is.null(n_anneal)) NA_integer_ else as.integer(n_anneal),
       anneal_tmin = if (is.null(anneal_tmin)) -1 else anneal_tmin,
       n_split_merge = as.integer(n_split_merge), n_split_merge_anneal = as.integer(n_split_merge_anneal),
       exact_theta = as.numeric(exact_theta), laplace_method = laplace_method, m_aux = as.integer(m_aux), ...)
}

#' MCMC settings of Version 3
#'
#' The algorithm of Version 3 (Supplementary Section S5): Gibbs updates with
#' latent scales and single-coordinate updates of the model indicator given the
#' allocations and latent scales. Kept to reproduce the published results and
#' to illustrate its slow mixing at large sample sizes.
#'
#' @inheritParams ddp_mcmc
#' @return A list.
#' @export
ddp_mcmc_v3 <- function(n_iter = 10000, burn = 2000, thin = 3, keep_alloc = FALSE,
                        alloc_thin = 10, verbose = FALSE, ...) {
  ddp_mcmc(n_iter, burn, thin, n_gamma_flips = 1, keep_alloc = keep_alloc, alloc_thin = alloc_thin,
           verbose = verbose, anneal_every = 0, n_split_merge = 0, n_split_merge_anneal = 0,
           exact_theta = FALSE, laplace_method = "augmented", ...)
}

#' Initial values
#'
#' @param gamma Initial model indicator (length `p`); default includes all predictors.
#' @param n_clusters Number of initial components, formed from quantiles of the
#'   log-response (as in the code used for the submitted version).
#' @param M Initial concentration parameter.
#' @param s Optional initial allocation (overrides `n_clusters`).
#' @param v Optional initial latent scales (Laplace kernel); default 1/2.
#' @return A list.
#' @export
ddp_init <- function(gamma = NULL, n_clusters = 2, M = 1, s = NULL, v = NULL) {
  list(gamma = gamma, n_clusters = n_clusters, M = M, s = s, v = v)
}

#' Fit the LDDP mixture with predictor selection
#'
#' Fits model (4) of the manuscript to `z = log(y)`: a linear dependent
#' Dirichlet process mixture with a Laplace (default) or Gaussian kernel, a
#' spike-and-slab base measure with a model indicator shared by all
#' components, and a prior on the model space. Sampling follows Algorithm 1
#' (Section 5.1 and Supplementary Section S5).
#'
#' @param y Positive response vector.
#' @param X Numeric matrix or data frame of predictors, without an intercept.
#' @param kernel `"laplace"` or `"gaussian"`.
#' @param model_prior A model-space prior, see [model_priors].
#' @param prior Hyperparameters, see [ddp_prior()].
#' @param mcmc MCMC settings, see [ddp_mcmc()].
#' @param init Initial values, see [ddp_init()].
#' @param scale_y Standardize the log-response before fitting (as in the manuscript).
#' @return An object of class `ddpsel`.
#' @examples
#' X <- sim_design(n = 60, p = 2, seed = 12)$X
#' y <- sim_regression(X, beta = c(0.5, 2, 0),
#'                     family = "frechet", index = "scale")$y
#' set.seed(21)
#' fit <- fit_ddp(y, X, mcmc = ddp_mcmc(n_iter = 600, burn = 200, thin = 4))
#' summary(fit)
#' @export
fit_ddp <- function(y, X, kernel = c("laplace", "gaussian"), model_prior = model_prior_womack(1),
                    prior = ddp_prior(), mcmc = ddp_mcmc(), init = ddp_init(), scale_y = TRUE) {
  kernel <- match.arg(kernel)
  if (any(!is.finite(y)) || any(y <= 0)) stop("y must be positive and finite.")
  n <- length(y)
  X <- check_X(X, n)
  p <- ncol(X)
  z <- log(y)
  center <- if (scale_y) mean(z) else 0
  sdz <- if (scale_y) stats::sd(z) else 1
  zs <- (z - center) / sdz
  Xi <- cbind(1, X)
  mu0 <- rep_len(prior$mu0, p + 1)
  hyper <- c(prior[c("tau", "a_sigma2", "b_sigma2", "a_M", "b_M")], list(mu0 = mu0))

  gamma0 <- if (is.null(init$gamma)) rep(1L, p) else as.integer(init$gamma)
  if (length(gamma0) != p || any(!gamma0 %in% 0:1)) stop("init$gamma must be a 0/1 vector of length p.")
  if (is.null(init$s)) {
    nc <- max(1, min(init$n_clusters, n))
    s0 <- if (nc == 1) rep(0L, n) else
      as.integer(cut(zs, breaks = stats::quantile(zs, seq(0, 1, length.out = nc + 1)),
                     include.lowest = TRUE, labels = FALSE)) - 1L
  } else s0 <- as.integer(init$s) - min(init$s)
  v0 <- if (is.null(init$v)) rep(0.5, n) else as.numeric(init$v)
  init_c <- list(s = s0, v = v0, M = init$M, gamma = gamma0)

  lps <- log_prior_by_size(model_prior, p)
  if (is.na(mcmc$n_anneal)) mcmc$n_anneal <- as.integer(min(1000, max(50, round(n / 5))))
  t0 <- proc.time()[["elapsed"]]
  direct <- kernel == "laplace" && identical(mcmc$laplace_method, "direct")
  out <- if (direct) .ddp_mcmc_lap_cpp(zs, Xi, hyper, mcmc, init_c, lps) else
    .ddp_mcmc_cpp(zs, Xi, hyper, mcmc, init_c, lps, kernel == "laplace")
  elapsed <- proc.time()[["elapsed"]] - t0

  colnames(out$gamma) <- colnames(X)
  comp <- out$components
  beta <- comp$beta
  colnames(beta) <- c("(Intercept)", colnames(X))
  structure(list(
    gamma = out$gamma, M = out$M, K = out$K, loglik = out$loglik,
    components = list(draw = comp$draw, n = comp$n, sigma2 = comp$sigma2, beta = beta),
    alloc = if (mcmc$keep_alloc) out$alloc else NULL,
    trace = out$trace, accepted = out$accepted, proposed = out$proposed,
    accepted_split_merge = out$accepted_split_merge, proposed_split_merge = out$proposed_split_merge,
    accepted_anneal = out$accepted_anneal, proposed_anneal = out$proposed_anneal,
    anneal = list(log_ratio = out$anneal_log_ratio, move = out$anneal_adding,
                  increments = matrix(out$anneal_incr, ncol = mcmc$n_anneal, byrow = TRUE)), n_visited = out$n_visited,
    last_state = out$state,
    kernel = kernel, model_prior = model_prior, prior = prior, mcmc = mcmc,
    n = n, p = p, xnames = colnames(X), center = center, scale = sdz,
    X = X, y = y, elapsed = elapsed, call = match.call()
  ), class = "ddpsel")
}

#' Run several chains with dispersed starting values
#'
#' Chains run in parallel through `future.apply` (set a plan with
#' `future::plan()`), with independent random-number streams.
#'
#' @inheritParams fit_ddp
#' @param n_chains Number of chains.
#' @param inits Optional list of [ddp_init()] objects, one per chain.
#' @param ... Further arguments passed to [fit_ddp()].
#' @return An object of class `ddpsel_chains` (a list of fits).
#' @export
fit_ddp_chains <- function(y, X, n_chains = 4, inits = NULL, ...) {
  p <- ncol(as.matrix(X))
  if (is.null(inits)) {
    inits <- lapply(seq_len(n_chains), function(ch) {
      g <- switch(1 + (ch - 1) %% 4,
                  rep(1L, p), rep(0L, p),
                  as.integer(seq_len(p) %% 2 == 1), as.integer(seq_len(p) %% 2 == 0))
      ddp_init(gamma = g, n_clusters = c(2, 1, 5, 10)[1 + (ch - 1) %% 4], M = c(1, 0.5, 2, 5)[1 + (ch - 1) %% 4])
    })
  }
  if (!requireNamespace("future.apply", quietly = TRUE)) {
    fits <- lapply(seq_len(n_chains), function(ch) fit_ddp(y, X, init = inits[[ch]], ...))
  } else {
    fits <- future.apply::future_lapply(seq_len(n_chains), function(ch) fit_ddp(y, X, init = inits[[ch]], ...),
                                        future.seed = TRUE)
  }
  structure(fits, class = "ddpsel_chains")
}
