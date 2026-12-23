#' Fréchet and generalized Pareto distributions
#'
#' Fréchet with location 0: \eqn{F(y) = \exp\{-(y/s)^{-\alpha}\}}.
#' Generalized Pareto with location 0 and shape \eqn{\xi > 0}:
#' \eqn{F(y) = 1 - (1 + \xi y/\sigma)^{-1/\xi}}. Random generation uses the
#' same inversion formulas as `VGAM::rfrechet()` and `VGAM::rgpd()`, so a given
#' seed reproduces the samples of the code used for the submitted version.
#'
#' @param n Number of draws.
#' @param y,q Quantiles (response values).
#' @param p Probabilities.
#' @param scale Scale parameter (vectorized).
#' @param shape Tail index \eqn{\alpha} (Fréchet) or shape \eqn{\xi} (GPD).
#' @name rv_distributions
NULL

#' @rdname rv_distributions
#' @export
r_frechet <- function(n, scale = 1, shape) scale * (-log(stats::runif(n)))^(-1 / shape)
#' @rdname rv_distributions
#' @export
d_frechet <- function(y, scale = 1, shape) {
  u <- (y / scale)^(-shape)
  ifelse(y > 0, shape / scale * (y / scale)^(-1 - shape) * exp(-u), 0)
}
#' @rdname rv_distributions
#' @export
p_frechet <- function(q, scale = 1, shape) ifelse(q > 0, exp(-(q / scale)^(-shape)), 0)
#' @rdname rv_distributions
#' @export
s_frechet <- function(q, scale = 1, shape) ifelse(q > 0, -expm1(-(q / scale)^(-shape)), 1)
#' @rdname rv_distributions
#' @export
q_frechet <- function(p, scale = 1, shape) scale * (-log(p))^(-1 / shape)

#' @rdname rv_distributions
#' @export
r_gpd <- function(n, scale = 1, shape) scale * ((stats::runif(n))^(-shape) - 1) / shape
#' @rdname rv_distributions
#' @export
d_gpd <- function(y, scale = 1, shape) ifelse(y >= 0, (1 + shape * y / scale)^(-1 / shape - 1) / scale, 0)
#' @rdname rv_distributions
#' @export
p_gpd <- function(q, scale = 1, shape) ifelse(q >= 0, 1 - (1 + shape * q / scale)^(-1 / shape), 0)
#' @rdname rv_distributions
#' @export
s_gpd <- function(q, scale = 1, shape) ifelse(q >= 0, (1 + shape * q / scale)^(-1 / shape), 1)
#' @rdname rv_distributions
#' @export
q_gpd <- function(p, scale = 1, shape) scale * ((1 - p)^(-shape) - 1) / shape

#' Fixed design for Scenarios 1 and 2
#'
#' Reproduces the design of the simulation code: after `set.seed(seed)`, the
#' signs of the coefficients are drawn by `sample(c(-1, 1), p + 1, replace = TRUE)`
#' and the predictors are independent standard normal variables. The design is
#' kept fixed across Monte Carlo replicates.
#'
#' @param n Sample size.
#' @param p Number of predictors (without the intercept).
#' @param seed Seed.
#' @return A list with `X` (n x p, no intercept) and `signs` (length p + 1).
#' @export
sim_design <- function(n, p, seed = 1000) {
  set.seed(seed)
  signs <- sample(c(-1, 1), size = p + 1, replace = TRUE)
  X <- matrix(stats::rnorm(n * p), nrow = n)
  colnames(X) <- paste0("x", seq_len(p))
  list(X = X, signs = signs)
}

#' Regression data from the Fréchet or generalized Pareto distribution
#'
#' With linear predictor \eqn{\eta_i = (1, x_i^\top)\beta}, the predictors act
#' either on the tail index (`index = "tail"`: Fréchet \eqn{\alpha_i = e^{\eta_i/2}},
#' scale 1; GPD \eqn{\xi_i = e^{\eta_i/2}}, scale 1) or on the scale
#' (`index = "scale"`: \eqn{\sigma_i = e^{\eta_i/2}}, tail index `tail_index`,
#' that is, Fréchet \eqn{\alpha = 0.9} or GPD \eqn{\xi = 1/0.9}).
#'
#' @param X Predictor matrix without intercept.
#' @param beta Coefficients, intercept first.
#' @param family `"frechet"` or `"gpd"`.
#' @param index `"tail"` or `"scale"`.
#' @param tail_index Tail index used when `index = "scale"`.
#' @return A list with the response `y` and the observation-level `scale` and
#'   `shape` parameters (shape is \eqn{\alpha} for the Fréchet and \eqn{\xi}
#'   for the GPD).
#' @export
sim_regression <- function(X, beta, family = c("frechet", "gpd"), index = c("tail", "scale"),
                           tail_index = 0.9) {
  family <- match.arg(family); index <- match.arg(index)
  eta <- as.numeric(cbind(1, X) %*% beta)
  n <- nrow(X)
  if (index == "tail") {
    scale <- rep(1, n); shape <- exp(eta / 2)
  } else {
    scale <- exp(eta / 2); shape <- rep(if (family == "frechet") tail_index else 1 / tail_index, n)
  }
  y <- if (family == "frechet") r_frechet(n, scale, shape) else r_gpd(n, scale, shape)
  list(y = y, scale = scale, shape = shape)
}

#' All configurations of active predictors (Scenario 1)
#'
#' @param p Number of predictors.
#' @return A 0/1 matrix with \eqn{2^p} rows, in the order of
#'   `expand.grid(rep(list(0:1), p))`.
#' @export
all_models <- function(p) {
  m <- as.matrix(expand.grid(rep(list(0:1), p)))
  dimnames(m) <- NULL
  m
}

#' Two-component Fréchet mixture with a binary predictor (Scenario 3)
#'
#' \eqn{f(y \mid x) = w_1 Fr(y \mid e^{x^\top\beta_1/2}, \alpha_1) + w_2 Fr(y \mid e^{x^\top\beta_2/2}, \alpha_2)},
#' with \eqn{x = (1, s)}, as in Equation (9) of the manuscript.
#'
#' @param s Binary predictor (0 = control, 1 = case).
#' @param y,p Response values or probabilities.
#' @param pars List with `beta1`, `beta2`, `alpha1`, `alpha2`, `w1`.
#' @name frechet_mixture
NULL

#' @rdname frechet_mixture
#' @export
mix_pars_v3 <- function() list(beta1 = c(1, -1), beta2 = c(1.5, 0.5), alpha1 = 0.8, alpha2 = 2, w1 = 0.6)

#' @rdname frechet_mixture
#' @export
r_frechet_mix <- function(s, pars = mix_pars_v3()) {
  n <- length(s)
  comp1 <- stats::rbinom(n, 1, pars$w1) == 1
  x <- cbind(1, s)
  sc <- ifelse(comp1, exp(as.numeric(x %*% pars$beta1) / 2), exp(as.numeric(x %*% pars$beta2) / 2))
  sh <- ifelse(comp1, pars$alpha1, pars$alpha2)
  r_frechet(n, sc, sh)
}

#' @rdname frechet_mixture
#' @export
d_frechet_mix <- function(y, s, pars = mix_pars_v3()) {
  x <- c(1, s)
  pars$w1 * d_frechet(y, exp(sum(x * pars$beta1) / 2), pars$alpha1) +
    (1 - pars$w1) * d_frechet(y, exp(sum(x * pars$beta2) / 2), pars$alpha2)
}

#' @rdname frechet_mixture
#' @export
s_frechet_mix <- function(y, s, pars = mix_pars_v3()) {
  x <- c(1, s)
  pars$w1 * s_frechet(y, exp(sum(x * pars$beta1) / 2), pars$alpha1) +
    (1 - pars$w1) * s_frechet(y, exp(sum(x * pars$beta2) / 2), pars$alpha2)
}

#' @rdname frechet_mixture
#' @export
q_frechet_mix <- function(p, s, pars = mix_pars_v3()) {
  vapply(p, function(pp) {
    f <- function(ly) log(s_frechet_mix(exp(ly), s, pars)) - log1p(-pp)
    stats::uniroot(f, c(-30, 80), tol = 1e-12)$root
  }, numeric(1)) |> exp()
}

#' Classify a selected model (M1-M4)
#'
#' M1: correct model; M2: overfitted (all relevant predictors plus noise);
#' M3: underfitted (misses a relevant predictor, no noise); M4: misspecified
#' (misses a relevant predictor and includes noise).
#'
#' @param gamma_hat Selected model (0/1 vector).
#' @param gamma_true True model (0/1 vector).
#' @return One of `"M1"`, `"M2"`, `"M3"`, `"M4"`.
#' @export
classify_model <- function(gamma_hat, gamma_true) {
  miss <- any(gamma_true == 1 & gamma_hat == 0)
  noise <- any(gamma_true == 0 & gamma_hat == 1)
  if (!miss && !noise) "M1" else if (!miss) "M2" else if (!noise) "M3" else "M4"
}

#' Confusion counts of a selected model
#'
#' @inheritParams classify_model
#' @return Named vector: true negatives, false positives, false negatives, true positives.
#' @export
confusion_counts <- function(gamma_hat, gamma_true) {
  c(TN = sum(gamma_true == 0 & gamma_hat == 0), FP = sum(gamma_true == 0 & gamma_hat == 1),
    FN = sum(gamma_true == 1 & gamma_hat == 0), TP = sum(gamma_true == 1 & gamma_hat == 1))
}
