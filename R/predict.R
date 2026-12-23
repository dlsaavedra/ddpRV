# Components of each retained draw at predictor value x, on the log-response scale.
# weights = "predictive": n_k / (n + M) for occupied components and, if
#   include_base, M / (n + M) spread over Monte Carlo draws from the base measure.
# weights = "occupied": n_k / n, no base-measure term (Section 5.4).
mixture_at <- function(fit, x, model = c("bma", "hpm"), weights = c("predictive", "occupied"),
                       include_base = TRUE, n_base = 500, base_seed = 1L) {
  model <- match.arg(model); weights <- match.arg(weights)
  x <- as.numeric(x)
  if (length(x) != fit$p) stop("x must have length p (one value per predictor, no intercept).")
  xi <- c(1, x)
  nd_all <- nrow(fit$gamma)
  keep <- if (model == "bma") seq_len(nd_all) else {
    which(gamma_string(fit$gamma) == gamma_string(hpm(fit)))
  }
  comp <- fit$components
  sel <- comp$draw %in% keep
  draw_old <- comp$draw[sel]
  newid <- match(draw_old, keep)
  mu_std <- as.numeric(comp$beta[sel, , drop = FALSE] %*% xi)
  sc_std <- if (fit$kernel == "laplace") comp$sigma2[sel] else sqrt(comp$sigma2[sel])
  Mk <- fit$M[draw_old]
  # without the base-measure term, the occupied weights are renormalized to n_k / n
  w <- if (weights == "predictive" && include_base) comp$n[sel] / (fit$n + Mk) else comp$n[sel] / fit$n
  out <- data.frame(draw = newid, w = w, mu = mu_std, sc = sc_std)
  if (weights == "predictive" && include_base) {
    pr <- fit$prior
    mu0 <- rep_len(pr$mu0, fit$p + 1)
    gstr <- gamma_string(fit$gamma[keep, , drop = FALSE])
    base_list <- list()
    for (g in unique(gstr)) {
      act <- c(TRUE, string_to_gamma(g) == 1)
      bs <- with_seed(base_seed, {
        s2 <- 1 / stats::rgamma(n_base, shape = pr$a_sigma2, rate = pr$b_sigma2)
        beta <- matrix(stats::rnorm(n_base * sum(act)), n_base) * sqrt(pr$tau * s2) +
          matrix(mu0[act], n_base, sum(act), byrow = TRUE)
        list(mu = as.numeric(beta %*% xi[act]), sc = if (fit$kernel == "laplace") s2 else sqrt(s2))
      })
      ids <- which(gstr == g)
      wb <- fit$M[keep[ids]] / (fit$n + fit$M[keep[ids]]) / n_base
      base_list[[g]] <- data.frame(draw = rep(ids, each = n_base), w = rep(wb, each = n_base),
                                   mu = rep(bs$mu, times = length(ids)), sc = rep(bs$sc, times = length(ids)))
    }
    out <- rbind(out, do.call(rbind, base_list))
  }
  out <- out[order(out$draw), ]
  # back to the unstandardized log scale
  out$mu <- fit$center + fit$scale * out$mu
  out$sc <- fit$scale * out$sc
  attr(out, "ndraw") <- length(keep)
  out
}

summarize_draws <- function(mat, level) {
  a <- (1 - level) / 2
  list(mean = colMeans(mat, na.rm = TRUE),
       lower = apply(mat, 2, stats::quantile, probs = a, na.rm = TRUE),
       upper = apply(mat, 2, stats::quantile, probs = 1 - a, na.rm = TRUE))
}

#' Posterior predictive density, survival function and quantiles
#'
#' Evaluate the conditional distribution of the response at a predictor
#' value, draw by draw, and summarize it by its posterior mean and pointwise
#' credible bands. Given a retained state, the predictive distribution is a
#' mixture of the occupied components, with the parameters drawn from their
#' full conditionals, and a base-measure term computed by Monte Carlo
#' (Supplementary Section S5.1).
#'
#' @param fit A `ddpsel` object.
#' @param x Predictor values (length `p`, no intercept).
#' @param grid Evaluation points: response values if `scale = "y"`, log-response
#'   values if `scale = "log"`.
#' @param probs Probability levels for `predict_quantile()`.
#' @param scale `"y"` (original scale) or `"log"`.
#' @param model `"bma"` (average over models) or `"hpm"` (draws of the highest
#'   posterior probability model).
#' @param include_base Include the base-measure term of the predictive. Its
#'   weight is \eqn{M/(n+M)} and its tail on the original scale is slowly varying
#'   (Proposition 2(d)), so it can dominate quantiles at levels \eqn{q} with
#'   \eqn{1 - q} of the order of \eqn{M/(n+M)}. Following Section 3.3, the
#'   default is to include it for densities but to summarize survival functions
#'   and quantiles from the occupied components (weights \eqn{n_k/n}).
#' @param n_base Number of Monte Carlo draws from the base measure.
#' @param level Level of the pointwise credible bands.
#' @param return_draws Also return the draw-by-grid matrix.
#' @return A list with `grid` (or `probs`), the posterior `mean`, pointwise
#'   `lower` and `upper` credible limits and, optionally, `draws`. For
#'   quantiles, also `predictive` (the quantile of the posterior predictive
#'   distribution, that is, of the posterior mean survival function) and the
#'   posterior `median`; the posterior mean of an extreme quantile can be
#'   dominated by a few draws and is not recommended as a point estimate.
#' @name predictive
#' @examples
#' X <- sim_design(n = 60, p = 2, seed = 12)$X
#' y <- sim_regression(X, beta = c(0.5, 2, 0),
#'                     family = "frechet", index = "scale")$y
#' set.seed(21)
#' fit <- fit_ddp(y, X, mcmc = ddp_mcmc(n_iter = 600, burn = 200, thin = 4))
#'
#' x <- c(1, 0)
#' grid <- c(1, 2, 4, 8)
#' predict_density(fit, x = x, grid = grid)
#' predict_survival(fit, x = x, grid = grid)
#' predict_quantile(fit, x = x, probs = c(0.90, 0.95))
NULL

#' @rdname predictive
#' @export
predict_density <- function(fit, x, grid, scale = c("y", "log"), model = c("bma", "hpm"),
                            include_base = TRUE, n_base = 500, level = 0.95, return_draws = FALSE) {
  scale <- match.arg(scale)
  mx <- mixture_at(fit, x, model = model, include_base = include_base, n_base = n_base)
  zg <- if (scale == "y") log(grid) else grid
  dens <- .mix_eval_cpp(mx$draw, mx$w, mx$mu, mx$sc, fit$kernel == "laplace", zg, attr(mx, "ndraw"), 0L)
  if (scale == "y") dens <- sweep(dens, 2, grid, "/")
  c(list(grid = grid), summarize_draws(dens, level), if (return_draws) list(draws = dens))
}

#' @rdname predictive
#' @export
predict_survival <- function(fit, x, grid, scale = c("y", "log"), model = c("bma", "hpm"),
                             include_base = FALSE, n_base = 500, level = 0.95, return_draws = FALSE) {
  scale <- match.arg(scale)
  mx <- mixture_at(fit, x, model = model, include_base = include_base, n_base = n_base)
  zg <- if (scale == "y") log(grid) else grid
  sf <- .mix_eval_cpp(mx$draw, mx$w, mx$mu, mx$sc, fit$kernel == "laplace", zg, attr(mx, "ndraw"), 1L)
  c(list(grid = grid), summarize_draws(sf, level), if (return_draws) list(draws = sf))
}

#' @rdname predictive
#' @export
predict_quantile <- function(fit, x, probs = c(0.95, 0.99, 0.995, 0.999), scale = c("y", "log"),
 model = c("bma", "hpm"), include_base = FALSE, n_base = 500,
                             level = 0.95, return_draws = FALSE) {
  scale <- match.arg(scale)
  mx <- mixture_at(fit, x, model = model, include_base = include_base, n_base = n_base)
  nd <- attr(mx, "ndraw")
  q <- .mix_quantile_cpp(mx$draw, mx$w, mx$mu, mx$sc, fit$kernel == "laplace", probs, nd)
  # quantile of the posterior predictive (posterior mean survival function)
  qp <- as.numeric(.mix_quantile_cpp(rep(1L, nrow(mx)), mx$w / nd, mx$mu, mx$sc, fit$kernel == "laplace", probs, 1L))
  if (scale == "y") { q <- exp(q); qp <- exp(qp) }
  sm <- summarize_draws(q, level)
  c(list(probs = probs, predictive = qp, median = apply(q, 2, stats::median, na.rm = TRUE)), sm,
    if (return_draws) list(draws = q))
}

#' Effective tail index
#'
#' Posterior summary of
#' \eqn{\alpha_{eff}(y_0 \mid x) = f_Z(z_0 \mid x)/S_Z(z_0 \mid x)}, with
#' \eqn{z_0 = \log y_0}, computed in each retained draw from the mixture of the
#' occupied components with weights \eqn{n_k/n} (Section 5.4).
#'
#' @param fit A `ddpsel` object.
#' @param x Predictor values (length `p`).
#' @param y0 Levels on the original scale.
#' @param model `"bma"` or `"hpm"`.
#' @param level Level of the credible intervals.
#' @return A data frame with `y0`, posterior `mean`, `lower` and `upper`.
#' @export
tail_index_eff <- function(fit, x, y0, model = c("bma", "hpm"), level = 0.95) {
  mx <- mixture_at(fit, x, model = model, weights = "occupied", include_base = FALSE)
  z0 <- log(y0)
  nd <- attr(mx, "ndraw")
  f <- .mix_eval_cpp(mx$draw, mx$w, mx$mu, mx$sc, fit$kernel == "laplace", z0, nd, 0L)
  S <- .mix_eval_cpp(mx$draw, mx$w, mx$mu, mx$sc, fit$kernel == "laplace", z0, nd, 1L)
  a <- f / S
  sm <- summarize_draws(a, level)
  data.frame(y0 = y0, mean = sm$mean, lower = sm$lower, upper = sm$upper)
}

#' Randomized quantile residuals
#'
#' Probability integral transform of each observation under the posterior
#' predictive distribution at its own predictor value, mapped to the normal
#' scale (Dunn and Smyth, 1996). Responses are continuous, so no randomization
#' is needed.
#'
#' @param fit A `ddpsel` object.
#' @param max_draws Maximum number of retained draws used.
#' @return Numeric vector of residuals.
#' @export
quantile_residuals <- function(fit, max_draws = 500) {
  ux <- unique(as.data.frame(fit$X))
  key_obs <- do.call(paste, as.data.frame(fit$X))
  key_u <- do.call(paste, ux)
  u <- numeric(fit$n)
  for (j in seq_len(nrow(ux))) {
    ids <- which(key_obs == key_u[j])
    mx <- mixture_at(fit, unlist(ux[j, ]), include_base = TRUE)
    nd <- attr(mx, "ndraw")
    use <- if (nd > max_draws) unique(round(seq(1, nd, length.out = max_draws))) else seq_len(nd)
    mx <- mx[mx$draw %in% use, ]
    mx$draw <- match(mx$draw, use)
    S <- .mix_eval_cpp(mx$draw, mx$w, mx$mu, mx$sc, fit$kernel == "laplace", log(fit$y[ids]), length(use), 1L)
    u[ids] <- 1 - colMeans(S)
  }
  stats::qnorm(pmin(pmax(u, 1e-12), 1 - 1e-12))
}
