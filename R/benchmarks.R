# Parametric oracle benchmarks: the true family (Fréchet with location 0, or GPD
# with threshold 0), with log links for both the scale and the shape and both
# linear predictors depending on the selected predictors, as in the VGAM code
# used for the submitted version. The default engine maximizes this likelihood
# directly (BFGS with analytic gradients); engine = "vgam" uses VGAM::vglm().

# Log-likelihood and gradient. theta = c(beta_scale, beta_shape).
oracle_loglik <- function(theta, y, Z, family) {
  d <- ncol(Z)
  ls <- as.numeric(Z %*% theta[1:d]); lsh <- as.numeric(Z %*% theta[d + 1:d])
  if (family == "frechet") {
    a <- exp(lsh); lu <- log(y) - ls
    ua <- exp(-a * lu)
    l <- sum(lsh - ls - (1 + a) * lu - ua)
    gs <- a * (1 - ua)
    ga <- 1 - a * lu * (1 - ua)
  } else {
    xi <- exp(lsh); r <- y * exp(-ls); t <- 1 + xi * r
    l <- sum(-ls - (1 / xi + 1) * log(t))
    gs <- -1 + (1 + xi) * r / t
    ga <- log(t) / xi - (1 + xi) * r / t
  }
  attr(l, "gradient") <- c(crossprod(Z, gs), crossprod(Z, ga))
  l
}

oracle_fit <- function(y, X, vars, family, engine = c("ml", "vgam")) {
  engine <- match.arg(engine)
  if (engine == "vgam") return(vgam_fit(y, X, vars, family))
  Z <- cbind(1, X[, vars, drop = FALSE])
  d <- ncol(Z)
  fn <- function(th) { v <- -oracle_loglik(th, y, Z, family); if (!is.finite(v)) 1e300 else as.numeric(v) }
  gr <- function(th) -attr(oracle_loglik(th, y, Z, family), "gradient")
  # start from the intercept-only fit
  st0 <- stats::optim(c(0, 0), function(th) fn(c(th[1], rep(0, d - 1), th[2], rep(0, d - 1))),
                      method = "BFGS", control = list(maxit = 500))
  start <- c(st0$par[1], rep(0, d - 1), st0$par[2], rep(0, d - 1))
  op <- stats::optim(start, fn, gr, method = "BFGS", control = list(maxit = 1000, reltol = 1e-12))
  if (op$convergence != 0 || !is.finite(op$value) || op$value >= 1e299) stop("Optimization failed.")
  structure(list(coef_scale = op$par[1:d], coef_shape = op$par[d + 1:d], loglik = -op$value,
                 k = 2 * d, n = length(y), vars = vars, family = family), class = "oracle_fit")
}

oracle_crit <- function(fit, criterion) {
  if (inherits(fit, "oracle_fit")) {
    -2 * fit$loglik + (if (criterion == "AIC") 2 else log(fit$n)) * fit$k
  } else if (criterion == "AIC") stats::AIC(fit) else stats::BIC(fit)
}

vgam_family <- function(family) {
  if (family == "frechet") {
    VGAM::frechet(location = 0, lscale = "loglink", lshape = "loglink")
  } else {
    VGAM::gpd(threshold = 0, lscale = "loglink", lshape = "loglink", zero = NULL, type.fitted = "mean")
  }
}

vgam_fit <- function(y, X, vars, family) {
  if (!requireNamespace("VGAM", quietly = TRUE)) stop("Package 'VGAM' is required for engine = 'vgam'.")
  dat <- data.frame(y = y, X[, vars, drop = FALSE])
  f <- if (length(vars) == 0) y ~ 1 else stats::as.formula(paste("y ~", paste(vars, collapse = " + ")))
  VGAM::vglm(f, vgam_family(family), data = dat, trace = FALSE,
             coefstart = rep(0, (length(vars) + 1) * 2))
}

#' Stepwise selection with the parametric oracle benchmark
#'
#' Bidirectional stepwise search, started from the full model, with the true
#' distributional family (Fréchet with location 0, or GPD with threshold 0),
#' log links for the scale and the shape, and both linear predictors depending
#' on the selected predictors, as in the `VGAM` code used for the submitted
#' version. Responses below `floor_y` are set to `floor_y`. A candidate whose
#' fit fails is treated as having an infinite criterion; the number of failed
#' fits is returned.
#'
#' The default `engine = "ml"` maximizes the same likelihood directly. With
#' `engine = "vgam"`, `VGAM::vglm()` is used; in VGAM 1.1-9 the Fréchet family
#' fails whenever a fitted shape is at most 1 (its fitted mean is infinite),
#' which is frequent when the predictors act on the tail index.
#'
#' @param y Positive response.
#' @param X Predictor matrix without intercept (with column names).
#' @param family `"frechet"` or `"gpd"`.
#' @param criterion `"AIC"` or `"BIC"`.
#' @param floor_y Lower bound applied to `y` (0.1 in the original code).
#' @param engine `"ml"` or `"vgam"`.
#' @return A list with the selected model `gamma` (0/1 vector, or `NULL` if no
#'   model could be fitted), the final `fit` and `n_failed`.
#' @export
vgam_stepwise <- function(y, X, family = c("frechet", "gpd"), criterion = c("AIC", "BIC"),
                          floor_y = 0.1, engine = c("ml", "vgam")) {
  family <- match.arg(family); criterion <- match.arg(criterion); engine <- match.arg(engine)
  X <- check_X(X, length(y))
  y <- pmax(y, floor_y)
  n_failed <- 0
  crit <- function(vars) {
    fit <- tryCatch(suppressWarnings(oracle_fit(y, X, vars, family, engine)), error = function(e) NULL)
    val <- if (is.null(fit)) NA else tryCatch(oracle_crit(fit, criterion), error = function(e) NA)
    if (length(val) != 1 || !is.finite(val)) { n_failed <<- n_failed + 1; return(Inf) }
    val
  }
  all_vars <- colnames(X)
  vars <- all_vars
  cur <- crit(vars)
  if (!is.finite(cur)) { vars <- character(0); cur <- crit(vars) }
  repeat {
    best <- cur; action <- NULL
    for (v in vars) {
      val <- crit(setdiff(vars, v))
      if (val < best) { best <- val; action <- list("drop", v) }
    }
    for (v in setdiff(all_vars, vars)) {
      val <- crit(c(vars, v))
      if (val < best) { best <- val; action <- list("add", v) }
    }
    if (is.null(action)) break
    vars <- if (action[[1]] == "drop") setdiff(vars, action[[2]]) else c(vars, action[[2]])
    cur <- best
  }
  if (!is.finite(cur)) return(list(gamma = NULL, fit = NULL, n_failed = n_failed))
  fit <- suppressWarnings(oracle_fit(y, X, vars, family, engine))
  list(gamma = as.integer(all_vars %in% vars), fit = fit, n_failed = n_failed)
}

#' Conditional quantiles and survival function from the oracle benchmark
#'
#' @param fit The `fit` element returned by [vgam_stepwise()].
#' @param x Named predictor values.
#' @param family `"frechet"` or `"gpd"`.
#' @param probs Probability levels.
#' @param grid Response values for the survival function.
#' @return A list with `scale`, `shape`, `quantile` and `survival`.
#' @export
vgam_predict <- function(fit, x, family = c("frechet", "gpd"), probs = NULL, grid = NULL) {
  family <- match.arg(family)
  if (inherits(fit, "oracle_fit")) {
    z <- c(1, as.numeric(x[fit$vars]))
    sc <- exp(sum(z * fit$coef_scale)); sh <- exp(sum(z * fit$coef_shape))
  } else {
    nd <- as.data.frame(as.list(x))
    eta <- VGAM::predict(fit, newdata = nd, type = "link")
    sc <- exp(eta[1, 1]); sh <- exp(eta[1, 2])
  }
  q <- if (!is.null(probs)) { if (family == "frechet") q_frechet(probs, sc, sh) else q_gpd(probs, sc, sh) }
  s <- if (!is.null(grid)) { if (family == "frechet") s_frechet(grid, sc, sh) else s_gpd(grid, sc, sh) }
  list(scale = sc, shape = sh, quantile = q, survival = s)
}
