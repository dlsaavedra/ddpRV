#' Priors on the model space
#'
#' Each function returns a specification used by [fit_ddp()]. The prior
#' probability of a model depends only on its size, so the specification
#' stores the log prior probability of a single model of each size
#' \eqn{k = 0, \ldots, p}.
#'
#' @param zeta0 Positive hyperparameter of the Womack prior.
#' @param omega Inclusion probability of the independent Bernoulli prior.
#' @param a,b Parameters of the beta-binomial prior.
#' @return An object of class `ddp_model_prior`.
#' @name model_priors
#' @examples
#' p <- 3
#' size <- 0:p
#' prior <- model_prior_betabinom(a = 1, b = 2)
#' # Sum over the models of each size.
#' exp(lchoose(p, size) + log_prior_by_size(prior, p))
NULL

#' @rdname model_priors
#' @export
model_prior_womack <- function(zeta0 = 1) {
  stopifnot(is.numeric(zeta0), length(zeta0) == 1, zeta0 > 0)
  structure(list(type = "womack", zeta0 = zeta0), class = "ddp_model_prior")
}

#' @rdname model_priors
#' @export
model_prior_bernoulli <- function(omega = 0.5) {
  stopifnot(is.numeric(omega), length(omega) == 1, omega > 0, omega < 1)
  structure(list(type = "bernoulli", omega = omega), class = "ddp_model_prior")
}

#' @rdname model_priors
#' @export
model_prior_betabinom <- function(a = 1, b = 1) {
  stopifnot(a > 0, b > 0)
  structure(list(type = "betabinom", a = a, b = b), class = "ddp_model_prior")
}

#' Log prior probability of a single model of each size
#'
#' For the Womack prior, the probabilities solve
#' \eqn{\pi_k = \zeta_0 \sum_{j=k+1}^{p} \binom{p-k}{j-k} \pi_j},
#' started from \eqn{\pi_p = 1} and normalized so that
#' \eqn{\sum_k \binom{p}{k} \pi_k = 1}; the recursion is computed on the log scale.
#'
#' @param prior A `ddp_model_prior`.
#' @param p Number of candidate predictors.
#' @return Numeric vector of length `p + 1` (sizes `0, ..., p`).
#' @export
log_prior_by_size <- function(prior, p) {
  k <- 0:p
  lp <- switch(prior$type,
    womack = {
      lw <- rep(-Inf, p + 1)
      lw[p + 1] <- 0
      if (p > 0) {
        for (kk in (p - 1):0) {
          j <- (kk + 1):p
          terms <- lchoose(p - kk, j - kk) + lw[j + 1]
          lw[kk + 1] <- log(prior$zeta0) + logsumexp(terms)
        }
      }
      lw
    },
    bernoulli = k * log(prior$omega) + (p - k) * log1p(-prior$omega),
    betabinom = lbeta(prior$a + k, prior$b + p - k) - lbeta(prior$a, prior$b),
    stop("Unknown model prior.")
  )
  lp - logsumexp(lchoose(p, k) + lp)
}

#' @export
print.ddp_model_prior <- function(x, ...) {
  pars <- x[setdiff(names(x), "type")]
  cat("Model-space prior:", x$type, paste0("(", paste(names(pars), unlist(pars), sep = " = ", collapse = ", "), ")"), "\n")
  invisible(x)
}
