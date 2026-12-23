#' MCMC diagnostics for the model indicator
#'
#' @param fit A `ddpsel` object.
#' @return A list with the acceptance rates of the model updates, the number of
#'   distinct models visited over all iterations, and the per-iteration traces
#'   of the model size and of the log conditional marginal likelihood.
#' @export
diag_gamma <- function(fit) {
  list(acceptance = acceptance_rates(fit),
       n_visited = fit$n_visited,
       size = fit$trace$size,
       loglik = fit$trace$loglik)
}

#' Trace plots of the model size and log conditional marginal likelihood
#'
#' @param x A `ddpsel` or `ddpsel_chains` object.
#' @param ... Unused.
#' @export
plot_trace <- function(x, ...) {
  fits <- if (inherits(x, "ddpsel")) list(x) else x
  op <- graphics::par(mfrow = c(2, 1), mar = c(4, 4, 1, 1)); on.exit(graphics::par(op))
  cols <- seq_along(fits)
  rng <- range(unlist(lapply(fits, function(f) f$trace$size)))
  graphics::plot(fits[[1]]$trace$size, type = "l", col = cols[1], ylim = rng, xlab = "Iteration", ylab = "Model size")
  for (j in cols[-1]) graphics::lines(fits[[j]]$trace$size, col = j)
  rng <- range(unlist(lapply(fits, function(f) f$trace$loglik)))
  graphics::plot(fits[[1]]$trace$loglik, type = "l", col = cols[1], ylim = rng, xlab = "Iteration",
                 ylab = "Log conditional marginal likelihood")
  for (j in cols[-1]) graphics::lines(fits[[j]]$trace$loglik, col = j)
  invisible(NULL)
}

#' Compare chains run from dispersed starting values
#'
#' @param fits A `ddpsel_chains` object from [fit_ddp_chains()].
#' @return A list with the posterior inclusion probabilities by chain, their
#'   largest between-chain difference, acceptance rates, numbers of distinct
#'   models visited and, if `coda` is installed, potential scale reduction
#'   factors for the model size and the log conditional marginal likelihood
#'   (post burn-in iterations).
#' @export
compare_chains <- function(fits) {
  incl <- sapply(fits, inclusion_probs)
  if (is.null(dim(incl))) incl <- matrix(incl, nrow = 1)
  out <- list(inclusion = incl,
              max_diff_inclusion = max(apply(incl, 1, function(r) diff(range(r)))),
              acceptance = sapply(fits, acceptance_rates),
              n_visited = sapply(fits, function(f) f$n_visited))
  if (requireNamespace("coda", quietly = TRUE)) {
    b <- fits[[1]]$mcmc$burn
    mk <- function(what) coda::mcmc.list(lapply(fits, function(f) coda::mcmc(f$trace[[what]][-seq_len(b)])))
    out$psrf <- c(size = tryCatch(coda::gelman.diag(mk("size"), autoburnin = FALSE)$psrf[1, 1], error = function(e) NA),
                  loglik = tryCatch(coda::gelman.diag(mk("loglik"), autoburnin = FALSE)$psrf[1, 1], error = function(e) NA))
  }
  out
}
