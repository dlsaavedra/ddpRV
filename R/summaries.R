#' Posterior summaries on the model space
#'
#' @param fit A `ddpsel` object.
#' @param top Number of models to report.
#' @return `model_probs()`: a data frame with the model indicator (as a string
#'   over the predictors, in column order), model size, included predictors and
#'   posterior probability, sorted by probability. `inclusion_probs()`: named
#'   posterior inclusion probabilities. `hpm()`: the highest posterior
#'   probability model as a 0/1 vector.
#' @name model_summaries
#' @examples
#' X <- sim_design(n = 60, p = 2, seed = 12)$X
#' y <- sim_regression(X, beta = c(0.5, 2, 0),
#'                     family = "frechet", index = "scale")$y
#' set.seed(21)
#' fit <- fit_ddp(y, X, mcmc = ddp_mcmc(n_iter = 600, burn = 200, thin = 4))
#' inclusion_probs(fit)
#' model_probs(fit, top = 3)
#' hpm(fit)
NULL

#' @rdname model_summaries
#' @export
model_probs <- function(fit, top = Inf) {
  key <- gamma_string(fit$gamma)
  tab <- sort(table(key), decreasing = TRUE) / length(key)
  keys <- names(tab)
  incl <- vapply(keys, function(k) {
    g <- string_to_gamma(k)
    if (any(g == 1)) paste(fit$xnames[g == 1], collapse = ", ") else "(none)"
  }, character(1))
  out <- data.frame(model = keys, size = vapply(keys, function(k) sum(string_to_gamma(k)), numeric(1)),
                    predictors = unname(incl), prob = as.numeric(tab), stringsAsFactors = FALSE)
  rownames(out) <- NULL
  utils::head(out, top)
}

#' @rdname model_summaries
#' @export
inclusion_probs <- function(fit) {
  pr <- colMeans(fit$gamma)
  names(pr) <- fit$xnames
  pr
}

#' @rdname model_summaries
#' @export
hpm <- function(fit) {
  g <- string_to_gamma(model_probs(fit, top = 1)$model)
  names(g) <- fit$xnames
  g
}

#' Probability of each model in a fixed list
#'
#' @param fit A `ddpsel` object.
#' @param models A 0/1 matrix, one model per row.
#' @return Numeric vector of posterior probabilities (Monte Carlo frequencies).
#' @export
prob_of_models <- function(fit, models) {
  key <- gamma_string(fit$gamma)
  as.numeric(table(factor(key, levels = gamma_string(models)))) / length(key)
}

#' @export
print.ddpsel <- function(x, ...) {
  cat("LDDP mixture with predictor selection (", x$kernel, " kernel)\n", sep = "")
  cat("n =", x$n, " p =", x$p, " draws kept =", nrow(x$gamma), " run time =", round(x$elapsed, 1), "s\n")
  print(x$model_prior)
  cat("\nTop models:\n")
  print(model_probs(x, top = 5), row.names = FALSE, digits = 3)
  invisible(x)
}

#' @export
summary.ddpsel <- function(object, top = 10, ...) {
  out <- list(models = model_probs(object, top = top), inclusion = inclusion_probs(object),
              acceptance = acceptance_rates(object), n_visited = object$n_visited,
              K = summary(object$K), M = summary(object$M), kernel = object$kernel,
              elapsed = object$elapsed)
  class(out) <- "summary.ddpsel"
  out
}

#' @export
print.summary.ddpsel <- function(x, ...) {
  cat("Kernel:", x$kernel, "\n")
  cat("Posterior inclusion probabilities:\n"); print(round(x$inclusion, 3))
  cat("\nTop models:\n"); print(x$models, row.names = FALSE, digits = 3)
  cat("\nAcceptance rates of the model updates (flip, annealed):", round(x$acceptance, 3),
      "\nDistinct models visited:", x$n_visited,
      "\nNumber of occupied components:\n"); print(x$K)
  cat("Run time:", round(x$elapsed, 1), "s\n")
  invisible(x)
}
