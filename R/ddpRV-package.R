#' ddpRV: Bayesian model selection for regularly varying responses
#'
#' Fits a linear dependent Dirichlet process mixture of Laplace (or Gaussian)
#' kernels to the log of a positive response, with predictor selection through
#' a spike-and-slab base measure whose indicator is shared by all components.
#' Main functions: [fit_ddp()], [model_probs()], [inclusion_probs()],
#' [predict_density()], [predict_survival()], [predict_quantile()],
#' [tail_index_eff()], [diag_gamma()].
#'
#' @useDynLib ddpRV, .registration = TRUE
#' @importFrom Rcpp evalCpp
#' @keywords internal
"_PACKAGE"
