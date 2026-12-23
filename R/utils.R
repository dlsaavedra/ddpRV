logsumexp <- function(x) {
  m <- max(x)
  if (!is.finite(m)) return(m)
  m + log(sum(exp(x - m)))
}

# Evaluate an expression with a fixed seed without disturbing the global RNG state
with_seed <- function(seed, expr) {
  has <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  if (has) old <- get(".Random.seed", envir = globalenv())
  on.exit({
    if (has) assign(".Random.seed", old, envir = globalenv())
    else if (exists(".Random.seed", envir = globalenv(), inherits = FALSE))
      rm(".Random.seed", envir = globalenv())
  })
  set.seed(seed)
  expr
}

gamma_string <- function(g) {
  if (is.null(dim(g))) return(paste0(g, collapse = ""))
  apply(g, 1, paste0, collapse = "")
}

string_to_gamma <- function(s) as.integer(strsplit(s, "")[[1]])

check_X <- function(X, n) {
  if (is.data.frame(X)) X <- as.matrix(X)
  if (is.null(dim(X))) X <- matrix(X, ncol = 1)
  storage.mode(X) <- "double"
  if (nrow(X) != n) stop("X must have one row per response.")
  if (anyNA(X)) stop("X contains missing values.")
  if (is.null(colnames(X))) colnames(X) <- paste0("x", seq_len(ncol(X)))
  const <- apply(X, 2, function(col) length(unique(col)) == 1)
  if (any(const)) stop("X should not contain an intercept or constant columns; the intercept is added automatically.")
  X
}

#' Acceptance rates of the model updates
#'
#' @param fit A `ddpsel` object.
#' @return Acceptance rates of the single-coordinate updates given the
#'   allocations (Version 3; `NA` if none) and of the annealed joint moves
#'   (Version 4; `NA` if none).
#' @export
acceptance_rates <- function(fit) {
  c(flip = if (isTRUE(fit$proposed > 0)) fit$accepted / fit$proposed else NA_real_,
    anneal = if (isTRUE(fit$proposed_anneal > 0)) fit$accepted_anneal / fit$proposed_anneal else NA_real_)
}
