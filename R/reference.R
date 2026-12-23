# Pure-R reference implementations, used only to test the C++ code.

# log m(I): joint density of (z_I, v_I) (Laplace) or of z_I (Gaussian) for one
# component, with beta and sigma2 integrated out; direct n x n computation.
ref_log_marg <- function(z, X, v, gamma, prior, laplace = TRUE) {
  n <- length(z)
  if (n == 0) return(0)
  act <- c(TRUE, gamma == 1)
  Xg <- X[, act, drop = FALSE]
  mu0 <- rep_len(prior$mu0, ncol(X))[act]
  a0 <- prior$a_sigma2; d0 <- prior$b_sigma2; tau <- prior$tau
  Wdiag <- if (laplace) 2 * v else rep(1, n)
  C <- diag(Wdiag, n) + tau * Xg %*% t(Xg)
  e <- z - as.numeric(Xg %*% mu0)
  Q <- as.numeric(t(e) %*% solve(C, e))
  kappa <- if (laplace) 1 else 0
  S <- a0 + n / 2 + kappa * n
  R <- d0 + kappa * sum(v) + Q / 2
  a0 * log(d0) - lgamma(a0) + lgamma(S) - n / 2 * log(2 * pi) -
    0.5 * as.numeric(determinant(C, logarithm = TRUE)$modulus) - S * log(R)
}
