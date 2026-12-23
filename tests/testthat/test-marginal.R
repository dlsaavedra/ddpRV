test_that("C++ marginal likelihood and rank-one updates match the direct computation", {
  set.seed(3)
  n <- 7; p <- 4
  X <- cbind(1, matrix(rnorm(n * p), n)); z <- rnorm(n); v <- rexp(n)
  pr <- ddp_prior(mu0 = c(0.3, -0.2, 0.1, 0, 0.5), tau = 2.5, a_sigma2 = 2, b_sigma2 = 1.3)
  hyper <- c(pr[c("tau", "a_sigma2", "b_sigma2", "a_M", "b_M")], list(mu0 = rep_len(pr$mu0, p + 1)))
  for (lap in c(TRUE, FALSE)) for (g in list(c(1, 1, 1, 1), c(0, 1, 0, 1), c(0, 0, 0, 0))) {
    ref <- ddpRV:::ref_log_marg(z, X, v, g, pr, lap)
    expect_equal(ddpRV:::.log_marg_cpp(z, X, v, as.integer(g), hyper, lap), ref, tolerance = 1e-10)
    ref_add <- ref - ddpRV:::ref_log_marg(z[-n], X[-n, , drop = FALSE], v[-n], g, pr, lap)
    expect_equal(ddpRV:::.log_marg_add_cpp(z, X, v, as.integer(g), hyper, lap), ref_add, tolerance = 1e-10)
  }
})

test_that("the Laplace marginal likelihood matches Monte Carlo integration", {
  set.seed(11)
  X <- cbind(1, c(0.5, -1, 1.3)); z <- c(0.2, -0.4, 0.9); v <- c(0.6, 1.1, 0.4)
  pr <- ddp_prior(mu0 = 0, tau = 10, a_sigma2 = 2, b_sigma2 = 1)
  N <- 4e5
  s2 <- 1 / rgamma(N, 2, rate = 1)
  beta <- matrix(rnorm(2 * N), N) * sqrt(10 * s2)
  mu <- beta %*% t(X)
  ll <- rowSums(dnorm(matrix(z, N, 3, byrow = TRUE), mu, sqrt(2 * outer(s2, v)), log = TRUE)) +
    rowSums(-log(s2) - outer(1 / s2, v))
  mc <- max(ll) + log(mean(exp(ll - max(ll))))
  expect_equal(ddpRV:::ref_log_marg(z, X, v, 1, pr, TRUE), mc, tolerance = 0.02)
})
