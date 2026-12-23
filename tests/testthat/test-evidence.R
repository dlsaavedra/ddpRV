test_that("the SMC marginal likelihood matches exact enumeration (M fixed)", {
  skip_on_cran()
  z <- c(-0.6, 1.4, -0.2, 2.1, 0.3); X <- cbind(x1 = c(0, 1, 0, 1, 1)); n <- 5; M <- 0.8
  set.seed(99); Nmc <- 4e5
  s2 <- 1 / rgamma(Nmc, 2, rate = 1); B <- matrix(rnorm(2 * Nmc), Nmc) * sqrt(10 * s2)
  lm_I <- function(I, g) {
    ll <- 0
    for (i in I) ll <- ll - abs(z[i] - B[, 1] - g * B[, 2] * X[i, 1]) / s2 - log(2 * s2)
    mx <- max(ll); mx + log(mean(exp(ll - mx)))
  }
  canon <- function(s) match(s, unique(s))
  parts <- unique(t(apply(as.matrix(expand.grid(rep(list(1:n), n))), 1, canon)))
  for (g in 0:1) {
    lt <- apply(parts, 1, function(s) {
      tab <- table(s)
      length(tab) * log(M) + sum(lgamma(tab)) - sum(log(M + 0:(n - 1))) + sum(sapply(split(1:n, s), lm_I, g = g))
    })
    ex <- ddpRV:::logsumexp(lt)
    sm <- sapply(1:4, function(k) evidence_smc(exp(z), X, g, M = M, scale_y = FALSE, N = 200, seed = k)$log_evidence)
    expect_lt(abs(ddpRV:::logsumexp(sm) - log(4) - ex), 0.15)
  }
})
