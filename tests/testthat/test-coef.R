test_that("the exact Laplace coefficient update matches its density", {
  set.seed(1)
  kap <- c(-1, 0.3, 0.5, 2); w <- c(1, 2, 0.5, 1)
  for (pars in list(c(inv_s2 = 1, lam = 0.5, b0 = 0), c(inv_s2 = 20, lam = 0.01, b0 = 1), c(inv_s2 = 0.2, lam = 5, b0 = -3))) {
    ld <- function(b) -pars[["inv_s2"]] * sapply(b, function(bb) sum(w * abs(bb - kap))) - pars[["lam"]] * (b - pars[["b0"]])^2 / 2
    grid <- seq(-15, 15, length.out = 30001); dens <- exp(ld(grid) - max(ld(grid))); dens <- dens / sum(dens)
    cdf <- cumsum(dens)
    x <- ddpRV:::.r_laplace_coef(20000, kap, w, pars[["inv_s2"]], pars[["lam"]], pars[["b0"]])
    ks <- suppressWarnings(ks.test(x, function(q) approx(grid, cdf, q, rule = 2)$y))
    expect_gt(ks$p.value, 0.001)
  }
  # far tails: huge slopes relative to the prior
  x <- ddpRV:::.r_laplace_coef(2000, rnorm(500, 2, 0.1), rep(1, 500), 1e3, 1e-4, 0)
  expect_true(all(is.finite(x))); expect_lt(abs(median(x) - 2), 0.05)
})
