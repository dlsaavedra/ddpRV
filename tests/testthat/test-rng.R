test_that("GIG(1/2, a, b) sampler has the right distribution", {
  set.seed(1)
  a <- 2 / 0.7; b <- 0.3^2 / (2 * 0.7)
  x <- ddpRV:::.r_gig_half(1e5, a, b)
  dens <- function(t) t^(-1/2) * exp(-(a * t + b / t) / 2)
  Z <- integrate(dens, 0, Inf)$value
  cdf <- function(q) sapply(q, function(qq) integrate(dens, 0, qq)$value / Z)
  ks <- suppressWarnings(ks.test(x[1:5000], cdf))
  expect_gt(ks$p.value, 0.001)
  x0 <- ddpRV:::.r_gig_half(1e5, a, 0)
  expect_equal(mean(x0), 0.5 / (a / 2), tolerance = 0.02)
})
