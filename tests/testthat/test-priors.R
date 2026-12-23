test_that("Womack recursion satisfies its definition and is normalized", {
  for (p in c(1, 3, 5)) for (zeta in c(0.5, 1, 2)) {
    lp <- log_prior_by_size(model_prior_womack(zeta), p)
    models <- all_models(p)
    pr <- exp(lp[rowSums(models) + 1])
    expect_equal(sum(pr), 1, tolerance = 1e-12)
    for (i in seq_len(nrow(models))) {
      g <- models[i, ]
      if (all(g == 1)) next
      sup <- apply(models, 1, function(h) all(h >= g) && any(h != g))
      expect_equal(pr[i], zeta * sum(pr[sup]), tolerance = 1e-12)
    }
  }
  pi3 <- exp(log_prior_by_size(model_prior_womack(2), 3))
  expect_equal(pi3 / pi3[4], c(74, 10, 2, 1), tolerance = 1e-10)
})

test_that("Bernoulli and beta-binomial priors are normalized", {
  for (pri in list(model_prior_bernoulli(0.3), model_prior_betabinom(1, 2))) {
    lp <- log_prior_by_size(pri, 6)
    expect_equal(sum(choose(6, 0:6) * exp(lp)), 1, tolerance = 1e-12)
  }
})
