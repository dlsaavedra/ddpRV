test_that("the sampler recovers the true model and is reproducible", {
  d <- sim_design(300, 4)
  beta <- c(1, -1, 0, 1, 0)
  set.seed(1); y <- sim_regression(d$X, beta, "frechet", "tail")$y
  set.seed(2); f1 <- fit_ddp(y, d$X, mcmc = ddp_mcmc(3000, 1000, 2))
  set.seed(2); f2 <- fit_ddp(y, d$X, mcmc = ddp_mcmc(3000, 1000, 2))
  expect_identical(f1$gamma, f2$gamma)
  expect_equal(unname(hpm(f1)), c(1, 0, 1, 0))
  expect_equal(sum(model_probs(f1)$prob), 1)
})

test_that("predictive functions are internally consistent", {
  d <- sim_design(200, 2)
  set.seed(3); y <- sim_regression(d$X, c(0.5, 1, 0), "frechet", "scale")$y
  set.seed(4); fit <- fit_ddp(y, d$X, mcmc = ddp_mcmc(1500, 500, 5))
  x <- c(0.2, -0.1)
  zg <- seq(-15, 25, length.out = 4000)
  dz <- predict_density(fit, x, zg, scale = "log")
  expect_equal(sum(dz$mean) * diff(zg[1:2]), 1, tolerance = 0.01)
  q <- predict_quantile(fit, x, probs = c(0.5, 0.99), return_draws = TRUE, include_base = FALSE)
  sv <- predict_survival(fit, x, q$draws[1, ], include_base = FALSE, return_draws = TRUE)
  expect_equal(unname(sv$draws[1, ]), c(0.5, 0.01), tolerance = 1e-6)
  te <- tail_index_eff(fit, x, c(1e2, 1e6))
  expect_true(all(te$mean > 0))
})

test_that("random generators match VGAM", {
  skip_if_not_installed("VGAM")
  set.seed(9); a <- r_frechet(50, 2, 0.8)
  set.seed(9); b <- VGAM::rfrechet(50, location = 0, scale = 2, shape = 0.8)
  expect_equal(a, b)
  set.seed(9); a <- r_gpd(50, 1.5, 0.7)
  set.seed(9); b <- VGAM::rgpd(50, location = 0, scale = 1.5, shape = 0.7)
  expect_equal(a, b)
  expect_equal(p_frechet(q_frechet(0.9, 2, 0.8), 2, 0.8), 0.9)
  expect_equal(1 - s_frechet_mix(q_frechet_mix(0.99, 1), 1), 0.99, tolerance = 1e-8)
})

test_that("the ML oracle agrees with VGAM where VGAM succeeds, and gradients are correct", {
  skip_if_not_installed("VGAM")
  set.seed(4)
  X <- cbind(x1 = rnorm(300), x2 = rnorm(300))
  y <- r_frechet(300, exp(0.3 + 0.4 * X[, 1]), exp(1.2 - 0.2 * X[, 2]))     # shapes well above 1
  ml <- ddpRV:::oracle_fit(y, X, c("x1", "x2"), "frechet")
  vg <- ddpRV:::vgam_fit(y, X, c("x1", "x2"), "frechet")
  expect_equal(ml$loglik, as.numeric(VGAM::logLik(vg)), tolerance = 1e-5)
  y2 <- r_gpd(300, exp(0.2 + 0.5 * X[, 1]), exp(-0.5 + 0.3 * X[, 2]))
  ml2 <- ddpRV:::oracle_fit(y2, X, c("x1", "x2"), "gpd")
  vg2 <- ddpRV:::vgam_fit(y2, X, c("x1", "x2"), "gpd")
  expect_equal(ml2$loglik, as.numeric(VGAM::logLik(vg2)), tolerance = 1e-5)
  for (fam in c("frechet", "gpd")) {
    th <- rnorm(6, sd = 0.2); Z <- cbind(1, X)
    g <- attr(ddpRV:::oracle_loglik(th, if (fam == "frechet") y else y2, Z, fam), "gradient")
    num <- sapply(1:6, function(j) { e <- replace(numeric(6), j, 1e-6)
      (ddpRV:::oracle_loglik(th + e, if (fam == "frechet") y else y2, Z, fam) -
       ddpRV:::oracle_loglik(th - e, if (fam == "frechet") y else y2, Z, fam)) / 2e-6 })
    expect_equal(as.numeric(g), as.numeric(num), tolerance = 1e-5)
  }
})
