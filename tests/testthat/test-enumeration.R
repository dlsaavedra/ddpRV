# Exact posterior over (allocation partition, gamma) given z (and v, M fixed),
# compared with the frequencies of the C++ sampler (Steps 2 and 4).
exact_posterior <- function(z, X, v, M, prior, lprior, laplace) {
  n <- length(z); p <- ncol(X) - 1
  canon <- function(s) match(s, unique(s))
  parts <- unique(t(apply(as.matrix(expand.grid(rep(list(1:n), n))), 1, canon)))
  models <- all_models(p)
  res <- list()
  for (i in seq_len(nrow(parts))) for (j in seq_len(nrow(models))) {
    s <- parts[i, ]; g <- models[j, ]
    tab <- table(s)
    lcrp <- length(tab) * log(M) + sum(lgamma(tab))
    lm <- sum(sapply(split(seq_len(n), s), function(I)
      ddpRV:::ref_log_marg(z[I], X[I, , drop = FALSE], v[I], g, prior, laplace)))
    res[[length(res) + 1]] <- data.frame(key = paste(paste(s, collapse = ""), paste(g, collapse = "")),
                                         lp = lcrp + lm + lprior[sum(g) + 1])
  }
  df <- do.call(rbind, res)
  df$prob <- exp(df$lp - max(df$lp)); df$prob <- df$prob / sum(df$prob)
  df
}

for (lap in c(FALSE, TRUE)) {
  test_that(paste("allocation and model updates target the exact posterior, laplace =", lap), {
    skip_on_cran()
    z <- c(-0.6, 1.4, -0.2, 2.1); x1 <- c(0, 1, 0, 1)
    v <- c(0.5, 0.9, 1.4, 0.3); M <- 0.8
    pr <- ddp_prior(mu0 = 0, tau = 10, a_sigma2 = 2, b_sigma2 = 1)
    mp <- model_prior_womack(1)
    ex <- exact_posterior(z, cbind(1, x1), v, M, pr, log_prior_by_size(mp, 1), lap)
    set.seed(42)
    fit <- fit_ddp(exp(z), cbind(x1 = x1), kernel = if (lap) "laplace" else "gaussian",
                   model_prior = mp, prior = pr, scale_y = FALSE,
                   mcmc = ddp_mcmc_v3(60000, 1000, 1, keep_alloc = TRUE, alloc_thin = 1,
                                      update_M = FALSE, update_v = FALSE),
                   init = ddp_init(M = M, v = v))
    canon <- function(s) match(s, unique(s))
    keys <- paste(apply(fit$alloc, 1, function(s) paste(canon(s), collapse = "")), fit$gamma[, 1])
    freq <- table(factor(keys, levels = ex$key)) / length(keys)
    expect_lt(max(abs(as.numeric(freq) - ex$prob)), 0.01)
  })
}

test_that("the full Laplace sampler (with latent scales updated) targets the exact posterior", {
  skip_on_cran()
  z <- c(-0.6, 1.4, -0.2, 2.1); x1 <- c(0, 1, 0, 1); n <- 4; M <- 0.8
  set.seed(99); N <- 4e5
  s2 <- 1 / rgamma(N, 2, rate = 1); b0 <- rnorm(N) * sqrt(10 * s2); b1 <- rnorm(N) * sqrt(10 * s2)
  lm_I <- function(I, g) {          # p(z_I | gamma) with the Laplace kernel, by Monte Carlo
    ll <- 0
    for (i in I) ll <- ll - abs(z[i] - b0 - g * b1 * x1[i]) / s2 - log(2 * s2)
    mx <- max(ll); mx + log(mean(exp(ll - mx)))
  }
  canon <- function(s) match(s, unique(s))
  parts <- unique(t(apply(as.matrix(expand.grid(rep(list(1:n), n))), 1, canon)))
  lp <- log_prior_by_size(model_prior_womack(1), 1)
  res <- do.call(rbind, lapply(seq_len(nrow(parts)), function(i) do.call(rbind, lapply(0:1, function(g) {
    s <- parts[i, ]; tab <- table(s)
    data.frame(key = paste(paste(s, collapse = ""), g),
               lp = length(tab) * log(M) + sum(lgamma(tab)) + sum(sapply(split(1:n, s), lm_I, g = g)) + lp[g + 1])
  }))))
  res$prob <- exp(res$lp - max(res$lp)); res$prob <- res$prob / sum(res$prob)
  set.seed(42)
  fit <- fit_ddp(exp(z), cbind(x1 = x1), scale_y = FALSE,
                 mcmc = ddp_mcmc_v3(60000, 1000, 1, keep_alloc = TRUE, alloc_thin = 1, update_M = FALSE),
                 init = ddp_init(M = M))
  keys <- paste(apply(fit$alloc, 1, function(s) paste(canon(s), collapse = "")), fit$gamma[, 1])
  freq <- as.numeric(table(factor(keys, levels = res$key))) / length(keys)
  expect_lt(max(abs(freq - res$prob)), 0.01)
})

for (lap in c(FALSE, TRUE)) {
  test_that(paste("the annealed joint move and merge-split updates target the exact posterior, laplace =", lap), {
    skip_on_cran()
    z <- c(-0.6, 1.4, -0.2, 2.1); x1 <- c(0, 1, 0, 1)
    v <- c(0.5, 0.9, 1.4, 0.3); M <- 0.8
    pr <- ddp_prior(mu0 = 0, tau = 10, a_sigma2 = 2, b_sigma2 = 1)
    mp <- model_prior_womack(1)
    ex <- exact_posterior(z, cbind(1, x1), v, M, pr, log_prior_by_size(mp, 1), lap)
    set.seed(7)
    fit <- fit_ddp(exp(z), cbind(x1 = x1), kernel = if (lap) "laplace" else "gaussian",
                   model_prior = mp, prior = pr, scale_y = FALSE,
                   mcmc = ddp_mcmc(60000, 1000, 1, n_gamma_flips = 0, keep_alloc = TRUE, alloc_thin = 1,
                                   update_M = FALSE, update_v = FALSE, laplace_method = "augmented",
                                   anneal_every = 1, n_anneal = 4, anneal_tmin = 0.01,
                                   n_split_merge = 2, n_split_merge_anneal = 1),
                   init = ddp_init(M = M, v = v))
    expect_gt(fit$accepted_anneal, 1000)
    canon <- function(s) match(s, unique(s))
    keys <- paste(apply(fit$alloc, 1, function(s) paste(canon(s), collapse = "")), fit$gamma[, 1])
    freq <- table(factor(keys, levels = ex$key)) / length(keys)
    expect_lt(max(abs(as.numeric(freq) - ex$prob)), 0.01)
  })
}

test_that("the annealed joint move with latent scales updated targets the exact posterior", {
  skip_on_cran()
  z <- c(-0.6, 1.4, -0.2, 2.1); x1 <- c(0, 1, 0, 1); n <- 4; M <- 0.8
  set.seed(99); N <- 4e5
  s2 <- 1 / rgamma(N, 2, rate = 1); b0 <- rnorm(N) * sqrt(10 * s2); b1 <- rnorm(N) * sqrt(10 * s2)
  lm_I <- function(I, g) {          # p(z_I | gamma) with the Laplace kernel, by Monte Carlo
    ll <- 0
    for (i in I) ll <- ll - abs(z[i] - b0 - g * b1 * x1[i]) / s2 - log(2 * s2)
    mx <- max(ll); mx + log(mean(exp(ll - mx)))
  }
  canon <- function(s) match(s, unique(s))
  parts <- unique(t(apply(as.matrix(expand.grid(rep(list(1:n), n))), 1, canon)))
  lp <- log_prior_by_size(model_prior_womack(1), 1)
  res <- do.call(rbind, lapply(seq_len(nrow(parts)), function(i) do.call(rbind, lapply(0:1, function(g) {
    s <- parts[i, ]; tab <- table(s)
    data.frame(key = paste(paste(s, collapse = ""), g),
               lp = length(tab) * log(M) + sum(lgamma(tab)) + sum(sapply(split(1:n, s), lm_I, g = g)) + lp[g + 1])
  }))))
  res$prob <- exp(res$lp - max(res$lp)); res$prob <- res$prob / sum(res$prob)
  set.seed(42)
  fit <- fit_ddp(exp(z), cbind(x1 = x1), scale_y = FALSE,
                 mcmc = ddp_mcmc(60000, 1000, 1, n_gamma_flips = 0, keep_alloc = TRUE, alloc_thin = 1, update_M = FALSE,
                                 laplace_method = "augmented", anneal_every = 1, n_anneal = 4, anneal_tmin = 0.01,
                                 n_split_merge = 2, n_split_merge_anneal = 1),
                 init = ddp_init(M = M))
  keys <- paste(apply(fit$alloc, 1, function(s) paste(canon(s), collapse = "")), fit$gamma[, 1])
  freq <- as.numeric(table(factor(keys, levels = res$key))) / length(keys)
  expect_lt(max(abs(freq - res$prob)), 0.01)
})

test_that("the direct Laplace sampler with annealed model moves targets the exact posterior", {
  skip_on_cran()
  z <- c(-0.6, 1.4, -0.2, 2.1, 0.3); X <- cbind(x1 = c(0, 1, 0, 1, 1), x2 = c(0.5, -1, 1.2, 0.1, -0.4))
  n <- 5; M <- 0.8
  set.seed(99); N <- 4e5
  s2 <- 1 / rgamma(N, 2, rate = 1); B <- matrix(rnorm(3 * N), N) * sqrt(10 * s2)
  lm_I <- function(I, g) {
    ll <- 0
    for (i in I) ll <- ll - abs(z[i] - B[, 1] - g[1] * B[, 2] * X[i, 1] - g[2] * B[, 3] * X[i, 2]) / s2 - log(2 * s2)
    mx <- max(ll); mx + log(mean(exp(ll - mx)))
  }
  canon <- function(s) match(s, unique(s))
  parts <- unique(t(apply(as.matrix(expand.grid(rep(list(1:n), n))), 1, canon)))
  lp <- log_prior_by_size(model_prior_womack(1), 2); models <- all_models(2)
  res <- do.call(rbind, lapply(seq_len(nrow(parts)), function(i) do.call(rbind, lapply(seq_len(nrow(models)), function(mm) {
    g <- unlist(models[mm, ]); s <- parts[i, ]; tab <- table(s)
    data.frame(key = paste(paste(s, collapse = ""), paste(g, collapse = "")),
               lp = length(tab) * log(M) + sum(lgamma(tab)) + sum(sapply(split(1:n, s), lm_I, g = g)) + lp[sum(g) + 1])
  }))))
  res$prob <- exp(res$lp - max(res$lp)); res$prob <- res$prob / sum(res$prob)
  set.seed(42)
  fit <- fit_ddp(exp(z), X, scale_y = FALSE,
                 mcmc = ddp_mcmc(100000, 1000, 1, keep_alloc = TRUE, alloc_thin = 1, update_M = FALSE,
                                 anneal_every = 1, n_anneal = 5, anneal_tmin = 0.01),
                 init = ddp_init(M = M))
  keys <- paste(apply(fit$alloc, 1, function(s) paste(canon(s), collapse = "")), apply(fit$gamma, 1, paste, collapse = ""))
  freq <- as.numeric(table(factor(keys, levels = res$key))) / length(keys)
  expect_lt(max(abs(freq - res$prob)), 0.01)
})
