# ddpRV

[Guía de instalación y ejemplos en español](GUIA.md) · [Release v0.3.2](https://github.com/dlsaavedra/ddpRV/releases/tag/v0.3.2)

`ddpRV` selects predictors and estimates the conditional distribution of a positive response with a regularly varying tail. It fits a linear dependent Dirichlet process mixture of Laplace or Gaussian kernels to the log-response. The mixture components share a model indicator, and a spike-and-slab base measure sets excluded coefficients to zero. The package reports posterior inclusion probabilities, survival curves, and predictive quantiles on the original response scale.

## Install version 0.3.2

You need R 4.2 or later. The file `ddpRV_0.3.2.tar.gz` contains the source package, so R compiles its C++ routines during installation.

- **Windows x64.** Install the Rtools version that matches your version of R. For example, use Rtools45 with R 4.5 or 4.6. R detects Rtools automatically when you use the default installation location. [Rtools on CRAN](https://cran.r-project.org/bin/windows/Rtools/)
- **Linux.** Install the compilers and R development libraries. On Ubuntu or Debian, if you have administrator privileges, run `sudo apt install r-base-dev`. This package pulls in the dependencies needed to compile and link against BLAS and LAPACK.

Download `ddpRV_0.3.2.tar.gz` from [release v0.3.2 on GitHub](https://github.com/dlsaavedra/ddpRV/releases/tag/v0.3.2). The repository is private, so you need GitHub access to download the file. You can also use an existing copy of the archive.

Open a new R session and select the archive when the file picker opens.

```r
install.packages(c("Rcpp", "RcppArmadillo"),
                 repos = "https://cloud.r-project.org")
install.packages(file.choose(), repos = NULL, type = "source")
library(ddpRV)
packageVersion("ddpRV")
```

In a session without a graphical interface, replace `file.choose()` with the path to the archive. For example, use `"ddpRV_0.3.2.tar.gz"` if the file is in the working directory. For this release, `packageVersion("ddpRV")` should return `0.3.2`.

## Example 1. Fit the model and examine predictor selection

Simulate a Fréchet response with three candidate predictors. In these data, `x1` and `x3` affect the conditional scale, and the tail index is common to all observations. Supply the predictors in `X`. The fitting function adds the intercept.

```r
library(ddpRV)

X <- sim_design(n = 120, p = 3, seed = 271)$X
data_sim <- sim_regression(
  X,
  beta = c(0.5, 1.8, 0, -1.6),
  family = "frechet",
  index = "scale"
)

set.seed(371)
fit <- fit_ddp(
  y = data_sim$y,
  X = X,
  kernel = "laplace",
  mcmc = ddp_mcmc(n_iter = 2500, burn = 500, thin = 5)
)

inclusion_probs(fit)
model_probs(fit, top = 5)
```

`inclusion_probs()` reports the proportion of retained draws in which each predictor is included. `model_probs()` ranks the models visited by their posterior frequencies. This example uses a short chain. In an analysis, compare chains initialized at different models with `fit_ddp_chains()` and `compare_chains()`.

## Example 2. Compare conditional quantiles and survival curves

Use the previous fit to compare two profiles that differ only in `x1`. Give the predictor values in the same order as the columns of `X`. By default, `predict_quantile()` and `predict_survival()` average over the sampled models using the occupied components in each draw. Predictions are on the original response scale.

```r
profile_low <- c(-1, 0, 0)
profile_high <- c(1, 0, 0)
levels <- c(0.90, 0.95, 0.99)

q_low <- predict_quantile(fit, x = profile_low, probs = levels)
q_high <- predict_quantile(fit, x = profile_high, probs = levels)

data.frame(
  level = levels,
  x1_low = q_low$predictive,
  x1_high = q_high$predictive
)

upper_limit <- max(q_low$predictive, q_high$predictive)
grid <- exp(seq(log(1), log(upper_limit), length.out = 100))
s_low <- predict_survival(fit, x = profile_low, grid = grid)
s_high <- predict_survival(fit, x = profile_high, grid = grid)

matplot(grid, cbind(s_low$mean, s_high$mean),
        type = "l", lty = c(1, 2), col = c("#184E77", "#B14B26"),
        log = "x", xlab = "Response", ylab = "Exceedance probability")
legend("topright", legend = c("x1 = -1", "x1 = 1"),
       lty = c(1, 2), col = c("#184E77", "#B14B26"), bty = "n")
```

`predictive` gives the quantile obtained by inverting the posterior mean survival function. `lower` and `upper` give pointwise posterior intervals for the draw-specific quantiles or exceedance probabilities.

## Example 3. Set the priors, starting values, and sampler controls

Continue with the simulated data from Example 1. The model-space prior controls which predictors enter the mixture. The base measure supplies priors for the active component coefficients and the kernel parameter. A separate prior controls the Dirichlet process concentration `M`.

### Compare model-space priors and specify the base measure

```r
y <- data_sim$y
n <- nrow(X)
p <- ncol(X)

model_priors <- list(
  Womack = model_prior_womack(zeta0 = 1),
  Bernoulli = model_prior_bernoulli(omega = 1 / 3),
  Beta_binomial = model_prior_betabinom(a = 1, b = 2)
)

sizes <- 0:p
size_probs <- vapply(
  model_priors,
  function(pr) exp(lchoose(p, sizes) + log_prior_by_size(pr, p)),
  numeric(length(sizes))
)
round(data.frame(size = sizes, size_probs), 3)

base_prior <- ddp_prior(
  mu0 = c(0, rep(0, p)),
  tau = 5,
  a_sigma2 = 3,
  b_sigma2 = 1,
  a_M = 2,
  b_M = 1
)
```

- **Model space.** `zeta0` controls the Womack prior's relative weight on smaller models. `omega` is the fixed inclusion probability under the independent Bernoulli prior. In the beta-binomial prior, the common inclusion probability has a Beta(`a`, `b`) distribution. The table sums the mass over all models of each size. `log_prior_by_size()` returns the log probability of one model at each size.
- **Component parameters.** `mu0` is the prior mean, with the intercept first. A scalar can specify a common mean. The covariance of the active coefficients conditional on the kernel parameter is `tau * sigma2 * I`. `a_sigma2` and `b_sigma2` are the shape and scale of the inverse-gamma prior on `sigma2`, stored as the Laplace scale or the Gaussian variance.
- **Concentration.** `a_M` and `b_M` are the Gamma shape and rate. The example uses a prior mean of 2 for `M`. This prior is separate from the starting value `M` in each chain.

### Initialize and fit two chains

The first chain starts at the full model with three components formed from quantiles of the log-response. The second starts at the intercept-only model and uses an explicit partition at the sample median. Both use the beta-binomial model prior and the augmented Laplace representation.

```r
initial_states <- list(
  ddp_init(
    gamma = rep(1L, p), n_clusters = 3, M = 1.5,
    s = NULL, v = rep(0.5, n)
  ),
  ddp_init(
    gamma = rep(0L, p), M = 0.5,
    s = as.integer(y > median(y)), v = rep(0.5, n)
  )
)

mcmc_control <- ddp_mcmc(
  n_iter = 4000, burn = 1000, thin = 5,
  n_gamma_flips = 1,
  keep_alloc = TRUE, alloc_thin = 5, verbose = FALSE,
  update_M = TRUE, update_v = TRUE,
  anneal_every = 10, n_anneal = 12, anneal_tmin = 0.002,
  n_split_merge = 1, n_split_merge_anneal = 1,
  exact_theta = TRUE, laplace_method = "augmented", m_aux = 4
)

set.seed(915)
chains <- fit_ddp_chains(
  y = y, X = X,
  n_chains = length(initial_states), inits = initial_states,
  kernel = "laplace",
  model_prior = model_priors$Beta_binomial,
  prior = base_prior,
  mcmc = mcmc_control,
  scale_y = TRUE
)

diagnostics <- compare_chains(chains)
diagnostics$inclusion
diagnostics$max_diff_inclusion
diagnostics$acceptance
plot_trace(chains)
```

| Settings | What they control |
| --- | --- |
| `kernel`, `scale_y` | Choose `"laplace"` or `"gaussian"`. With `scale_y = TRUE`, the priors apply to the model for the centered and scaled log-response, and predictions are transformed back. |
| `gamma`, `n_clusters`, `M`, `s`, `v` | Set the initial model, number of components, concentration, allocations, and latent scales. Supply one allocation per observation to override `n_clusters`. Initial latent scales apply to the augmented Laplace sampler. Use `init = ddp_init(...)` for a single `fit_ddp()` call and `inits` for multiple chains. |
| `n_iter`, `burn`, `thin`, `keep_alloc`, `alloc_thin`, `verbose` | Set run length, burn-in, retention, and progress messages. Here each chain retains 600 posterior draws and stores the allocations for every fifth retained draw. |
| `n_gamma_flips`, `n_split_merge`, `n_split_merge_anneal` | In the augmented Laplace and Gaussian samplers, these control single-predictor model moves and merge-split moves outside and inside annealing, respectively. |
| `anneal_every`, `n_anneal`, `anneal_tmin` | Set the proposal interval, number of annealing steps, and smallest positive variance multiplier. Use `NULL` for the package's choices of `n_anneal` or `anneal_tmin`. With annealing enabled, the slope entries of `mu0` must be zero. Version 0.3.2 also enforces zero slope means in the direct Laplace sampler when annealing is disabled. |
| `laplace_method`, `exact_theta`, `m_aux` | The direct Laplace sampler uses `m_aux` auxiliary components in Neal's Algorithm 8. The augmented Laplace sampler uses `exact_theta` to add a component-parameter update that integrates out the latent scales. |
| `update_M`, `update_v` | Keep these enabled to sample `M` and, for augmented Laplace, the latent scales. Setting either to `FALSE` in the applicable sampler conditions on the corresponding starting values. |

`fit_ddp_chains()` can run with base R. With `future.apply` installed, it follows the current `future::plan()` and uses independent random-number streams. With `coda` installed, `compare_chains()` also reports potential scale reduction factors for the model size and log conditional marginal likelihood when they can be computed. Use the traces and the between-chain differences in inclusion probabilities to decide whether these runs need extending.

The default Version 4 sampler uses `laplace_method = "direct"`. To use it with the same priors, change that setting in `mcmc_control` and refit. It uses `m_aux` and the annealed model move. Setting `anneal_every = 0` in this sampler fixes the model at its initial indicator. `ddp_mcmc_v3()` selects the earlier augmented algorithm for reproducing Version 3 results. It uses single-predictor moves and can mix slowly for large samples.

### Customize the predictive summary

The following uses the first chain to illustrate how to compare model averaging with conditioning on the highest posterior probability model. Both summaries use the same predictor profile and occupied-component weights.

```r
profile <- c(1, 0, 0)
probs <- c(0.90, 0.95, 0.99)

q_bma <- predict_quantile(
  fit = chains[[1]], x = profile, probs = probs, scale = "y",
  model = "bma", include_base = FALSE, n_base = 500,
  level = 0.90, return_draws = TRUE
)
q_hpm <- predict_quantile(
  fit = chains[[1]], x = profile, probs = probs, scale = "y",
  model = "hpm", include_base = FALSE, n_base = 500,
  level = 0.90, return_draws = TRUE
)

data.frame(
  probability = probs,
  bma = q_bma$predictive, bma_lower = q_bma$lower, bma_upper = q_bma$upper,
  hpm = q_hpm$predictive, hpm_lower = q_hpm$lower, hpm_upper = q_hpm$upper
)

tail_index_eff(chains[[1]], x = profile, y0 = c(10, 100),
               model = "bma", level = 0.90)
```

Use `scale = "log"` for summaries on the log-response scale. Setting `include_base = TRUE` adds the base-measure contribution with weight `M / (n + M)` in each draw. `n_base` controls its Monte Carlo approximation and is used only when that contribution is included. It can affect very high quantiles when the exceedance probability is of the same order as that weight. `level` sets the pointwise interval probability, and `return_draws` returns the values used to summarize each draw. `tail_index_eff()` evaluates the effective tail index at specified levels of the original response.

## Help and reproduction materials

See `?ddpRV::fit_ddp`, `?ddpRV::ddp_prior`, `?ddpRV::model_priors`, `?ddpRV::ddp_mcmc`, `?ddpRV::predict_quantile`, and `?ddpRV::eeg` in R. The manuscript's reproduction scripts are in `inst/reproduce`. After installation, find them with `system.file("reproduce", package = "ddpRV")`.
