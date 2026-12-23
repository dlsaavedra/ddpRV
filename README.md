# ddpRV

[Guía de instalación y ejemplos en español](GUIA.md) · [Release v0.3.2](https://github.com/dlsaavedra/ddpRV/releases/tag/v0.3.2)

Bayesian model selection for positive responses with regularly varying tails,
via a linear dependent Dirichlet process mixture of Laplace (or Gaussian)
kernels on the log-response, with a spike-and-slab base measure whose model
indicator is shared by all components and a prior on the model space (Womack,
Bernoulli or beta-binomial).

```r
library(ddpRV)
d <- sim_design(400, 5)
y <- sim_regression(d$X, c(1, -1, 0, 1, 0, 1), family = "frechet", index = "tail")$y
fit <- fit_ddp(y, d$X)                       # Laplace kernel, Womack prior (zeta0 = 1)
model_probs(fit, top = 5)
inclusion_probs(fit)
predict_quantile(fit, x = rep(0, 5), probs = c(0.95, 0.99, 0.999))
tail_index_eff(fit, x = rep(0, 5), y0 = c(1e2, 1e4))
```

The sampler is written in C++ (RcppArmadillo). The default (Version 4) uses
the Laplace likelihood directly, with exact updates of the component
parameters, Algorithm 8 of Neal (2000) for the allocations, and an annealed
reversible-jump move that changes the model together with the allocations.
`ddp_mcmc_v3()` gives the algorithm of Version 3, which conditions the model
update on the allocations and latent scales and mixes poorly for large n.
Check convergence by running chains from the null and the full model:

```r
fits <- fit_ddp_chains(y, d$X, n_chains = 2)   # starts at the full and the null model
compare_chains(fits)
```

Scripts that reproduce every table and figure are in `inst/reproduce`.
