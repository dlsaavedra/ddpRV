tarball <- normalizePath("ddpRV_0.3.2.tar.gz", winslash = "/", mustWork = TRUE)
lib <- tempfile("ddprv-lib-")
dir.create(lib)
.libPaths(c(lib, .libPaths()))

cat("R platform:", R.version.string, " / ", R.version$platform, "\n")
print(Sys.info()[c("sysname", "release", "version", "machine")])

if (!identical(Sys.getenv("DDPRV_USE_LOCAL_DEPS"), "true")) {
  repos <- getOption("repos")
  if (!length(repos) || any(repos == "@CRAN@")) {
    repos <- c(CRAN = "https://cloud.r-project.org")
  }
  install.packages(c("Rcpp", "RcppArmadillo"), lib = lib, repos = repos, Ncpus = 2L)
}
stopifnot(requireNamespace("Rcpp", quietly = TRUE),
          requireNamespace("RcppArmadillo", quietly = TRUE))
cat("Rcpp:", as.character(packageVersion("Rcpp")), "\n")
cat("RcppArmadillo:", as.character(packageVersion("RcppArmadillo")), "\n")

r <- file.path(R.home("bin"), if (.Platform$OS.type == "windows") "R.exe" else "R")
Sys.setenv(R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep))
status <- system2(r, c("CMD", "INSTALL", "-l", shQuote(lib), shQuote(tarball)))
stopifnot(status == 0L)

library(ddpRV, lib.loc = lib)
stopifnot(packageVersion("ddpRV", lib.loc = lib) == "0.3.2",
          "ddpRV" %in% names(getLoadedDLLs()))
cat("Native library:", getLoadedDLLs()[["ddpRV"]][["path"]], "\n")

x <- cbind(x1 = rep(c(0, 1), each = 10))
set.seed(42)
y <- exp(1 + 0.5 * x[, 1] + rnorm(nrow(x), sd = 0.3))
for (kernel in c("laplace", "gaussian")) {
  fit <- fit_ddp(y, x, kernel = kernel, mcmc = ddp_mcmc(60, 20, 2))
  stopifnot(inherits(fit, "ddpsel"),
            identical(dim(fit$gamma), c(20L, 1L)),
            all(fit$gamma %in% 0:1))
  cat("fit_ddp /", kernel, ": OK\n")
}
unlink(lib, recursive = TRUE)
