# EEG application (Version 4): posterior model probabilities by enumeration.
# For each band, each of the 2^5 = 32 models and each of R independent runs,
# the marginal likelihood is estimated by sequential Monte Carlo over the
# observations (evidence_smc()). Tasks: 2 bands x 32 models x R runs.
#   Rscript eeg_evidence.R <task ids>     or a SLURM array 1-(64 * R)
# Afterwards, run without arguments outside SLURM to combine the results.
source("settings.R")   # run from inst/reproduce
out <- file.path(RESULTS, "eeg_evidence"); dir.create(out, recursive = TRUE, showWarnings = FALSE)
R_RUNS <- as.integer(Sys.getenv("DDPRV_EVIDENCE_RUNS", "4"))
N_PART <- as.integer(Sys.getenv("DDPRV_EVIDENCE_N", "512"))
models <- as.matrix(all_models(5))
grid <- expand.grid(model = seq_len(nrow(models)), band = c("alpha", "beta"), run = seq_len(R_RUNS),
                    stringsAsFactors = FALSE)
X <- stats::model.matrix(~ condition, data = ddpRV::eeg)[, -1]

args <- commandArgs(trailingOnly = TRUE)
tasks <- if (length(args)) as.integer(args) else
  if (nzchar(Sys.getenv("SLURM_ARRAY_TASK_ID"))) task_id() else integer(0)
for (t in tasks) {
  g <- grid[t, ]
  gam <- models[g$model, ]
  f <- file.path(out, sprintf("ev_%s_%s_N%d_run%d.rds", g$band, paste(gam, collapse = ""), N_PART, g$run))
  if (file.exists(f)) next
  e <- evidence_smc(ddpRV::eeg[[g$band]], X, gam, prior = PRIOR, N = N_PART, seed = 10000 * g$run + g$model)
  saveRDS(list(band = g$band, model = paste(gam, collapse = ""), run = g$run, N = N_PART,
               log_evidence = e$log_evidence, K = mean(e$K), seconds = e$elapsed), f)
}

if (length(tasks) == 0) {
  res <- do.call(rbind, lapply(list.files(out, full.names = TRUE), function(f) as.data.frame(readRDS(f))))
  lps <- log_prior_by_size(model_prior_womack(1), 5)
  for (b in unique(res$band)) {
    d <- res[res$band == b, ]
    tab <- do.call(rbind, lapply(split(d, d$model), function(x) data.frame(
      model = x$model[1], runs = nrow(x), log_evidence = ddpRV:::logsumexp(x$log_evidence) - log(nrow(x)),
      spread = diff(range(x$log_evidence)))))
    tab$log_post <- tab$log_evidence + lps[nchar(gsub("0", "", tab$model)) + 1]
    tab$prob <- exp(tab$log_post - ddpRV:::logsumexp(tab$log_post))
    cat("\nBand:", b, "\n"); print(head(tab[order(-tab$prob), ], 10), row.names = FALSE, digits = 4)
  }
}
