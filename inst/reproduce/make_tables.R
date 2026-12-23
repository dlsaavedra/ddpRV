# Aggregate saved replicates into the tables and figure inputs of the manuscript.
source("settings.R")   # run from inst/reproduce
out <- file.path(RESULTS, "tables"); dir.create(out, recursive = TRUE, showWarnings = FALSE)
for (fam in c("frechet", "gpd")) for (idx in c("tail", "scale")) {
  # Figure 4 and Figures S1-S3 (pixel plots)
  r1 <- collect_results(file.path(RESULTS, "scenario1"), sprintf("^s1_laplace_%s_%s_", fam, idx))
  for (nn in unique(sapply(r1, `[[`, "n")))
    saveRDS(pixel_matrix(r1[sapply(r1, `[[`, "n") == nn]),
            file.path(out, sprintf("pixel_%s_%s_n%d.rds", fam, idx, nn)))
  # Table 2, Tables S3, S6-S7 (M1-M4) and S8-S13 (confusion)
  for (pr in c("womack1", "bernoulli", "betabinom")) {
    r2 <- collect_results(file.path(RESULTS, "scenario2_p20"), sprintf("^s2_laplace_%s_%s_%s_", pr, fam, idx))
    if (length(r2)) {
      write.csv(round(table_model_class(r2), 2), file.path(out, sprintf("s2_class_%s_%s_%s.csv", pr, fam, idx)))
      write.csv(round(table_confusion(r2), 2), file.path(out, sprintf("s2_confusion_%s_%s_%s.csv", pr, fam, idx)))
    }
  }
}
