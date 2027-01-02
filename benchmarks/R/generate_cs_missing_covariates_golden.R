#!/usr/bin/env Rscript
# Golden values for CallawaySantAnna with missing covariate values vs R did::att_gt.
#
# Usage:   Rscript benchmarks/R/generate_cs_missing_covariates_golden.R
# Output:  benchmarks/data/cs_missing_covariates_golden.json
#
# Treatment depends on x and the outcome trend does too, so an estimate that drops
# the adjustment is far off. Three patterns of missing x:
#   x_one    one comparison unit, in every period (R default)
#   x_units  five units, in every period (R default)
#   x_rows   single rows (allow_unbalanced_panel=TRUE; R's default drops the whole
#            unit there, which CallawaySantAnna does not do)
suppressMessages({
  library(did)
  library(jsonlite)
})

set.seed(20261231)
n <- 200
periods <- 5
xi <- rnorm(n)
gi <- ifelse(runif(n) < plogis(xi), ifelse(runif(n) < 0.5, 3, 4), 0)
ai <- rnorm(n)
df <- data.frame(unit = rep(1:n, each = periods), period = rep(1:periods, n))
df$g <- gi[df$unit]
df$x <- round(xi[df$unit], 6)
df$y <- round(ai[df$unit] + 0.5 * df$x * df$period + 0.2 * df$period +
  (df$g > 0 & df$period >= df$g) + rnorm(nrow(df), 0, 0.5), 6)
df$x_one <- ifelse(df$unit == which(gi == 0)[1], NA, df$x)
df$x_units <- ifelse(df$unit %in% sample(n, 5), NA, df$x)
df$x_rows <- ifelse(runif(nrow(df)) < 0.02, NA, df$x)

fits <- list()
for (method in c("reg", "ipw", "dr")) {
  for (covariate in c("x_one", "x_units", "x_rows")) {
    out <- suppressWarnings(att_gt(
      yname = "y", tname = "period", idname = "unit", gname = "g", data = df,
      xformla = as.formula(paste("~", covariate)), control_group = "nevertreated",
      est_method = method, allow_unbalanced_panel = covariate == "x_rows",
      bstrap = FALSE, cband = FALSE
    ))
    agg <- aggte(out, type = "simple", bstrap = FALSE, cband = FALSE)
    fits[[length(fits) + 1]] <- list(
      method = method, covariate = covariate, n_units = out$n,
      g = out$group, t = out$t, att = out$att, se = out$se,
      overall_att = agg$overall.att, overall_se = agg$overall.se
    )
  }
}

golden <- list(
  meta = list(
    did_version = as.character(packageVersion("did")),
    drdid_version = as.character(packageVersion("DRDID")),
    seed = 20261231
  ),
  data = as.list(df[c("unit", "period", "g", "y", "x_one", "x_units", "x_rows")]),
  fits = fits
)
out_path <- file.path("benchmarks", "data", "cs_missing_covariates_golden.json")
write_json(golden, out_path, digits = 12, auto_unbox = TRUE, na = "null")
cat("wrote", out_path, "\n")
