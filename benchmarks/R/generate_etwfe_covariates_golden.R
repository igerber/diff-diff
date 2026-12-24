# Reference values for WooldridgeDiD with covariates, from R's etwfe package.
#
# Run from the repository root:
#   Rscript benchmarks/R/generate_etwfe_covariates_golden.R
# Writes benchmarks/data/etwfe_covariates_golden.json, read by
# tests/test_wooldridge.py::TestCovariateDesign.
#
# The panel is a formula, not a random draw, so the test rebuilds it exactly.
suppressMessages({
  library(etwfe)
  library(jsonlite)
})

panel <- function(balanced) {
  d <- expand.grid(t = 1:5, unit = 0:119)
  d$g <- c(0, 3, 4)[d$unit %% 3 + 1]
  d$z <- sin(1.7 * d$unit)
  post <- d$g > 0 & d$t >= d$g
  # The covariate drifts apart between the cohorts, before and after treatment
  d$x <- cos(2.3 * d$unit + 1.1 * d$t) + 0.5 * d$z + 0.2 * d$t * (d$g > 0) + 0.8 * post
  d$w <- exp(0.5 * d$z + 0.4 * d$z * (d$t == 5))
  d$y <- cos(d$unit) + 0.3 * d$t + d$x + 0.2 * d$t * d$z +
    post * (2 + 0.5 * d$x + d$z) + 0.1 * sin(5.1 * d$unit + 3.7 * d$t)
  if (!balanced) d <- d[!(d$t == 5 & d$z > 0.3 & d$unit %% 4 != 0), ]
  d
}

cells <- list()
overall <- list()
for (balanced in c(TRUE, FALSE)) for (x in c("x", "z")) for (weighted in c(FALSE, TRUE)) {
  d <- panel(balanced)
  args <- list(
    fml = as.formula(paste("y ~", x)), tvar = "t", gvar = "g", data = d, ivar = "unit",
    vcov = ~unit
  )
  if (weighted) args$weights <- ~w
  fit <- suppressWarnings(suppressMessages(do.call(etwfe, args)))
  b <- coef(fit)
  w <- if (weighted) d$w else rep(1, nrow(d))
  for (g in c(3, 4)) for (t in g:5) {
    term <- paste0(".Dtreat:g::", g, ":t::", t)
    s <- d$g == g & d$t == t
    # etwfe centres at the cohort mean; the average effect of the cell is its
    # effect at the mean of the covariate in the cell
    shift <- weighted.mean(d[[x]][s], w[s]) - mean(d[[x]][d$g == g])
    cells[[length(cells) + 1]] <- list(
      balanced = balanced, covariate = x, weighted = weighted, g = g, t = t,
      att = unname(b[term] + shift * b[paste0(term, ":", x, "_dm")])
    )
  }
  if (!weighted) {
    e <- suppressWarnings(emfx(fit, type = "simple", by_xvar = FALSE))
    overall[[length(overall) + 1]] <- list(
      balanced = balanced, covariate = x, att = e$estimate, se = e$std.error
    )
  }
}
out <- list(
  meta = list(etwfe = as.character(packageVersion("etwfe")), r = R.version.string),
  cells = cells, overall = overall
)
write_json(out, "benchmarks/data/etwfe_covariates_golden.json",
  auto_unbox = TRUE, digits = NA, pretty = TRUE)
