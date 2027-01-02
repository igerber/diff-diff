#!/usr/bin/env Rscript
# Golden generator: ForecastedTreatmentEffects vs the R package named in the paper
# (Botosaru, Giacomini & Weidner 2027), LauraZell/FAT_package (`fatEstimator`, MIT).
#
# The package is fetched at a fixed commit and installed into a temporary library, not
# through requirements.R: at this commit its NAMESPACE exports two functions whose
# definitions are commented out, so the published source installs but cannot be loaded.
# The only change made here is to drop those two export lines. They are helpers that
# simulate test data; no estimation code is touched.
#
# Conventions. `treat_time` is the first treated period and `forecast_offset = 0`, so R's
# horizon `hh` is event time `hh - 1`. `pretreatment_window = "manual"` with
# `pretreatment_years = R` is `forecast_window = R`; "full" is every earlier period. The
# analytic SE has divisor n (the paper's Appendix B).
#
# Output: benchmarks/data/forecasted_effects_golden.json (synthetic data and R's results)
# Needs: remotes (for the package's dependencies), jsonlite, network access.
# Usage: Rscript benchmarks/R/generate_forecasted_effects_golden.R

suppressMessages(library(jsonlite))

FAT_SHA <- "0233a7ce3364ad862556e98d296eec66043a7127"
BROKEN_EXPORTS <- c("export(simulate_dfat_testdata)", "export(simulate_fat_testdata)")

work <- tempfile("fat")
lib <- file.path(work, "lib")
dir.create(lib, recursive = TRUE)
archive <- file.path(work, "fat.tar.gz")
download.file(sprintf("https://codeload.github.com/LauraZell/FAT_package/tar.gz/%s", FAT_SHA),
              archive, mode = "wb", quiet = TRUE)
untar(archive, exdir = work)
src <- file.path(work, sprintf("FAT_package-%s", FAT_SHA))
stopifnot(dir.exists(src))  # the folder name carries the commit
namespace <- readLines(file.path(src, "NAMESPACE"))
stopifnot(all(BROKEN_EXPORTS %in% namespace))
writeLines(setdiff(namespace, BROKEN_EXPORTS), file.path(src, "NAMESPACE"))
.libPaths(c(lib, .libPaths()))
remotes::install_deps(src, dependencies = NA, upgrade = "never", quiet = TRUE)
install.packages(src, lib = lib, repos = NULL, type = "source", quiet = TRUE)
# The package uses `%>%` without importing it, so dplyr has to be attached.
suppressMessages({ library(dplyr); library(fatEstimator, lib.loc = lib) })

# Balanced panel, one launch date: 12 units, periods 1-14, launch in period 11. Unit levels,
# unit slopes, curvature, a common shock and noise, so that no order fits exactly.
set.seed(20270101)
N <- 12L; PERIODS <- 14L; LAUNCH <- 11L
panel <- expand.grid(time = seq_len(PERIODS), unit = seq_len(N))
level <- rnorm(N, 10, 3); slope <- rnorm(N, 0.3, 0.2); common <- rnorm(PERIODS, 0, 0.5)
panel$y <- level[panel$unit] + slope[panel$unit] * panel$time + 0.01 * panel$time^2 +
  common[panel$time] + rnorm(nrow(panel)) + ifelse(panel$time >= LAUNCH, 2, 0)
panel$first_treat <- LAUNCH

cases <- list()
for (window in c(LAUNCH - 1L, 6L)) {
  fit <- suppressWarnings(estimate_fat(
    data = panel, unit_var = "unit", time_var = "time", outcome_var = "y",
    treat_time_var = "first_treat", degrees = 0:2, horizons = 1:3,
    se_method = "analytic", beta_estimator = "none", forecast_offset = 0,
    pretreatment_window = if (window == LAUNCH - 1L) "full" else "manual",
    pretreatment_years = if (window == LAUNCH - 1L) NULL else window
  ))$results
  for (i in seq_len(nrow(fit))) {
    cases[[length(cases) + 1L]] <- list(
      forecast_window = window, trend_degree = fit$deg[i], event_time = fit$hh[i] - 1L,
      att = fit$FAT[i], se = fit$sdFAT[i]
    )
  }
}

out <- list(
  meta = list(package = "fatEstimator", commit = FAT_SHA,
              version = as.character(packageVersion("fatEstimator", lib.loc = lib)),
              r_version = R.version.string, launch = LAUNCH),
  panel = as.list(panel), cases = cases
)
path <- file.path("benchmarks", "data", "forecasted_effects_golden.json")
write_json(out, path, auto_unbox = TRUE, digits = NA)
message(sprintf("Wrote %s (%d cases)", path, length(cases)))
