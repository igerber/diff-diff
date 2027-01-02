#!/usr/bin/env Rscript
# Golden generator: LPDiD survey standard errors when a PSU has no row at a horizon,
# vs survey::svyglm on subset() of the design of the whole panel (domain estimation,
# Lumley 2004 section 3.4).
#
# Reads benchmarks/data/lpdid_survey_panel.csv (generate_lpdid_survey_golden.R) and keeps
# only periods 4-6 of PSUs 2, 3 and 14. At most horizons stratum 1 is then left with one
# PSU, so a design made from the rows of the horizon would lose that stratum.
#
# Output: benchmarks/data/lpdid_survey_domain_golden.json, c(estimate, SE) per horizon.
#
# Usage:
#   Rscript benchmarks/R/generate_lpdid_survey_domain_golden.R

suppressMessages({ library(survey); library(jsonlite) })
options(survey.lonely.psu = "fail")

PRE <- 3L; POST <- 4L
panel <- read.csv(file.path("benchmarks", "data", "lpdid_survey_panel.csv"))
panel <- panel[!(panel$psu %in% c(2, 3, 14)) | panel$time %in% 4:6, ]

key <- paste(panel$unit, panel$time)
at <- function(col, k) panel[[col]][match(paste(panel$unit, panel$time + k), key)]
first <- tapply(ifelse(panel$treat == 1, panel$time, Inf), panel$unit, min)
panel$entry <- as.integer(first[as.character(panel$unit)] == panel$time)

horizon <- function(h, formula, make_design) {
  panel$Dy <- at("y", h) - at("y", -1L)
  later <- if (h >= 0) at("treat", h) else panel$treat
  clean <- !is.na(panel$Dy) & (panel$entry == 1 | later == 0)
  panel$clean <- clean & !is.na(clean)
  fit <- svyglm(formula, design = subset(make_design(panel), clean))
  unname(c(coef(fit)["entry"], SE(fit)["entry"]))
}
horizons <- c(-(PRE:2), 0:POST)
event_study <- function(formula, make_design) {
  setNames(lapply(horizons, horizon, formula, make_design), horizons)
}
full <- function(d) svydesign(ids = ~psu, strata = ~stratum, fpc = ~fpc, weights = ~weight, data = d)
units <- function(d) svydesign(ids = ~unit, weights = ~weight, data = d)

golden <- list(
  meta = list(r_version = R.version.string, survey_version = as.character(packageVersion("survey"))),
  full = event_study(Dy ~ entry + factor(time), full),
  units = event_study(Dy ~ entry + factor(time), units),
  covariate = event_study(Dy ~ entry + x + factor(time), full)
)
write_json(golden, file.path("benchmarks", "data", "lpdid_survey_domain_golden.json"),
           auto_unbox = TRUE, pretty = TRUE, digits = 12)
