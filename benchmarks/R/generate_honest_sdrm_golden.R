#!/usr/bin/env Rscript
# Generate R HonestDiD parity goldens for diff-diff's Delta^SDRM confidence set
# (`_sdrm_confidence_set`, Rambachan & Roth 2023 Sections 2.4.5 and 3.2.1-3.2.2).
#
# Requires: R 4.4+, install.packages(c("HonestDiD", "jsonlite")).  HonestDiD 0.2.8.
# Run from the REPO ROOT: `Rscript benchmarks/R/generate_honest_sdrm_golden.R`
# (the output path below is resolved relative to the working directory).
# Output: benchmarks/data/honest_sdrm_golden.json
#
# The two tiers and the grids are those of generate_honest_rm_golden.R: override-R
# replaces the simulated least-favorable critical value by the exact quantile, and
# stock-R is unmodified. The functions are sourced from that script.
suppressWarnings(suppressMessages({
  library(HonestDiD)
  library(jsonlite)
  library(parallel)
}))
stopifnot(as.character(packageVersion("HonestDiD")) == "0.2.8")

# Only the definition of exact_lf_cv, not the run that follows it
shared <- parse(file.path("benchmarks", "R", "generate_honest_rm_golden.R"))
for (e in shared) {
  if (is.call(e) && identical(e[[1]], as.name("<-")) && identical(e[[2]], as.name("exact_lf_cv"))) eval(e)
}

ends <- function(case, lb, ub, points) {
  set <- suppressWarnings(computeConditionalCS_DeltaSDRM(
    betahat = case$beta, sigma = case$sigma, numPrePeriods = case$num_pre,
    numPostPeriods = case$num_post, l_vec = case$l_vec, Mbar = case$Mbar,
    alpha = case$alpha, gridPoints = points, grid.lb = lb, grid.ub = ub
  ))
  range(set$grid[set$accept == 1])
}

confidence_set <- function(case) {
  post <- case$num_pre + seq_len(case$num_post)
  # Estimate minus the straight line through the last pre-period and the reference
  loading <- c(rep(0, case$num_pre), case$l_vec)
  loading[case$num_pre] <- sum(case$l_vec * seq_len(case$num_post))
  theta <- sum(loading * case$beta)
  se <- sqrt(c(t(loading) %*% case$sigma %*% loading))
  bends <- diff(c(case$beta[seq_len(case$num_pre)], 0), differences = 2)
  reach <- case$Mbar * sum(abs(cumsum(cumsum(rev(case$l_vec)))))
  half <- reach * (max(abs(bends)) + 9 * sqrt(max(diag(case$sigma)))) + 6 * se
  coarse <- ends(case, theta - half, theta + half, 201)
  width <- 2 * half / 200
  stopifnot(coarse[1] > theta - half, coarse[2] < theta + half)
  list(
    ci_lb = ends(case, coarse[1] - width, coarse[1], 101)[1],
    ci_ub = ends(case, coarse[2], coarse[2] + width, 101)[2],
    step = width / 100
  )
}

set.seed(20270101)
cases <- list()
for (npre in c(2, 3, 5)) {
  for (npost in c(1, 2, 4)) {
    n <- npre + npost
    l_vecs <- list(rep(1 / npost, npost))
    if (npost > 1) l_vecs <- c(l_vecs, list(c(1, rep(0, npost - 1))))
    if (npost == 2) l_vecs <- c(l_vecs, list(c(-1, 1)))
    for (l in l_vecs) {
      for (Mbar in c(0.5, 1, 2)) {
        root <- matrix(rnorm(n * (n + 3)), n)
        # Violations between none and several standard errors
        cases[[length(cases) + 1]] <- list(
          beta = c(rnorm(npre, sd = sample(c(0.1, 0.4), 1)), rnorm(npost, 1, 0.3)),
          sigma = 0.01 * tcrossprod(root) / (n + 3), num_pre = npre, num_post = npost,
          l_vec = l, Mbar = Mbar, alpha = sample(c(0.05, 0.1), 1)
        )
      }
    }
  }
}

cores <- max(1, detectCores() - 4)
stock <- mclapply(cases, confidence_set, mc.cores = cores, mc.preschedule = FALSE)
assignInNamespace(".compute_least_favorable_cv", exact_lf_cv, "HonestDiD")
exact <- mclapply(cases, confidence_set, mc.cores = cores, mc.preschedule = FALSE)
stopifnot(!any(vapply(c(stock, exact), inherits, logical(1), "try-error")))

out <- lapply(seq_along(cases), function(i) c(cases[[i]], exact[[i]], list(
  stock_ci_lb = stock[[i]]$ci_lb, stock_ci_ub = stock[[i]]$ci_ub
)))
golden <- list(
  meta = list(
    honestdid_version = as.character(packageVersion("HonestDiD")),
    n_cases = length(cases),
    note = paste0(
      "Delta^SDRM conditional least-favorable hybrid set. `ci_lb`/`ci_ub` are override-R ",
      "(exact least-favorable critical value, otherwise unmodified), known up to one ",
      "`step`. `stock_ci_lb`/`stock_ci_ub` use R's critical value from 1000 draws."
    )
  ),
  cases = out
)
out_path <- file.path("benchmarks", "data", "honest_sdrm_golden.json")
writeLines(toJSON(golden, auto_unbox = TRUE, digits = 14, pretty = TRUE), out_path)
cat("Wrote", out_path, "-", length(cases), "cases\n")
