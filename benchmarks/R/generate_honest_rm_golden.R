#!/usr/bin/env Rscript
# Generate R HonestDiD parity goldens for diff-diff's Delta^RM confidence set
# (`_rm_confidence_set`, Rambachan & Roth 2023 Sections 3.2.1-3.2.2).
#
# Requires: R 4.4+, install.packages(c("HonestDiD", "jsonlite")).  HonestDiD 0.2.8.
# Run from the REPO ROOT: `Rscript benchmarks/R/generate_honest_rm_golden.R`
# (the output path below is resolved relative to the working directory).
# Output: benchmarks/data/honest_rm_golden.json
#
# Two tiers, both stored per case, as in generate_honest_flci_golden.R:
#   (1) override-R (PRIMARY): R simulates the least-favorable critical value (1000
#       draws, seed 0). It is replaced by the exact quantile via assignInNamespace.
#       Everything else, including R's linear programs, is unmodified.
#   (2) stock-R (REALISM): the unmodified simulated critical value.
#
# R tests a grid of values. The ends of the set are located on a coarse grid and
# then on a fine one around each end; `step` is the spacing of the fine grid, so an
# end is known up to one `step`.
suppressWarnings(suppressMessages({
  library(HonestDiD)
  library(jsonlite)
  library(parallel)
}))
stopifnot(as.character(packageVersion("HonestDiD")) == "0.2.8")

# Exact 1 - kappa quantile of max_v v'xi over the vertices v of
# {v >= 0 : v'X = 0, v'sd = 1}, xi ~ N(0, sigma). The vertices are enumerated basis
# by basis. For Delta^RM the covariance of the products has rank two, which turns
# the exceedance probability into a one-dimensional average over the angle.
exact_lf_cv <- function(X_T, sigma, hybrid_kappa, sims = NULL, rowsForARP = NULL, seed = NULL) {
  if (!is.null(rowsForARP)) {
    X_T <- as.matrix(X_T)[rowsForARP, , drop = FALSE]
    sigma <- sigma[rowsForARP, rowsForARP]
  }
  sd <- sqrt(diag(sigma))
  if (is.null(X_T)) {
    vertices <- diag(1 / sd)
  } else {
    system <- cbind(sd, X_T)
    size <- ncol(system)
    vertices <- NULL
    for (basis in combn(nrow(system), size, simplify = FALSE)) {
      B <- t(system[basis, , drop = FALSE])
      if (abs(det(B)) <= 1e-10 * prod(sqrt(rowSums(B^2)))) next
      weights <- solve(B, c(1, rep(0, size - 1)))
      if (any(weights < -1e-9)) next
      v <- numeric(nrow(system))
      v[basis] <- weights
      vertices <- rbind(vertices, v)
    }
  }
  e <- eigen(vertices %*% sigma %*% t(vertices), symmetric = TRUE)
  stopifnot(length(e$values) < 3 || e$values[3] < 1e-10 * e$values[1])
  root <- e$vectors[, 1:2] %*% diag(sqrt(pmax(e$values[1:2], 0)))
  angle <- 2 * pi * (seq_len(20000) - 0.5) / 20000
  m <- pmax(apply(root %*% rbind(cos(angle), sin(angle)), 2, max), 0)
  uniroot(function(cv) mean(ifelse(m > 0, exp(-cv^2 / (2 * m^2)), 0)) - hybrid_kappa,
          lower = 1e-6 * max(m), upper = 10 * max(m), tol = 1e-12)$root
}

ends <- function(case, lb, ub, points) {
  set <- suppressWarnings(computeConditionalCS_DeltaRM(
    betahat = case$beta, sigma = case$sigma, numPrePeriods = case$num_pre,
    numPostPeriods = case$num_post, l_vec = case$l_vec, Mbar = case$Mbar,
    alpha = case$alpha, gridPoints = points, grid.lb = lb, grid.ub = ub
  ))
  range(set$grid[set$accept == 1])
}

confidence_set <- function(case) {
  post <- case$num_pre + seq_len(case$num_post)
  theta <- sum(case$l_vec * case$beta[post])
  se <- sqrt(c(t(case$l_vec) %*% case$sigma[post, post] %*% case$l_vec))
  steps <- diff(c(case$beta[seq_len(case$num_pre)], 0))
  reach <- case$Mbar * sum(abs(cumsum(rev(case$l_vec))))
  half <- reach * (max(abs(steps)) + 6 * sqrt(max(diag(case$sigma)))) + 6 * se
  coarse <- ends(case, theta - half, theta + half, 201)
  width <- 2 * half / 200
  list(
    ci_lb = ends(case, coarse[1] - width, coarse[1], 101)[1],
    ci_ub = ends(case, coarse[2], coarse[2] + width, 101)[2],
    step = width / 100
  )
}

set.seed(20261229)
cases <- list()
for (npre in c(1, 2, 4)) {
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
      "Delta^RM conditional least-favorable hybrid set. `ci_lb`/`ci_ub` are override-R ",
      "(exact least-favorable critical value, otherwise unmodified), known up to one ",
      "`step`. `stock_ci_lb`/`stock_ci_ub` use R's critical value from 1000 draws."
    )
  ),
  cases = out
)
out_path <- file.path("benchmarks", "data", "honest_rm_golden.json")
writeLines(toJSON(golden, auto_unbox = TRUE, digits = 14, pretty = TRUE), out_path)
cat("Wrote", out_path, "-", length(cases), "cases\n")
