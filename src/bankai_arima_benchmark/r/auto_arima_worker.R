#!/usr/bin/env Rscript
# Canonical R reference worker: forecast::auto.arima with stepwise = TRUE.
#
# Parallelism is applied ACROSS series (parallel::mclapply). The argument
# auto.arima(parallel = TRUE) is never used because it silently disables the
# stepwise search and would change the algorithm under comparison.
#
# I/O contract (raw little-endian binaries, written and read by rengine.py):
#   <input>.y       float64[n_obs]        concatenated training values
#   <input>.indptr  int32[n_series + 1]   CSR-style series boundaries (0-based)
#   <output>.fc     float64[n_series * horizon * (1 + 2 * n_levels)]
#                   row-major by series, then horizon step, then
#                   (mean, lo_l1, hi_l1, lo_l2, hi_l2, ...)
#   <output>.meta   key=value lines with timings and provenance
#
# Timing phases are reported separately: package load, data read, warmup,
# pure fit + forecast, and result write.

parse_args <- function(argv) {
  out <- list()
  i <- 1
  while (i <= length(argv)) {
    key <- sub("^--", "", argv[[i]])
    out[[key]] <- argv[[i + 1]]
    i <- i + 2
  }
  out
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
required <- c("input", "output", "season-length", "horizon", "threads", "approximation")
missing_args <- setdiff(required, names(args))
if (length(missing_args) > 0) {
  stop(paste("Missing arguments:", paste(missing_args, collapse = ", ")))
}

season_length <- as.integer(args[["season-length"]])
horizon <- as.integer(args[["horizon"]])
threads <- as.integer(args[["threads"]])
approx_mode <- args[["approximation"]]
nmodels <- if (is.null(args[["nmodels"]])) 94L else as.integer(args[["nmodels"]])
levels <- if (is.null(args[["levels"]]) || args[["levels"]] == "") {
  numeric(0)
} else {
  as.numeric(strsplit(args[["levels"]], ",")[[1]])
}
do_warmup <- is.null(args[["no-warmup"]]) || args[["no-warmup"]] != "1"

if (!(approx_mode %in% c("exact", "approx", "auto"))) {
  stop("--approximation must be one of: exact, approx, auto")
}

# Stepwise is fixed by protocol; it is echoed to the meta file for auditing.
STEPWISE <- TRUE
INNER_PARALLEL <- FALSE

t0 <- proc.time()[["elapsed"]]
suppressPackageStartupMessages({
  library(forecast)
  library(parallel)
})
t_load <- proc.time()[["elapsed"]] - t0

t0 <- proc.time()[["elapsed"]]
indptr_path <- paste0(args[["input"]], ".indptr")
y_path <- paste0(args[["input"]], ".y")
n_indptr <- file.info(indptr_path)$size / 4
indptr <- readBin(indptr_path, what = "integer", n = n_indptr, size = 4, endian = "little")
n_series <- length(indptr) - 1L
y_flat <- readBin(y_path, what = "double", n = indptr[n_series + 1L], size = 8, endian = "little")
t_read <- proc.time()[["elapsed"]] - t0

n_cols <- 1L + 2L * length(levels)

fit_one <- function(i) {
  y <- y_flat[(indptr[i] + 1L):indptr[i + 1L]]
  res <- tryCatch({
    x <- ts(y, frequency = season_length)
    fit <- switch(approx_mode,
      exact = auto.arima(x, stepwise = STEPWISE, parallel = INNER_PARALLEL,
                         nmodels = nmodels, approximation = FALSE),
      approx = auto.arima(x, stepwise = STEPWISE, parallel = INNER_PARALLEL,
                          nmodels = nmodels, approximation = TRUE),
      auto = auto.arima(x, stepwise = STEPWISE, parallel = INNER_PARALLEL,
                        nmodels = nmodels)
    )
    out <- matrix(NA_real_, nrow = horizon, ncol = n_cols)
    if (length(levels) > 0) {
      fc <- forecast(fit, h = horizon, level = levels)
      out[, 1] <- as.numeric(fc$mean)
      for (j in seq_along(levels)) {
        out[, 2 * j] <- as.numeric(fc$lower[, j])
        out[, 2 * j + 1] <- as.numeric(fc$upper[, j])
      }
    } else {
      fc <- forecast(fit, h = horizon)
      out[, 1] <- as.numeric(fc$mean)
    }
    list(values = out, failed = FALSE)
  }, error = function(e) {
    list(values = matrix(NA_real_, nrow = horizon, ncol = n_cols), failed = TRUE)
  })
  res
}

t_warmup <- 0
if (do_warmup) {
  t0 <- proc.time()[["elapsed"]]
  n_w <- max(36L, 3L * season_length)
  w <- ts(seq(10, 30, length.out = n_w) + sin(seq_len(n_w)), frequency = season_length)
  invisible(forecast(auto.arima(w, stepwise = STEPWISE, parallel = INNER_PARALLEL), h = 4))
  t_warmup <- proc.time()[["elapsed"]] - t0
}

t0 <- proc.time()[["elapsed"]]
if (threads > 1L) {
  results <- mclapply(seq_len(n_series), fit_one, mc.cores = threads, mc.preschedule = TRUE)
} else {
  results <- lapply(seq_len(n_series), fit_one)
}
t_fit <- proc.time()[["elapsed"]] - t0

t0 <- proc.time()[["elapsed"]]
n_failed <- 0L
flat <- numeric(n_series * horizon * n_cols)
block <- horizon * n_cols
for (i in seq_len(n_series)) {
  r <- results[[i]]
  if (!is.list(r) || is.null(r$values)) {
    # mclapply returns a try-error object when a forked child dies.
    n_failed <- n_failed + 1L
    vals <- rep(NA_real_, block)
  } else {
    if (isTRUE(r$failed)) n_failed <- n_failed + 1L
    vals <- as.numeric(t(r$values))
  }
  flat[((i - 1L) * block + 1L):(i * block)] <- vals
}
writeBin(flat, paste0(args[["output"]], ".fc"), size = 8, endian = "little")
t_write <- proc.time()[["elapsed"]] - t0

meta <- c(
  sprintf("r_version=%s", paste(R.version$major, R.version$minor, sep = ".")),
  sprintf("forecast_version=%s", as.character(packageVersion("forecast"))),
  sprintf("stepwise=%s", STEPWISE),
  sprintf("inner_parallel=%s", INNER_PARALLEL),
  sprintf("parallel_backend=%s", if (threads > 1L) "parallel::mclapply" else "lapply"),
  sprintf("mc_cores=%d", threads),
  sprintf("approximation=%s", approx_mode),
  sprintf("nmodels=%d", nmodels),
  sprintf("omp_num_threads=%s", Sys.getenv("OMP_NUM_THREADS", unset = "")),
  sprintf("openblas_num_threads=%s", Sys.getenv("OPENBLAS_NUM_THREADS", unset = "")),
  sprintf("n_series=%d", n_series),
  sprintf("n_failed=%d", n_failed),
  sprintf("n_cols=%d", n_cols),
  sprintf("load_seconds=%.6f", t_load),
  sprintf("read_seconds=%.6f", t_read),
  sprintf("warmup_seconds=%.6f", t_warmup),
  sprintf("fit_forecast_seconds=%.6f", t_fit),
  sprintf("write_seconds=%.6f", t_write)
)
writeLines(meta, paste0(args[["output"]], ".meta"))
