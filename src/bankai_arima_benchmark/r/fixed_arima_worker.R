#!/usr/bin/env Rscript
# Fixed-order reference fits with forecast::Arima for the parity experiment.
#
# Inputs (written by parity.py):
#   <input>.y, <input>.indptr   raw little-endian panel (see auto_arima_worker.R)
#   <input>.tasks               TSV: task, series, p, d, q, P, D, Q, mean, drift, method
# Output:
#   <output>.csv                one row per task: ok, loglik, aic, aicc, bic, sigma2,
#                               n_coef, then horizon x (mean, lo, hi) at the given level

parse_args <- function(argv) {
  out <- list()
  i <- 1
  while (i <= length(argv)) {
    out[[sub("^--", "", argv[[i]])]] <- argv[[i + 1]]
    i <- i + 2
  }
  out
}

args <- parse_args(commandArgs(trailingOnly = TRUE))
season_length <- as.integer(args[["season-length"]])
horizon <- as.integer(args[["horizon"]])
threads <- as.integer(args[["threads"]])
level <- as.numeric(args[["level"]])

suppressPackageStartupMessages({
  library(forecast)
  library(parallel)
})

indptr_path <- paste0(args[["input"]], ".indptr")
indptr <- readBin(indptr_path, what = "integer", n = file.info(indptr_path)$size / 4, size = 4, endian = "little")
n_series <- length(indptr) - 1L
y_flat <- readBin(paste0(args[["input"]], ".y"), what = "double", n = indptr[n_series + 1L], size = 8, endian = "little")
tasks <- read.delim(paste0(args[["input"]], ".tasks"), stringsAsFactors = FALSE)

n_out <- 7L + 3L * horizon

fit_task <- function(k) {
  tk <- tasks[k, ]
  i <- tk$series + 1L
  y <- y_flat[(indptr[i] + 1L):indptr[i + 1L]]
  out <- rep(NA_real_, n_out)
  out[1] <- 0
  res <- tryCatch({
    x <- ts(y, frequency = season_length)
    fit <- Arima(
      x,
      order = c(tk$p, tk$d, tk$q),
      seasonal = list(order = c(tk$P, tk$D, tk$Q), period = season_length),
      include.mean = as.logical(tk$mean),
      include.drift = as.logical(tk$drift),
      method = tk$method
    )
    fc <- forecast(fit, h = horizon, level = level)
    out[1] <- 1
    out[2] <- as.numeric(fit$loglik)
    out[3] <- as.numeric(fit$aic)
    out[4] <- if (is.null(fit$aicc)) NA_real_ else as.numeric(fit$aicc)
    out[5] <- if (is.null(fit$bic)) NA_real_ else as.numeric(fit$bic)
    out[6] <- as.numeric(fit$sigma2)
    out[7] <- length(fit$coef)
    out[8:(7 + horizon)] <- as.numeric(fc$mean)
    out[(8 + horizon):(7 + 2 * horizon)] <- as.numeric(fc$lower[, 1])
    out[(8 + 2 * horizon):(7 + 3 * horizon)] <- as.numeric(fc$upper[, 1])
    out
  }, error = function(e) out)
  res
}

idx <- seq_len(nrow(tasks))
results <- if (threads > 1L) mclapply(idx, fit_task, mc.cores = threads, mc.preschedule = FALSE) else lapply(idx, fit_task)

mat <- matrix(NA_real_, nrow = nrow(tasks), ncol = n_out)
for (k in idx) {
  r <- results[[k]]
  if (is.numeric(r) && length(r) == n_out) mat[k, ] <- r else mat[k, 1] <- 0
}
colnames(mat) <- c(
  "ok", "loglik", "aic", "aicc", "bic", "sigma2", "n_coef",
  paste0("mean_", seq_len(horizon)), paste0("lo_", seq_len(horizon)), paste0("hi_", seq_len(horizon))
)
out_df <- data.frame(task = tasks$task, mat, check.names = FALSE)
write.csv(out_df, paste0(args[["output"]], ".csv"), row.names = FALSE)
cat(sprintf("r_version=%s.%s\nforecast_version=%s\n", R.version$major, R.version$minor,
            as.character(packageVersion("forecast"))),
    file = paste0(args[["output"]], ".meta"))
