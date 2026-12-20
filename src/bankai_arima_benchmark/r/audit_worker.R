#!/usr/bin/env Rscript
# Differencing and order audit with the canonical R implementation.
# For each series: ndiffs(x), nsdiffs(x) and the order chosen by
# auto.arima(stepwise = TRUE, approximation = FALSE).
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
m <- as.integer(args[["season-length"]])
threads <- as.integer(args[["threads"]])
suppressPackageStartupMessages({
  library(forecast)
  library(parallel)
})
indptr_path <- paste0(args[["input"]], ".indptr")
indptr <- readBin(indptr_path, what = "integer", n = file.info(indptr_path)$size / 4, size = 4, endian = "little")
n_series <- length(indptr) - 1L
y_flat <- readBin(paste0(args[["input"]], ".y"), what = "double", n = indptr[n_series + 1L], size = 8, endian = "little")

one <- function(i) {
  x <- ts(y_flat[(indptr[i] + 1L):indptr[i + 1L]], frequency = m)
  out <- c(series = i - 1L, ndiffs = NA, nsdiffs = NA, p = NA, d = NA, q = NA, P = NA, D = NA, Q = NA,
           constant = NA, aicc = NA, loglik = NA)
  out["ndiffs"] <- tryCatch(ndiffs(x), error = function(e) NA)
  out["nsdiffs"] <- if (m > 1) tryCatch(nsdiffs(x), error = function(e) NA) else 0
  fit <- tryCatch(auto.arima(x, stepwise = TRUE, approximation = FALSE), error = function(e) NULL)
  if (!is.null(fit)) {
    ord <- arimaorder(fit)
    out[c("p", "d", "q")] <- ord[1:3]
    out[c("P", "D", "Q")] <- if (length(ord) >= 6) ord[4:6] else c(0, 0, 0)
    out["constant"] <- as.numeric(any(names(fit$coef) %in% c("drift", "intercept", "mean")))
    out["aicc"] <- fit$aicc
    out["loglik"] <- fit$loglik
  }
  out
}
idx <- seq_len(n_series)
res <- if (threads > 1L) mclapply(idx, one, mc.cores = threads) else lapply(idx, one)
write.csv(as.data.frame(do.call(rbind, res)), paste0(args[["output"]], ".csv"), row.names = FALSE)
cat(sprintf("r_version=%s.%s\nforecast_version=%s\n", R.version$major, R.version$minor,
            as.character(packageVersion("forecast"))), file = paste0(args[["output"]], ".meta"))
