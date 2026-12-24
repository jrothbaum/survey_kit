#   One mice() run for the benchmark (called by mice_models.py):
#       Rscript mice_impute.R settings.json
#
#   default  mice(data): every setting mice's own, with the category codes
#            declared as factors
#   rf       the same, with mice's random forests for every target
#   expert   the skip pattern by hand: work status first (logreg, from the
#            covariates), then each target by PMM fit to workers only
#            and set to 0 for everyone else (post), with the same formula as
#            the survey_kit pmm model
suppressPackageStartupMessages({
  library(mice)
  library(arrow)
})

#   PMM among workers. mice.impute.pmm(exclude = 0) does that too, but it
#       stops when a category (e.g. "no occupation") has no workers: mice
#       drops redundant predictors before it excludes anyone
mice.impute.workers <- function(y, ry, x, wy = NULL, ...) {
  if (is.null(wy)) wy <- !ry
  active <- !ry | y != 0
  y <- y[active]
  ry <- ry[active]
  wy <- wy[active]
  x <- x[active, , drop = FALSE]
  x <- x[, mice:::remove.lindep(x, y, ry), drop = FALSE]
  mice::mice.impute.pmm(y, ry, x, wy = wy)
}

s <- jsonlite::fromJSON(commandArgs(trailingOnly = TRUE)[1])
d <- as.data.frame(read_parquet(s$data))
for (v in s$factors) d[[v]] <- factor(d[[v]])
targets <- s$targets
run <- function(...) complete(mice(..., m = s$m, seed = s$seed, printFlag = FALSE), "long")
started <- Sys.time()

if (s$variant %in% c("default", "rf")) {
  d <- d[c(s$covariates, targets)]
  arguments <- list(d, maxit = s$maxit)
  if (s$variant == "rf") arguments$method <- ifelse(names(d) %in% targets, "rf", "")
  imputed <- do.call(run, arguments)
} else {
  d <- d[c(s$covariates, "worked", targets)]
  #   Known from another answer: a non-worker's missing amounts are 0
  no <- !is.na(d$worked) & !d$worked
  for (v in targets) d[[v]][no] <- 0
  d$worked <- factor(as.integer(d$worked), levels = 0:1)
  formulas <- c(
    list(worked = as.formula(paste("worked ~", s$formula))),
    sapply(targets, function(v) {
      as.formula(paste(v, "~", s$formula, "+", paste(setdiff(targets, v), collapse = " + ")))
    }, simplify = FALSE)
  )
  setup <- mice(d, formulas = formulas, maxit = 0, printFlag = FALSE)
  method <- setup$method
  method[] <- ""
  method["worked"] <- "logreg"
  method[targets] <- "workers"
  post <- setup$post
  post[targets] <- "imp[[j]][data$worked[where[, j]] == \"0\", i] <- 0"
  imputed <- run(
    d, formulas = formulas, method = method, post = post,
    visitSequence = c("worked", targets), maxit = s$maxit
  )
}

cat("SECONDS", as.numeric(Sys.time() - started, units = "secs"), "\n")

write_parquet(imputed[c(".imp", ".id", targets)], s$out, compression = "uncompressed")
