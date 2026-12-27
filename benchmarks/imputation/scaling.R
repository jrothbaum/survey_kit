#   One completed file with mice, for scaling.py: Rscript scaling.R <csv> <method> <seed>
suppressMessages(library(mice))
a <- commandArgs(TRUE)
d <- read.csv(a[1])
for (v in intersect(c("sex", "region", "worked", "insured", "occ"), names(d))) d[[v]] <- factor(d[[v]])
amounts <- c("hours", "earnings")
imputed <- c("worked", amounts, "insured")

#   The same skip pattern as survey_kit's: work first, then amounts for workers
d[!is.na(d$worked) & d$worked == "0", amounts] <- 0
predictors <- make.predictorMatrix(d)
predictors[, "id"] <- 0
predictors["worked", amounts] <- 0
predictors[amounts, "worked"] <- 0
post <- make.post(d)
post[amounts] <- "imp[[j]][data$worked[where[, j]] == '0', i] <- 0"

#   mice's rf and cart ignore exclude=, so leave the 0s out for them: fit
#   amounts to workers, and only give their values
workers_only <- function(f) function(y, ry, x, wy = NULL, exclude = NULL, ...) {
  if (is.null(wy)) wy <- !ry
  f(y, ry & !(y %in% exclude), x, wy = wy, ...)
}
mice.impute.rf_workers <- workers_only(mice.impute.rf)
mice.impute.cart_workers <- workers_only(mice.impute.cart)

method <- make.method(d)
if (a[2] != "default") {
  method[imputed] <- a[2]
  method[amounts] <- paste0(a[2], "_workers")
}
imp <- mice(
  d,
  m = 1, maxit = 3, seed = as.integer(a[3]), method = method, predictorMatrix = predictors,
  blots = list(hours = list(exclude = 0), earnings = list(exclude = 0)), post = post,
  visitSequence = imputed, printFlag = FALSE
)
done <- complete(imp)
stopifnot(sum(is.na(done[imputed])) == 0)
stopifnot(all(done$earnings[is.na(d$earnings) & done$worked == "1"] != 0))
