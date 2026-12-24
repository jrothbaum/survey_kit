library(mice)

d <- read.csv("survey.csv")
for (v in c("sex", "region", "worked", "insured")) d[[v]] <- factor(d[[v]])
amounts <- c("hours", "earnings")

#   Someone who said they didn't work has no hours or earnings
no <- !is.na(d$worked) & d$worked == "0"
d[no, amounts] <- 0

#   Hours and earnings can't predict worked: they give it away
predictors <- make.predictorMatrix(d)
predictors[, "id"] <- 0
predictors["id", ] <- 0
predictors["worked", amounts] <- 0
predictors[amounts, "worked"] <- 0

#   Match workers only to workers (donors can't have a 0)
blots <- list(hours = list(exclude = 0), earnings = list(exclude = 0))

#   People imputed as not working get 0
post <- make.post(d)
post[amounts] <- "imp[[j]][data$worked[where[, j]] == '0', i] <- 0"

imp <- mice(
  d,
  m = 5, maxit = 10, seed = 1234,
  predictorMatrix = predictors,
  blots = blots,
  post = post,
  visitSequence = c("worked", "hours", "earnings", "insured"),
  printFlag = FALSE
)

completed <- complete(imp, "all")
summary(pool(with(imp, lm(log(earnings) ~ age + sex + education, subset = earnings > 0))))
