# A Small Test Against `mice`

This is a toy example. It takes one survey, hides some answers that we know, imputes them with
survey_kit and with R's `mice`, and checks how close each gets.

In short:

- **Averages, overall and for groups:** survey_kit was closer to the truth.
- **Relationships between variables:** both made them too weak. survey_kit was closer in the regressions for
  earnings, and `mice` in the one for hours. With a more detailed formula, `mice` was also closer in the one for
  full-year, full-time work.
- **Speed:** survey_kit was about 8 times as fast with 50,000 people, and 20 times with 500,000. With a small file and
  few predictors, `mice` is faster.
- **Memory:** `mice` used less with 50,000 people or fewer, and survey_kit used less with 500,000.

## The test

1. Take people in the CPS ASEC who reported their weeks worked, hours and earnings. Treat them as the whole
   population, so that the true answers are known.
2. Draw a sample. Hide earnings for 30% of people, and weeks and hours for about half of those and a few others.
   The people hidden are like the ones who skip the question in the real survey.
3. Impute the sample with each package, with 5 completed files and 5 iterations.
4. Compare the estimates to the truth.
5. Do it again with new samples.

Whether an answer was hidden depended only on the predictors.

Both packages got the same samples, the same predictors, and the same skip pattern: whether someone worked is imputed
first, and only workers get weeks, hours and earnings. survey_kit used its default model, LightGBM. `mice` used its
defaults, a logit for work and predictive mean matching for amounts, with each predictor listed once.

The tables show two things:

- **Error** is how far the average estimate is from the truth, relative to how much estimates vary from sample to
  sample. Lower is better. At 1, the error is as large as the usual difference between one sample and the next.
- **Coverage** is how often the 95% confidence interval includes the truth. It should be about 95%.

## Results with 50,000 people

This uses 20 samples from the 2021 to 2025 surveys.

| | Error: survey_kit | Error: `mice` | Coverage: survey_kit | Coverage: `mice` |
|---|---|---|---|---|
| Averages for everyone | **1.32** | 2.05 | **87%** | 84% |
| Averages by age, education, etc. | **0.98** | 1.16 | **90%** | 88% |
| Averages by weeks and hours worked | **1.35** | 3.05 | **82%** | 78% |
| Regression: full-year, full-time work | **1.32** | 1.69 | **88%** | 74% |
| Regression: earnings | **1.68** | 3.55 | **68%** | 57% |
| Regression: earnings, with interactions | **1.51** | 4.14 | **76%** | 33% |
| Regression: hours | 1.26 | **0.71** | 84% | **88%** |

**Neither one reaches 95%.** With 50,000 people, confidence intervals are narrow, so even a small error puts the
truth outside them.

**Both make relationships too weak.** For example, professionals earn more if they have a degree. The extra
amount was 42% too small with survey_kit, and 69% too small with `mice`.

### When the interactions are stronger

This adds large interactions to the same people's earnings, such as a degree that pays off more with age, but only in some jobs:

| | survey_kit | `mice` |
|---|---|---|
| Typical error in average earnings, for groups such as age by education | **4.2%** | 10.0% |
| Extra earnings for professionals with a degree | **13% too small** | 37% too small |

With the real earnings, the first row was much closer: 1.9% and 2.4%.

## Results with a more detailed formula

The `mice` model above only lists the predictors. This gives it a more detailed formula, adding a curve for age and a
different effect of education for men and women. survey_kit's model is the same as before.

### 50,000 people

These are the same 20 samples as above:

| | Error: survey_kit | Error: `mice` | Coverage: survey_kit | Coverage: `mice` |
|---|---|---|---|---|
| Averages for everyone | **1.32** | 1.78 | **87%** | 84% |
| Averages by age, education, etc. | **0.98** | 1.18 | **90%** | 89% |
| Averages by weeks and hours worked | **1.35** | 2.27 | **82%** | 79% |
| Regression: full-year, full-time work | 1.32 | **1.16** | **88%** | 86% |
| Regression: earnings | **1.68** | 2.90 | **68%** | 57% |
| Regression: earnings, with interactions | **1.51** | 3.15 | **76%** | 39% |
| Regression: hours | 1.26 | **0.32** | 84% | **95%** |

The detailed formula lowered the error of `mice` in all four regressions, and it is now lower than survey_kit's in two of
them. The formula doesn't have the interaction between having a degree and being a professional. The extra earnings for
professionals with a degree were 75% too small with `mice`, and 42% too small with survey_kit.

With the stronger interactions, they were 41% too small with `mice` and 13% too small with survey_kit. The typical error in
average earnings for groups was 10.4% and 4.2%.

### 5,000 people

This uses 150 samples from the 2025 survey. A third of the samples used the same pattern of missing answers as above, a
third hid answers completely at random, and a third used a more complicated pattern:

| | Error: survey_kit | Error: `mice` | Coverage: survey_kit | Coverage: `mice` |
|---|---|---|---|---|
| Averages for everyone | **0.32** | 0.53 | 98% | **95%** |
| Averages by age, education, etc. | **0.45** | 0.51 | 95% | 94% |
| Averages by weeks and hours worked | **0.67** | 0.81 | **95%** | 93% |
| Regression: full-year, full-time work | 0.40 | **0.28** | 96% | 97% |
| Regression: earnings | **0.99** | 1.11 | **85%** | 80% |
| Regression: hours | 0.39 | **0.14** | 96% | 96% |

The two are closer here, and `mice` has the lower error in the same two regressions.

## Speed and memory

This is the time and the most memory used for one imputation with 5 completed files and 5 iterations, on a computer with 16 CPUs that wasn't
doing anything else. `mice` used the detailed formula:

| People | Time: survey_kit | Time: `mice` | Memory: survey_kit | Memory: `mice` |
|---|---|---|---|---|
| 5,000 | **13 seconds** | 24 seconds | 1.4 GB | **0.3 GB** |
| 50,000 | **21 seconds** | 2 minutes 40 seconds | 1.7 GB | **1.0 GB** |
| 250,000 | **44 seconds** | 12 minutes 23 seconds | **3.0 GB** | 3.2 GB |
| 500,000 | **1 minute 17 seconds** | 25 minutes 44 seconds | **4.3 GB** | 6.6 GB |

The first two rows are the average of two runs, and the last two are one run each. The samples are from the 2021 to 2025
surveys. Those have about 266,000 people, so the sample of 500,000 repeats some of them. Memory is the total for all of
the processes that each package starts. In the last two rows, `mice` ran without the two terms for age. With 50,000
people, they added about 6 seconds.

survey_kit uses all of the CPUs by default, and `mice()` uses one. When we split `mice` across 5 processes, one for each
completed file, 5,000 people took 5 seconds. We didn't try that with more people.

The number of predictors matters too. These models had state and detailed occupation in them, which is slow for a
regression. In the [example with 4 predictors](../../docs/user-guide/srmi/coming-from-mice.md), `mice` took about 4 seconds and survey_kit about
25, though that had 10 iterations.

## What the test covers

- One survey, three variables, and a few patterns of missing answers.
- Simple random samples, without weights or the survey design.
- Dropping everyone with a missing answer had a lower error than either package in the earnings and hours regressions,
  and a much higher one for the averages for everyone.

The code is in `benchmarks/imputation` in the repository.
