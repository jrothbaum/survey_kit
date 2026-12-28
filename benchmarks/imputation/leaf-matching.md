# Matching on Shared Leaves

**Status:** tried and not adopted, December 2026. `error=ErrorDraw.leaf` still works as it did before for random
forests. It's now an error for boosted trees (LightGBM, XGBoost, CatBoost and scikit-learn's gradient boosting), because
of the results below. This is what we tried, what we found, and where to start if we pick it up again.

## In short

- Choosing the donors who share the **most** leaves was much better than `pmm` on CPS earnings.
- It isn't safe for boosted trees (LightGBM, XGBoost, CatBoost). On simulated data with many weak predictors, it lost
  about half of each main relationship.
- An exact search is too slow for large files: 35 seconds for 400,000 people, compared with 2 for `pmm`.
- Looking only at donors with the closest **predictions** fixed both problems in quick tests. It was never run in SRMI
  or on the CPS.
- `pmm` with `match_on=[None, "log1p(y)"]` already gets most of the CPS improvement.

## The idea

A tree model sorts people into leaves. Two people in the same leaf in most of the trees are alike in the ways that
predict the variable, so one could be a donor for the other. `pmm` only compares predictions, and two people can have the
same prediction for different reasons: low pay all year, or high pay for half of it.

| Version | The donor is |
|---|---|
| Current `leaf` | Anyone who shares a leaf. Sharing more makes it more likely, as in `mice`'s `rf` |
| Most shared | One of the 10 who share the most leaves |
| Closest, then most shared | One of the 10 who share the most leaves, out of the 100 with the closest predictions |

The problem with the current version is that far more donors share a few leaves than share many, so the donor is
usually someone who shares few. That matters most in boosted trees, where one leaf can hold thousands of people.

## Results on the CPS

20 samples of 5,000 people from the 2025 file, with 30% of earnings missing at random given the predictors
(`--design complex_real --mechanisms mar_linear`). Coverage should be 95%. Bias is a percentage of the true coefficient.

| Model | Matching | Coverage, log earnings regression | Coverage, interactions regression | Bias, log weeks | Bias, degree x professional | Seconds |
|---|---|---|---|---|---|---|
| LightGBM | `pmm` | 80% | 89% | -21% | -57% | 35 |
| LightGBM | `pmm`, earnings and log earnings | 97% | 97% | -4% | -23% | 57 |
| LightGBM | Most shared | 96% | 97% | -8% | -10% | 21 |
| LightGBM | Most shared, earnings and log earnings | 97% | 97% | -1% | -7% | 27 |
| LightGBM | Most shared, 20 trees | 95% | 97% | -11% | -12% | 21 |
| LightGBM | Most shared, 10 trees | 97% | 98% | -13% | -16% | 18 |
| Random forest | `pmm` | 78% | 90% | -23% | -50% | 32 |
| Random forest | Current `leaf` | 84% | 96% | -15% | -34% | 25 |
| Random forest | Most shared | 97% | 96% | -9% | -13% | 35 |
| XGBoost | `pmm` | 80% | 92% | -22% | -51% | 57 |
| XGBoost | Current `leaf` | **53%** | **72%** | -24% | -54% | 47 |
| XGBoost | Most shared | 86% | 91% | -16% | -30% | 46 |

- LightGBM's intervals were about 1.5% narrower with the most shared leaves than with `pmm`, so its better coverage
  comes from less bias.
- The most shared leaves were worse than `pmm` for LightGBM's hourly wages: the 90th percentile was 2.3% too low,
  compared with 0.4% too high.
- **The current `leaf` did badly with XGBoost.** Coverage over all estimates was 83%, compared with 95% for `pmm`.

In simulated data with 8,000 donors, the current `leaf` lost most of the main relationships with every boosted model. Each
number is the bias from one sample, first with two strong predictors and then with 30 weak ones:

| Model | Current `leaf` | `pmm` |
|---|---|---|
| XGBoost | -88%, -94% | 4%, -15% |
| CatBoost | -79%, -92% | 2%, -3% |
| scikit-learn's gradient boosting | -90%, -92% | 0%, -14% |
| Random forest | -17%, -56% | 0%, -24% |
| Extra trees | -4%, -45% | 8%, -30% |

## Why it isn't safe for boosted trees

The simulated data had 30 predictors that each matter a little and a skewed amount like earnings. One sample per row, so
only large differences mean anything. Each model used SRMI's default settings, except that LightGBM had 100 trees
and no folds.

| Model | Donors | Matching | Bias, average amount | Bias, main relationships | Donors' predictions compared with recipients' |
|---|---|---|---|---|---|
| LightGBM | 25,000 | `pmm` | -8% | -14% | 0% |
| LightGBM | 25,000 | Most shared | **-50%** | **-52%** | **-46%** |
| LightGBM | 25,000 | Closest, then most shared | -10% | -15% | 0% |
| XGBoost | 10,000 | `pmm` | -2% | -13% | 0% |
| XGBoost | 10,000 | Most shared | **-21%** | **-49%** | **-17%** |
| XGBoost | 10,000 | Closest, then most shared | 3% | -11% | 0% |
| CatBoost | 10,000 | `pmm` | -1% | -11% | 0% |
| CatBoost | 10,000 | Most shared | **-22%** | **-41%** | **-18%** |
| CatBoost | 10,000 | Closest, then most shared | 0% | -15% | 0% |
| Random forest | 10,000 | `pmm` | 0% | -29% | 0% |
| Random forest | 10,000 | Most shared | -1% | -32% | 1% |
| Random forest | 10,000 | Closest, then most shared | -1% | -28% | 0% |

**Our explanation, not tested directly:** in boosting, each tree is a small correction, and most of them put nearly
everyone in one big leaf. A typical earner can share most of a high earner's leaves and miss the few that make them a
high earner. Counting treats every leaf the same. The prediction doesn't, because it adds up what each leaf is worth.

In a random forest, each tree is a whole prediction with small leaves, so sharing one says a lot. The most shared leaves
did about as well as `pmm` here, and better on the CPS. With a few strong predictors, looking at the closest predictions
first made random forest worse (-13% instead of -3%), so it should only be for boosted trees.

## Speed

Seconds for one variable and one iteration in SRMI, with 30 predictors, about 30% missing and 16 CPUs:

| People | `pmm` | Most shared | Most shared, 20 trees |
|---|---|---|---|
| 2,000 | 0.2 | 0.1 | 0.1 |
| 5,000 | 0.3 | 0.2 | 0.1 |
| 20,000 | 0.4 | 0.4 | 0.2 |
| 100,000 | 0.8 | 2.4 | 0.8 |
| 400,000 | 2 | 35 | 7 |
| 1,200,000 | 5 | 489 | not run |

It's faster for small files because it fits one model, not 3 to 5 fold models. The search takes over as files grow.

What we tried for the search:

| Approach | What happened |
|---|---|
| Compare with every donor | 1.4 ms per person with 100,000 donors |
| A list of donors for each leaf | Fast for random forests (about 0.05 ms), where leaves are small. For boosted trees the lists hold nearly everyone |
| Sort donors into blocks, and skip blocks that can't have a close enough donor | 0.1 ms with a few strong predictors. With 30 weak ones, few blocks can be skipped, and it took 1.3 ms |
| Split donors at random into parts | Limits the time and memory, but the matches get worse |
| A sampled or smaller number of trees | Sampling is no better than fitting fewer trees |
| Cells from the first few trees, dropping back when they run out of donors | About as slow as counting 20 trees, and worse for interactions |
| Sort donors by leaves in 2 to 4 random tree orders, and compare with the 64 closest in each | 0.02 to 0.04 ms, and nearly the same donors |
| Compare only with the 100 closest predictions | 0.006 ms, whatever the number of donors |

Test speed on data with many weak predictors. We first used data with three strong ones, and it made the search look more
than 10 times faster than it was.

## If we pick this up again

Start with **closest predictions, then most shared leaves** for boosted trees, and the most shared leaves alone for
random forests:

1. Sort the donors by their prediction.
2. For each person, take the 100 closest, or the closest 2% in a small sample. If more are tied than fit, choose among
   them at random.
3. Count the trees where each of the 100 is in the same leaf as the person.
4. Draw one of the 10 with the highest counts, breaking ties at random.

With `match_on=`, use the distance on all of the predictions, and add up each model's share of trees that match.

Still to find out:

- **Does it keep the CPS improvement?** It was only tried on simulated data, outside SRMI, one sample at a time.
- **Does it need fold models?** `pmm` uses them because a model fits the people it has seen too well. If this needs them
  too, it will be slower than `pmm`, not faster.
- **Does it hold up on other data?** We kept changing the method after looking at the same CPS design and the same
  simulated data. Judge it on something new: other CPS years, `mar_complex`, `mnar_self`, and published test functions.
  Decide what counts as success first.
- **Is it as fast as `pmm`** or close, from 2,000 to over 1 million people? That was the requirement for making it the
  default.
