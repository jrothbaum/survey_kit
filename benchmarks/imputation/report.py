"""
Score an imputation evaluation run (run.py) against the population truth.

    uv run python benchmarks/imputation/report.py --label pilot

Prints, per mechanism x method:
    - the complete-data CONTROL first: if it misses nominal coverage, the
      variance estimator (bootstrap / HC3 at this n) is off, and every
      other coverage number inherits that
    - coverage, |standardized bias| and SE ratio, averaged over the
      estimands in each family:
          marginal       overall statistics
          shares         share in each category (categories design)
          by_covariate   by model covariates (educ / female / agegrp / lfstat)
          by_target      by an imputed target (work design: weeks group;
                         categories: education and occupation)
          reg_*/lpm_*    regression coefficients
      Estimands on variables held out of the imputation models aren't
      scored (the design's REPORT says which): they'd measure that
      omission for every model alike, not differences between models.
    - a few headline estimands individually

Writes <out>/scores.parquet (one row per method x mechanism x estimand)
for anything deeper.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))

from population import DIR_OUTPUT  # noqa: E402
from run import _STUDY_KEY_DEFAULTS, DESIGNS  # noqa: E402

from survey_kit.imputation.evaluation import score, summarize_scores  # noqa: E402


def any_set(columns: list[str], present: list[str]) -> pl.Expr:
    columns = [c for c in columns if c in present]
    if not columns:
        return pl.lit(False)
    return pl.any_horizontal([pl.col(c).is_not_null() for c in columns]).fill_null(False)


def family(config: dict, present: list[str]) -> pl.Expr:
    return (
        pl.when(pl.col("analysis") != "stats")
        .then(pl.col("analysis"))
        .when(any_set(config.get("by_targets", []), present))
        .then(pl.lit("by_target"))
        .when(any_set(config["by_covariates"], present))
        .then(pl.lit("by_covariate"))
        .when(pl.col("Variable").str.contains(config["shares"]) if "shares" in config else pl.lit(False))
        .then(pl.lit("shares"))
        .otherwise(pl.lit("marginal"))
        .alias("family")
    )


def wide(df: pl.DataFrame, value: str, families: list[str]) -> pl.DataFrame:
    return (
        df.pivot(on="family", index=["mechanism", "method"], values=value)
        .select(["mechanism", "method"] + [f for f in families if f in df["family"].unique()])
        .sort("mechanism", "method")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--label", required=True)
    parser.add_argument("--ci-level", type=float, default=0.95)
    args = parser.parse_args()

    dir_study = DIR_OUTPUT / "runs" / args.label
    study = {**_STUDY_KEY_DEFAULTS, **json.loads((dir_study / "config.json").read_text())}
    config = importlib.import_module(DESIGNS[study["design"]]).REPORT
    by_columns = config["by_covariates"] + config.get("by_targets", []) + config["held_out_by"]
    df_truth = pl.read_parquet(dir_study / "truth.parquet")
    df_results = pl.concat(
        [pl.read_parquet(p) for p in sorted((dir_study / "results").glob("*.parquet"))],
        how="diagonal_relaxed",
    )

    #   Not scored: estimands involving held-out variables (see module
    #       docstring)
    def held_out(df: pl.DataFrame) -> pl.Expr:
        return any_set(config["held_out_by"], df.columns) | pl.col("analysis").is_in(
            config["held_out_analyses"]
        )

    df_truth = df_truth.filter(~held_out(df_truth))
    df_results = df_results.filter(~held_out(df_results))

    scores = score(
        df_results,
        df_truth,
        group_by=["mechanism", "method"],
        ci_level=args.ci_level,
        missing_truth="drop",
    )
    scores = scores.with_columns(family(config, scores.columns))
    scores.write_parquet(dir_study / "scores.parquet")

    leading = ["marginal", "shares", "by_covariate", "by_target"]
    families = leading + sorted(f for f in scores["family"].unique() if f not in leading)
    summary = summarize_scores(scores, group_by=["mechanism", "method", "family"])

    pl.Config.set_tbl_rows(200)
    pl.Config.set_tbl_cols(30)
    pl.Config.set_tbl_width_chars(250)
    pl.Config.set_float_precision(3)
    pl.Config.set_tbl_hide_dataframe_shape(True)

    n_reps = df_results["rep"].n_unique()
    print(
        f"\n{args.label}: design {study['design']}, sampling {study['sampling']}, "
        f"n {study['n']}, missing rate {study['rate']}"
    )
    print(f"{n_reps} replications, {df_results.height:,} result rows")
    print(f"coverage Monte Carlo SE at 95%: {(0.95 * 0.05 / n_reps) ** 0.5:.3f}\n")

    print("CONTROL - complete data (no missingness). Should be ~nominal coverage, SE ratio ~1:")
    control = summary.filter(pl.col("method") == "complete_data")
    print(
        control.select(
            "family", "n_estimands", "mean_coverage", "min_coverage", "median_se_ratio", "mean_abs_std_bias"
        )
    )

    for title, value in [
        ("Mean coverage", "mean_coverage"),
        ("Mean |standardized bias| (bias / Monte Carlo SD)", "mean_abs_std_bias"),
        ("Median SE ratio (reported SE / Monte Carlo SD)", "median_se_ratio"),
    ]:
        print(f"\n{title}:")
        print(wide(summary.filter(pl.col("method") != "complete_data"), value, families))

    print("\nHeadline estimands - relative bias (absolute bias where truth is 0) / coverage:")
    rows = []
    for analysis, variable, statistic, name in config["headlines"]:
        cond = (
            (pl.col("analysis") == analysis)
            & (pl.col("Variable") == variable)
            & (pl.col("Statistic") == statistic)
        )
        for c in by_columns:
            if c in scores.columns:
                cond = cond & pl.col(c).is_null()
        rows.append(scores.filter(cond).with_columns(pl.lit(name).alias("estimand")))
    headlines = pl.concat(rows)
    print(
        headlines.with_columns(
            pl.format(
                "{} / {}",
                pl.coalesce("relative_bias", "bias").round(3),
                pl.col("coverage").round(2),
            ).alias("cell")
        )
        .pivot(on="estimand", index=["mechanism", "method"], values="cell")
        .sort("mechanism", "method")
    )

    print("\nSeconds per cell:")
    print(
        df_results.unique(["rep", "mechanism", "method"])
        .group_by("method")
        .agg(pl.col("seconds").mean().alias("mean_seconds"), pl.len().alias("cells"))
        .sort("mean_seconds")
    )
    print(f"\nwrote {dir_study / 'scores.parquet'}")


if __name__ == "__main__":
    main()
