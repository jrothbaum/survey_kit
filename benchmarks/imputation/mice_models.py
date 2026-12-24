"""
R's mice as models for the work design (scenarios_work.py), run on the same
samples and missing rows as survey_kit's and scored by the same analyses.
mice_impute.R has the setups.

Needs Rscript with mice, ranger, arrow and jsonlite installed.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import polars as pl

R_SCRIPT = Path(__file__).resolve().with_name("mice_impute.R")


def mice_model(
    variant: str, targets: list[str], covariates: list[str], factors: list[str], formula: str
) -> Callable[..., list[pl.DataFrame]]:
    """(df with the targets missing, m, maxit, seed) -> the completed datasets."""

    def impute(df: pl.DataFrame, m: int, maxit: int, seed: int) -> list[pl.DataFrame]:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            df.write_parquet(path / "data.parquet", compression="uncompressed")
            settings = dict(
                variant=variant, data=str(path / "data.parquet"), out=str(path / "out.parquet"), m=m, maxit=maxit,
                seed=seed, targets=targets, covariates=covariates, factors=factors, formula=formula,
            )  # fmt: skip
            (path / "settings.json").write_text(json.dumps(settings, default=int))
            done = subprocess.run(
                ["Rscript", str(R_SCRIPT), str(path / "settings.json")], capture_output=True, text=True
            )
            if done.returncode:
                raise RuntimeError(f"mice {variant} failed:\n{done.stderr[-3000:]}")
            #   mice() itself, without starting R and reading the data
            impute.seconds = float(done.stdout.split("SECONDS")[1].split()[0])
            out = pl.read_parquet(path / "out.parquet").sort(".imp", ".id")
        #   (complete()'s rows are in the data's order)
        rest = df.drop(targets)
        return [rest.hstack(d.select(targets)) for d in out.partition_by(".imp", maintain_order=True)]

    return impute
