"""
Run a test on other dataframe libraries.

SURVEY_KIT_TEST_BACKEND picks them: one name (polars, pyarrow, duckdb or
pandas), a comma-separated list, or "all". The default is polars alone,
so a test that uses this runs as before unless you ask for more:

    SURVEY_KIT_TEST_BACKEND=all python tests/main/calculator.py

A test builds its data in polars, loops over backends(), converts its
inputs with to_backend(), and can check that results come back in the
same library with assert_backend().
"""

import os

import narwhals as nw

from survey_kit.utilities.dataframe import NarwhalsType

BACKENDS = ("polars", "pyarrow", "duckdb", "pandas")


def backends(default: str = "polars") -> list[str]:
    """
    The backends to run, from SURVEY_KIT_TEST_BACKEND, else default (a
    test that always covered another library can keep it in its default).
    """
    value = (os.environ.get("SURVEY_KIT_TEST_BACKEND") or default).strip().lower()
    if value == "all":
        return list(BACKENDS)
    chosen = [b.strip() for b in value.split(",") if b.strip()]
    unknown = [b for b in chosen if b not in BACKENDS]
    if unknown:
        raise ValueError(f"SURVEY_KIT_TEST_BACKEND: unknown backend(s) {unknown}; use {BACKENDS} or all")
    return chosen


def to_backend(df, backend: str):
    """A polars DataFrame or LazyFrame as native data of backend."""
    df = nw.from_native(df).lazy().collect()
    if backend == "polars":
        return df.to_native()
    if backend == "pyarrow":
        return df.to_arrow()
    if backend == "pandas":
        return df.to_pandas()
    if backend == "duckdb":
        return nw.from_native(df.to_arrow()).lazy(backend="duckdb").to_native()
    raise ValueError(f"unknown backend {backend}")


def backend_of(df) -> str:
    return NarwhalsType(df).backend


def assert_backend(df, backend: str, what: str = "result") -> None:
    """df is native data of backend (duckdb results may come back as pyarrow)."""
    found = backend_of(df)
    allowed = {backend, "pyarrow"} if backend == "duckdb" else {backend}
    assert found in allowed, f"{what}: expected {backend} data, got {found}"
