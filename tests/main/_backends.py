"""
Run a test on other dataframe libraries.

SURVEY_KIT_TEST_BACKEND picks them: one name (polars, pyarrow, duckdb or
pandas), a comma-separated list, or "all". The default is polars alone,
so a test that uses this runs as before unless you ask for more:

    SURVEY_KIT_TEST_BACKEND=all python tests/main/calculator.py

A test builds its data in polars, loops over backends(), converts its
inputs with to_backend(), and can check that results come back in the
same library with assert_backend().

Any of these tests can also run on other versions of a package, with uv,
without changing the environment. Each --with is one run, of one or more
packages (separated by spaces); --versions runs VERSIONS below:

    python tests/main/backends_match.py --with duckdb==1.4.1 --with "duckdb>=2"
    python tests/main/backends_match.py --with "duckdb>=2 pandas<3"
    python tests/main/backends_match.py --versions
"""

import argparse
import importlib.metadata
import os
import subprocess
import sys

import narwhals as nw
from packaging.requirements import Requirement

from survey_kit.utilities.dataframe import NarwhalsType

BACKENDS = ("polars", "pyarrow", "duckdb", "pandas")

#   What --versions runs: the versions that have behaved differently (DuckDB
#       1.x reads a dot in a name as table.column and a NaN as null)
VERSIONS = ("duckdb==1.4.1", "duckdb>=2")

#   Set for each of those runs: the versions it should have
_EXPECTED = "SURVEY_KIT_TEST_EXPECTED_VERSIONS"


def backends(default: str = "polars") -> list[str]:
    """
    The backends to run, from SURVEY_KIT_TEST_BACKEND, else default (a
    test that always covered another library can keep it in its default).
    With --with or --versions, runs the test on those versions instead, and
    exits.
    """
    _run_versions()
    value = (os.environ.get("SURVEY_KIT_TEST_BACKEND") or default).strip().lower()
    if value == "all":
        return list(BACKENDS)
    chosen = [b.strip() for b in value.split(",") if b.strip()]
    unknown = [b for b in chosen if b not in BACKENDS]
    if unknown:
        raise ValueError(f"SURVEY_KIT_TEST_BACKEND: unknown backend(s) {unknown}; use {BACKENDS} or all")
    return chosen


def _run_versions() -> None:
    """The test being run, once for each --with (or VERSIONS), then exit."""
    for spec in os.environ.get(_EXPECTED, "").split():
        #   In one of those runs: make sure it really has the version
        requirement = Requirement(spec)
        version = importlib.metadata.version(requirement.name)
        assert requirement.specifier.contains(version, prereleases=True), f"{spec}: got {version}"
        print(f"{requirement.name} {version}", flush=True)
    if os.environ.get(_EXPECTED):
        return

    parser = argparse.ArgumentParser(description="Run a test on other dataframe libraries and versions")
    parser.add_argument("--with", dest="versions", action="append", default=[], metavar="PACKAGES")
    parser.add_argument("--versions", dest="all_versions", action="store_true", help=f"run {VERSIONS}")
    args = parser.parse_args()
    runs = args.versions + (list(VERSIONS) if args.all_versions else [])
    if not runs:
        return

    results = {}
    for packages in runs:
        print(f"\n=== {packages}", flush=True)
        command = ["uv", "run", "--no-sync"]
        for spec in packages.split():
            command += ["--with", spec]
        #   Same environment and code otherwise: --with only adds on top
        results[packages] = subprocess.run(
            command + ["python", os.path.abspath(sys.argv[0])],
            env=os.environ | {_EXPECTED: packages},
            cwd=os.path.dirname(os.path.abspath(__file__)),
        ).returncode

    print("\n" + "\n".join(f"{'FAILED' if code else 'passed'}  {packages}" for packages, code in results.items()))
    sys.exit(any(results.values()))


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
