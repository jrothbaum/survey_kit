"""
Compare benchmark timings between two versions of survey_kit.

    #   A git ref against the working tree (the usual check on a change)
    uv run python benchmarks/compare.py master

    #   Two git refs
    uv run python benchmarks/compare.py v0.2.1 master

    #   A PyPI release (installed with uv run --with) against the working tree
    uv run python benchmarks/compare.py pypi:0.2.2

    #   Pass options through to run.py
    uv run python benchmarks/compare.py master --size small --only calibration

    #   Re-print a comparison from saved results
    uv run python benchmarks/compare.py --json before.json after.json

Each git ref is checked out into a temporary worktree under
.scratch/benchmarks/, and this tree's benchmarks/run.py is run against
it (through PYTHONPATH), so both sides run the same scenarios. A
pypi:VERSION side runs run.py with `uv run --no-project --with
survey-kit==VERSION`, so the released package is what's imported. Results
are kept as .scratch/benchmarks/<label>.json. Versions run one after
the other, never at the same time, so they don't compete for the CPU.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIR_OUT = ROOT / ".scratch" / "benchmarks"


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _pins(packages: set[str]) -> list[str]:
    """name==version, in this environment, for each of packages installed
    from an index here (not from a local path)."""
    pins = []
    for dist in importlib.metadata.distributions():
        name = dist.metadata["Name"]
        if _normalize(name) not in packages:
            continue
        direct_url = dist.read_text("direct_url.json") or ""
        if '"file://' in direct_url:
            continue
        pins.append(f"{name}=={dist.version}")
    return sorted(set(pins))


def run_release(version: str, run_args: list[str]) -> dict:
    """Run run.py against survey-kit==version from PyPI; return its results."""
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    label = f"pypi-{version}"
    out = DIR_OUT / f"{label}.json"
    print(f"\n=== {label}", file=sys.stderr)
    #   --isolated, without PYTHONPATH and run from outside the project:
    #   otherwise uv layers the project's .venv underneath, and its
    #   editable install puts this checkout's src/ on the path.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}
    #   Match this environment: pin every package the release's
    #   environment shares with this one to this one's version, so the
    #   comparison measures survey_kit's changes, not numpy's/scipy's/
    #   polars'. (uv run --with ignores UV_CONSTRAINT, so the pins go in
    #   as requirements - which needs the release's package list first.)
    base = ["uv", "run", "-q", "--isolated", "--no-project",
            "--with", f"survey-kit=={version}"]
    list_packages = (
        "import importlib.metadata as m; "
        "print('\\n'.join(sorted({d.metadata['Name'].lower() for d in m.distributions()})))"
    )
    with tempfile.TemporaryDirectory() as cwd:
        release_packages = set(subprocess.run(
            [*base, "python", "-c", list_packages],
            env=env, cwd=cwd, check=True, capture_output=True, text=True,
        ).stdout.split())
        pins = _pins({_normalize(n) for n in release_packages} - {"survey-kit"})
        file_pins = Path(cwd) / "pins.txt"
        file_pins.write_text("\n".join(pins) + "\n")
        print(f"    pinned {len(pins)} shared packages to this environment's versions",
              file=sys.stderr)
        subprocess.run(
            [*base, "--with-requirements", str(file_pins),
             "python", str(ROOT / "benchmarks" / "run.py"), "--out", str(out), *run_args],
            env=env, cwd=cwd, check=True,
        )
    results = json.loads(out.read_text())
    results["label"] = label
    if str(results["survey_kit_path"]).startswith(str(ROOT)):
        raise RuntimeError(f"{label}: ran this checkout's survey_kit, not the release")
    return results


def run_version(ref: str | None, run_args: list[str]) -> dict:
    """Run run.py against ref (None = the working tree); return its results."""
    if ref is not None and ref.startswith("pypi:"):
        return run_release(ref.removeprefix("pypi:"), run_args)
    DIR_OUT.mkdir(parents=True, exist_ok=True)
    worktree = None
    if ref is None:
        src = ROOT / "src"
        label = "working-tree"
    else:
        sha = _git("rev-parse", "--short", ref)
        label = f"{ref.replace('/', '_')}-{sha}"
        worktree = DIR_OUT / f"worktree-{sha}"
        if not worktree.exists():
            _git("worktree", "add", "--detach", str(worktree), sha)
        src = worktree / "src"

    out = DIR_OUT / f"{label}.json"
    env = dict(os.environ, PYTHONPATH=f"{src}{os.pathsep}{os.environ.get('PYTHONPATH', '')}")
    print(f"\n=== {label} ({src})", file=sys.stderr)
    try:
        subprocess.run(
            [sys.executable, str(ROOT / "benchmarks" / "run.py"), "--out", str(out), *run_args],
            env=env, check=True,
        )
    finally:
        if worktree is not None:
            _git("worktree", "remove", "--force", str(worktree))

    results = json.loads(out.read_text())
    results["label"] = label
    #   Make sure the requested version is what actually ran
    if not str(results["survey_kit_path"]).startswith(str(src)):
        raise RuntimeError(
            f"{label}: ran survey_kit from {results['survey_kit_path']}, not {src}"
        )
    return results


def print_comparison(before: dict, after: dict) -> None:
    key = lambda r: (r["scenario"], r["input"])
    rows_before = {key(r): r for r in before["results"]}
    print(
        f"\nbefore: {before.get('label', before['git_sha'])}   "
        f"after: {after.get('label', after['git_sha'])}   "
        f"size={after['size']} repeats={after['repeats']} (median seconds)\n"
    )
    print(f"{'scenario':26s} {'input':5s} {'before':>9s} {'after':>9s} {'speedup':>8s}")
    print("-" * 61)
    for r in after["results"]:
        b = rows_before.get(key(r))
        if b is None:
            print(f"{r['scenario']:26s} {r['input']:5s} {'-':>9s} {r['median_s']:9.3f} {'':>8s}")
            continue
        speedup = b["median_s"] / r["median_s"] if r["median_s"] > 0 else float("inf")
        print(
            f"{r['scenario']:26s} {r['input']:5s} {b['median_s']:9.3f} "
            f"{r['median_s']:9.3f} {speedup:7.2f}x"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("before", nargs="?", help="Git ref for the 'before' side.")
    parser.add_argument("after", nargs="?",
                        help="Git ref for the 'after' side. Default: the working tree.")
    parser.add_argument("--json", nargs=2, metavar=("BEFORE", "AFTER"),
                        help="Compare two saved results files instead of running.")
    #   Passed through to run.py
    parser.add_argument("--size")
    parser.add_argument("--repeats")
    parser.add_argument("--only", action="append")
    parser.add_argument("--scenario", action="append")
    args = parser.parse_args()

    run_args = []
    for option in ("size", "repeats"):
        if getattr(args, option) is not None:
            run_args += [f"--{option}", getattr(args, option)]
    for option in ("only", "scenario"):
        for value in getattr(args, option) or []:
            run_args += [f"--{option}", value]

    if args.json:
        before, after = (json.loads(Path(p).read_text()) for p in args.json)
    elif args.before:
        before = run_version(args.before, run_args)
        after = run_version(args.after, run_args)
    else:
        parser.error("give a git ref to compare against, or --json BEFORE AFTER")

    print_comparison(before, after)


if __name__ == "__main__":
    main()
