"""
When does a Function need to run? update_need_to_run's reasons, one at a
time, on real files in a scratch folder: a missing output, no saved input
list, the saved inputs or parameters changing, an input newer than the
output (only with update_by_date), and the explicit triggers (function
name, output, older-than date). Also PathWithFallbacks outputs, which
resolve to the first option that exists, and CheckInputs, which uses the
same checks to decide whether a fallback path is usable.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from datetime import datetime, timedelta

from survey_kit.orchestration.function import Function
from survey_kit.orchestration.need_to_run import (
    InputChecker,
    RunBecause,
    update_need_to_run,
)
from survey_kit.orchestration.path_with_fallbacks import CheckInputs, PathWithFallbacks
from survey_kit.orchestration.utilities import UpdateParams

folder = tempfile.mkdtemp(prefix="sk_need_to_run_")


def path(name: str) -> str:
    return os.path.join(folder, name)


def touch(name: str, mtime: float | None = None) -> str:
    p = path(name)
    with open(p, "w") as f:
        f.write(name)
    if mtime is not None:
        os.utime(p, (mtime, mtime))
    return p


def check(function: Function, update: UpdateParams, run: bool, because: RunBecause, label: str):
    function.run = False
    function.run_because = RunBecause.Not
    update_need_to_run(function, update)
    assert function.run == run, f"{label}: run={function.run}, expected {run}"
    assert function.run_because == because, (
        f"{label}: because={function.run_because}, expected {because}"
    )
    print(f"ok - {label}")


try:
    now = time.time()
    input_a = touch("a.txt", now - 100)
    output = path("out.txt")

    def make(parameters=None, inputs=None, name="f"):
        return Function(
            name=name,
            inputs=inputs if inputs is not None else [input_a],
            outputs=[output],
            parameters=parameters if parameters is not None else {"x": 1},
        )

    plain = UpdateParams()
    by_date = UpdateParams(update_by_date=True)

    check(make(), plain, True, RunBecause.OutputDoesNotExist, "missing output")

    touch("out.txt", now - 50)
    check(make(), plain, True, RunBecause.UpdateByInputFileList, "no saved input list")

    #   What a completed run saves alongside its output
    InputChecker.save_inputs(outputs=[output], inputs=[input_a], args={"x": 1}, quietly=True)
    check(make(), plain, False, RunBecause.Not, "nothing changed")
    check(make(parameters={"x": 2}), plain, True, RunBecause.UpdateByParameters, "parameter changed")

    input_b = touch("b.txt", now - 100)
    check(make(inputs=[input_a, input_b]), plain, True, RunBecause.UpdateByInputFileList, "input added")

    #   An input newer than the output only counts with update_by_date
    os.utime(input_a, (now, now))
    check(make(), plain, False, RunBecause.Not, "newer input, update_by_date off")
    check(make(), by_date, True, RunBecause.UpdateByDate, "newer input, update_by_date on")
    os.utime(input_a, (now - 100, now - 100))

    check(
        make(),
        UpdateParams(update_by_function_name=["f"]),
        True,
        RunBecause.UpdateByFunctionName,
        "listed by function name",
    )
    check(
        make(name="g"),
        UpdateParams(update_by_function_name=["f"]),
        False,
        RunBecause.Not,
        "another function's name listed",
    )
    check(make(), UpdateParams(update_by_output=[output]), True, RunBecause.UpdateByOutput, "listed by output")
    check(
        make(),
        UpdateParams(update_older_than=datetime.now() + timedelta(days=1)),
        True,
        RunBecause.UpdateDateOlderThanLimit,
        "output older than the limit",
    )
    check(
        make(),
        UpdateParams(update_older_than=datetime.now() - timedelta(days=1)),
        False,
        RunBecause.Not,
        "output newer than the limit",
    )
    #   update_run=False: nothing is set to run, even with no output at all
    os.remove(output)
    check(make(), UpdateParams(update_run=False), False, RunBecause.Not, "update_run off")

    #   PathWithFallbacks: the first option that exists
    touch("2023.txt")
    fallback = PathWithFallbacks(
        input_path=os.path.join(folder, "{year}.txt"),
        fallback_options={"year": ["2024", "2023"]},
    )
    assert fallback.resolve_path().path == os.path.normpath(path("2023.txt")), fallback.path
    print("ok - PathWithFallbacks resolves to the first option that exists")

    #   ...and a Function with it as output looks at the resolved path
    f_fallback = Function(name="h", inputs=[input_a], outputs=[fallback], parameters={})
    check(f_fallback, plain, True, RunBecause.UpdateByInputFileList, "fallback output, no input list")
    InputChecker.save_inputs(outputs=[path("2023.txt")], inputs=[input_a], args={}, quietly=True)
    f_fallback = Function(name="h", inputs=[input_a], outputs=[fallback], parameters={})
    check(f_fallback, plain, False, RunBecause.Not, "fallback output, up to date")

    #   CheckInputs: is the fallback usable (its inputs unchanged)?
    checker = CheckInputs(key_values={"year": "2023"}, inputs=[input_a])
    assert checker.need_check({"year": "2023"}) and not checker.need_check({"year": "2024"})
    assert checker.check(path("2023.txt")), "2023 is up to date, so usable"
    assert not CheckInputs(key_values={}, inputs=[input_a, input_b]).check(path("2023.txt")), (
        "a different input list makes the fallback unusable"
    )
    print("ok - CheckInputs")

    print("All need-to-run checks passed.")
finally:
    shutil.rmtree(folder, ignore_errors=True)
