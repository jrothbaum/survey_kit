from __future__ import annotations
from typing import TYPE_CHECKING, Callable

import logging
import os
import narwhals as nw
import narwhals.selectors as cs
from narwhals.typing import IntoFrameT
import numpy as np
import polars as pl
from copy import deepcopy
from glob import glob

from ..utilities.logging import set_logging, close_logger
from ..utilities.inputs import create_folders_if_needed

from ..utilities.dataframe import (
    safe_height,
    join_list,
    concat_wrapper,
    drop_if_exists,
    asterisk_matched_substring,
    columns_from_list,
    safe_columns,
    print_longer_table,
)

from ..statistics.bootstrap import bayes_bootstrap_weights
from ..utilities.random import set_seed, generate_seed
from ..utilities.rounding import drb_round_table
from ..statistics.statistics import Statistics
from ..statistics.calculator import StatCalculator

#   SRMI modules
from .variable import Variable
from .impute import Impute
from . import groups as unit_groups
from .utilities.progress import progress_file
from .utilities.category_stats import (
    pool_category_stats,
    category_stats_wide,
    category_shares_by_iteration,
)

from ..serializable import Serializable
from .. import logger


if TYPE_CHECKING:
    from .srmi import SRMI


class Implicate(Serializable):
    """
    Manages imputation for a single implicate in the SRMI process.

    This class handles the execution of imputation for one independent run
    of the model, including iteration management and variable processing.

    Parameters
    ----------
    parent : SRMI | None, optional
        Pointer to parent SRMI instance, by default None
    number : int, optional
        Implicate number identifier, by default 0
    seed : int, optional
        Random seed for this implicate, by default 0
    load : bool, optional
        Whether to load existing data, by default True
    """

    _save_suffix = "srmi.implicate"
    #   logging: run() replaces the shared "SRMI_Implicate" logger for each
    #       implicate it runs, which leaves earlier implicates holding a
    #       logger no longer registered under that name - and the logging
    #       module refuses to pickle those, so SRMI.save() (all implicates
    #       at once) failed after a run. run() sets it fresh anyway.
    #   (complete: derived; saved by runs before it was)
    _save_exclude_items = ["parent", "logging", "complete"]

    def __init__(
        self,
        parent: SRMI | None = None,
        number: int = 0,
        seed: int = 0,
        load: bool = True,
        **df_kwargs,
    ):
        """
        This class handles the pieces need to impute a single
        implicate (separate independent run of the model).
        This calls the necessary sub-classes (Implicate, Selection)
        to impute each variable

        Parameters
        ----------
        parent : SRMI
            Pointer to the parent SRMI class to get any information from there
        number : int, optional
            Implicate number

        """

        self.parent = parent
        self.number = number
        self.seed = seed
        #   Replaced by run() with the implicate's own log
        self.logging = logger

        #   Dataframe for only the imputed variables (and linkage keys)
        self.df = None
        #   Columns post_finalize dropped (kept out of df_full's join too)
        self.dropped_columns = []
        #   df just before post_finalize ran: set once the finalize hooks
        #       have run, and restored when more iterations are added
        self.df_unfinalized = None

        #   Statistics for each iteration
        self.df_summary_stats = {}

        #   SRMI.convergence()'s chainMean/chainVar equivalent - mean/std
        #       of THIS implicate's own newly-imputed values, keyed
        #       [impute_var][iteration] -> float | None. See
        #       Impute._post_impute_statistics's identical comment for
        #       why this is a dedicated side-channel rather than parsed
        #       out of df_summary_stats (which is display-oriented and
        #       doesn't reliably support that).
        self.chain_mean = {}
        self.chain_std = {}

        #   Tabulate-style donors-vs-imputed stats for non-numeric imputed
        #       variables, keyed [iteration] -> long polars frame (see
        #       utilities/category_stats.py), or None for an iteration with
        #       none. The categorical counterpart of df_summary_stats.
        self.df_category_stats = {}

        #   Warnings from each variable step (Impute._warn), stamped with
        #       where they happened - saved with progress, so SRMI can replay
        #       them all at the end (and SRMI.warnings() return them) even
        #       for a resumed or parallel run
        self.warning_records = []

        #   Status variables - current iteration, variable, and variable_by
        #       subgroup models
        self.status_iteration = 0
        self.status_variable = 0
        self.status_iteration_complete = False
        self.in_progress = False

        if load:
            self.load(**df_kwargs)

    @property
    def complete(self) -> bool:
        """
        The last iteration is done (all its variables) and the iteration
        count is final - so raising n_iterations makes a finished
        implicate continue.
        """
        replication = self.parent.replication
        return (
            self.status_iteration_complete
            and self.status_iteration == replication.n_iterations
            and getattr(replication, "iterations_final", True)
        )

    def __del__(self):
        #   Remove circular reference to parent
        self.parent = None

    #####################################################
    #   Serializable - BEGIN
    #####################################################
    def save(self):
        create_folders_if_needed(self.path_logs, quietly=True)

        super().save(self.path_implicate)

    def load(self, **df_kwargs):
        path_load = f"{self.path_implicate}"
        full_path = f"{self.path_implicate}.{self._save_suffix}"

        if os.path.isdir(full_path):
            obj = super().load(
                path_load, init_kwargs=dict(parent=self.parent, load=False), **df_kwargs
            )

            items = vars(obj)

            for key, value in items.items():
                setattr(self, key, value)

    #####################################################
    #   Serializable - END
    #####################################################

    def run(
        self,
        iteration_number: int = 0,
        variable_start: int = 0,
        variable_end: int = 0,
        iteration_end: int = 0,
        progress: Callable[[], object] | None = None,
    ) -> None:
        """
        Run the implicate from the last completed step.

        Parameters
        ----------
        iteration_number : int, optional
            Run from this iteration on (0 = run all), by default 0.
                This is mostly for handling run continuations and parallel runs in chunks
        variable_start : int, optional
            Starting variable index for subset runs, by default 0.
                When running a chunked run (i.e. impute in this thread from variable 5 to 10)
        variable_end : int, optional
            Ending variable index for subset runs, by default 0.
                When running a chunked run (i.e. impute in this thread from variable 5 to 10)
        iteration_end : int, optional
            With iteration_number, the last iteration to run, by default 0
                (only iteration_number).
        progress : callable, optional
            Called after each iteration, by default None.

        Notes
        -----
        - Manages iteration and variable loops
        - Handles Bayesian bootstrap if enabled
        - Saves progress after each iteration/variable as configured
        - Generates summary statistics upon completion
        """

        #   set_logging closes any handlers SRMI_Implicate still has from a
        #       prior implicate/run, so the log isn't also written to (or
        #       held open by) an earlier one
        self.logging = set_logging(
            path_log=os.path.normpath(f"{self.path_logs}/000.parent.log"),
            #   (a parallel job's console is captured by the process that runs it)
            to_console=getattr(self.parent, "verbose", True) or self.parent.parallel.enabled,
            name="SRMI_Implicate",
            #   Explicit level, as Impute's per-variable logger already sets -
            #       a named logger left at NOTSET inherits the root logger's
            #       effective level (WARNING by default) even with
            #       propagate=False, which silently dropped every info()
            #       this logger emits (iteration headers, per-iteration stats).
            level=logging.INFO,
        )

        #   Release the log file when done (or on error), rather than holding
        #       it open until the next run - on Windows an open file can't be
        #       deleted, moved or synced
        try:
            return self._run(
                iteration_number=iteration_number,
                variable_start=variable_start,
                variable_end=variable_end,
                iteration_end=iteration_end,
                progress=progress,
            )
        finally:
            close_logger(self.logging)
            self.logging = logger

    def _save_iterations_done(self) -> None:
        done = self.status_iteration - (0 if self.status_iteration_complete else 1)
        progress_file(self.path_logs).write_text(str(max(done, 0)))

    def _run(
        self,
        iteration_number: int = 0,
        variable_start: int = 0,
        variable_end: int = 0,
        iteration_end: int = 0,
        progress: Callable[[], object] | None = None,
    ) -> None:
        self._save_iterations_done()
        set_seed(self.seed)
        #   self.logging.info(f"Current Random Number: {generate_seed()}")

        did_anything = False
        finalized = self.df_unfinalized is not None
        if self.complete and finalized:
            self.logging.info(
                f"Imputation already complete for implicate #{self.number}"
            )
        else:
            self.logging.info(f"Running implicate #{self.number}")
            if finalized:
                #   Finished, and n_iterations raised since (SRMI.extend):
                #       continue from the state before the finalize hooks
                self.df = self.df_unfinalized
                self.df_unfinalized = None
                self.dropped_columns = []
                did_anything = True
            self.df = self.df_full()
            #   Group features from this implicate's current values
            self.df = unit_groups.with_features(self.df, self._groups())

            self.in_progress = True

            if iteration_number > 0:
                start_at = iteration_number
                end_at = max(iteration_end, iteration_number)

                #   Check that the prior iteration is complete
                if iteration_number > 1:
                    prior_complete = (
                        self.status_iteration == iteration_number - 1
                        and self.status_iteration_complete
                    ) or (self.status_iteration >= iteration_number)

                    if not prior_complete:
                        self.logging.info(
                            f"     PRIOR ITERATION NOT COMPLETE FOR ITERATION #{iteration_number}, STOPPING"
                        )
                        return None
            else:
                start_at = 1
                end_at = self.parent.replication.n_iterations

            for iterationi in range(start_at, end_at + 1):
                if self.status_iteration <= iterationi:
                    did_something = self._run_one_iteration(
                        iterationi=iterationi,
                        variable_start=variable_start,
                        variable_end=variable_end,
                    )

                    did_anything = did_anything or did_something
                    self._save_iterations_done()
                    if progress is not None:
                        progress()

            #   (complete is False while n_iterations="auto"/SRMI.Convergence
            #       is still deciding how many iterations to run)
            if self.complete:
                did_anything = True
                #   post_finalize, in variable order: once per completion.
                #       df_unfinalized keeps the state before it, which
                #       also marks the hooks as run.
                self.df_unfinalized = self.df
                before = safe_columns(self.df)
                for vari in self.parent.variables:
                    if len(vari.transforms.post_finalize):
                        self._call_pre_post_functions(
                            vari.transforms.post_finalize
                        )
                after = safe_columns(self.df)
                self.dropped_columns = [c for c in before if c not in after]

                self.df_full_summary_stats(print_table=True)

            if did_anything:
                self.save()

    def _run_one_iteration(
        self, iterationi: int, variable_start: int = 0, variable_end: int = 0
    ):
        #   Already done (a resumed or extended run starts back at
        #       iteration 1). Checked before status_iteration_complete is
        #       reset below, which is the only thing that tells a finished
        #       iteration from one interrupted at its last variable.
        if self.status_iteration == iterationi and self.status_iteration_complete:
            return False

        self.status_iteration_complete = False

        #   New iteration?
        if self.status_iteration != iterationi:
            self.status_variable = 1

            #   Statistics for each iteration
            self.df_summary_stats[iterationi] = None
            self.df_category_stats[iterationi] = None

        did_something = False

        variable_index = 0
        for vari in self.parent.variables:
            variable_index += 1

            to_run = (variable_start == 0 or variable_end == 0) or (
                variable_index >= variable_start and variable_index <= variable_end
            )

            if self.status_variable <= variable_index and to_run:
                if variable_index > 1:
                    #   Not the first variable, make sure we're ready for it
                    if self.status_variable != (variable_index - 1):
                        self.logging.info(
                            f"     PRIOR VARIABLE NOT COMPLETE FOR VARIABLE #{variable_index}, STOPPING BECAUSE PRIOR = {self.status_variable}"
                        )
                        return False

                self.status_iteration = iterationi
                self.status_variable = variable_index
                np.random.seed(generate_seed())

                if variable_index == 1:
                    self.logging.info(
                        "*********************************************************"
                    )
                    self.logging.info(
                        "*********************************************************"
                    )
                    self.logging.info(f"Iteration #{self.status_iteration}")
                    self.logging.info(
                        "*********************************************************"
                    )
                    self.logging.info(
                        "*********************************************************"
                    )
                    self.logging.info("\n\n")

                np.random.seed(generate_seed())

                self.logging.info(
                    "#########################################################"
                )
                self.logging.info(
                    f"     Variable: {self.status_iteration}.{variable_index}"
                )
                self.logging.info(f"     Name:     {vari.impute_var}")
                if vari.header != "":
                    self.logging.info(f"     {vari.header}")

                if iterationi == 1 and len(vari.transforms.pre_initialize):
                    self._call_pre_post_functions(
                        vari.transforms.pre_initialize, initialize=True
                    )

                self._call_pre_post_functions(vari.transforms.pre)

                #   First iteration: leave out variables not imputed yet (and
                #       their group features), plus anything the user names
                if iterationi == 1:
                    exclude_list = list(
                        dict.fromkeys(
                            self._subsequent_variables(variable_index=variable_index - 1)
                            + self._pending_group_features(variable_index - 1)
                            + list(vari.predictors.exclude_first_iteration)
                        )
                    )
                    self.logging.info(
                        f"        Excluding from the first pass: {exclude_list}"
                    )

                    if len(exclude_list) > 0:
                        vari = deepcopy(vari)
                        vari.exclude_variables_from_models(
                            df=self.parent.df, additional_exclude=exclude_list
                        )
                self._impute_variable(
                    variable=vari,
                    iteration=iterationi,
                    variable_index=variable_index,
                    path_diagnostics=f"{self.path_logs}/{self.status_iteration:03d}.{variable_index:04d}.{vari.impute_var}.log",
                )

                unit = getattr(vari, "unit", None)
                if unit is not None:
                    #   Unit-level: the representative's value, on every member
                    group = self._groups()[unit]
                    dtype = nw.from_native(self.df).collect_schema()[vari.impute_var]
                    self.df = (
                        nw.from_native(self.df)
                        .with_columns(group.broadcast_expr(unit, vari.impute_var, dtype))
                        .to_native()
                    )

                self._call_pre_post_functions(vari.transforms.post)

                #   Refresh the group features built from what just changed
                refresh = [vari.impute_var] + list(getattr(vari, "group_refresh", []))
                self.df = unit_groups.with_features(
                    self.df, self._groups(), variables=refresh
                )

                self.logging.info(f"     END:      {vari.impute_var}")
                self.logging.info(
                    "#########################################################"
                )
                self.logging.info("\n\n\n\n\n\n\n\n\n\n")

                #   The seed the run continues from, set now and kept with this
                #   step's progress - every save (whenever one happens) holds it,
                #   and run() sets it again on re-entry, so a run that stops and
                #   resumes (an extension, a parallel job, a crash) continues the
                #   same random stream as one that never stopped. Done after
                #   every variable, saved or not, so the save settings can't
                #   change the stream.
                self.seed = generate_seed()
                set_seed(self.seed)

                #   Skip the per-variable save at the last variable of an
                #   iteration when save_every_iteration is on - the
                #   iteration-boundary save below (or run()'s final save, for
                #   the last iteration) already covers it.
                if self.parent.storage.save_every_variable and not (
                    self.parent.storage.save_every_iteration
                    and variable_index == len(self.parent.variables)
                ):
                    #   status_variable is already variable_index (set above) -
                    #   do not advance it further here: the guard at the top of
                    #   this loop (a couple dozen lines up) requires
                    #   status_variable == variable_index - 1 before starting the
                    #   next variable, so bumping it ahead here breaks that check
                    #   on the very next pass through the loop.
                    self.status_iteration_complete = (
                        len(self.parent.variables) == variable_index
                    )
                    self.save()

                did_something = True

        if did_something:
            #   None when no variable this iteration produced a numeric
            #       stats table (all category labels, or nothing to impute).
            if self.df_summary_stats.get(iterationi) is not None and (
                "By"
                in nw.from_native(self.df_summary_stats[iterationi])
                .lazy()
                .collect_schema()
                .names()
            ):
                col_reorder = (
                    nw.from_native(self.df_summary_stats[iterationi])
                    .lazy()
                    .collect_schema()
                    .names()
                )
                col_reorder.remove("By")
                col_reorder.insert(2, "By")
                self.df_summary_stats[iterationi] = (
                    nw.from_native(self.df_summary_stats[iterationi])
                    .select(col_reorder)
                    .to_native()
                )

            if self.status_variable == len(self.parent.variables):
                self._iteration_summary_stats(iterationi)

                self.logging.info(
                    "*********************************************************"
                )
                self.logging.info(
                    "*********************************************************"
                )
                self.logging.info(f"END: Iteration #{self.status_iteration}")
                self.logging.info(
                    "*********************************************************"
                )
                self.logging.info(
                    "*********************************************************"
                )

                self.status_iteration_complete = True

            if (
                self.parent.storage.save_every_iteration
                and iterationi != self.parent.replication.n_iterations
                and self.status_iteration_complete
            ):
                #   Save (if not finished, since then it'll save later)
                self.save()

        return did_something

    def _impute_variable(
        self,
        variable: Variable,
        iteration: int,
        variable_index: int,
        path_diagnostics: str = "",
    ) -> None:
        """
        Run the imputation model for a single variable.

        Parameters
        ----------
        variable : Variable
            The variable (SRMI.Variable) to be imputed
        path_diagnostics : str, optional
            Where to save the imputation output log. The default is "".

        Returns
        -------
        None

        """
        if self.parent.bootstrap.enabled:
            self.df = bayes_bootstrap_weights(
                df=self.df,
                weight=self.parent.defaults.weight,
                prefix="bbweight__",
                n_replicates=1,
                sum_to=safe_height(self.df),
                #   SRMI.Bootstrap.index identifies the resampling unit
                #       (e.g. household, not person) - passing it as
                #       cluster= draws one replicate weight per cluster,
                #       broadcast to every row in it, instead of
                #       independently per row.
                cluster=self.parent.bootstrap.index,
            )
            weight = "bbweight__1"
        else:
            weight = self.parent.defaults.weight

        impute = Impute(
            df=self.df,
            parent=self.parent,
            variable=variable,
            index=self.parent.index,
            variable_number=variable_index,
            implicate_number=self.number,
            weight=weight,
            path_diagnostics=path_diagnostics,
        )

        n_rows_before = safe_height(self.df)
        #   Collect once: impute.run() returns this step's result as a
        #   pending join (the data + the imputed values), and the row
        #   count, bootstrap weights, summary stats and save below would
        #   each re-run that join otherwise.
        try:
            self.df = nw.from_native(impute.run()).lazy().collect().to_native()
        finally:
            #   Release this variable's diagnostics log (see run())
            if impute.logging is not logger:
                close_logger(impute.logging)
                impute.logging = logger
        n_rows_after = safe_height(self.df)

        #   A step rerun after a resume replaces its earlier warnings
        self.warning_records = [
            r
            for r in self.warning_records
            if (r["iteration"], r["variable_number"]) != (iteration, variable_index)
        ] + [
            dict(
                implicate=self.number,
                iteration=iteration,
                variable_number=variable_index,
                variable=variable.impute_var,
                message=message,
            )
            for message in impute.warning_records
        ]

        #   Imputing a variable must never add or drop rows. A join gone
        #       many-to-many (e.g. on a duplicated index) otherwise compounds
        #       silently, iteration after iteration, until it exhausts
        #       memory - fail fast, naming the variable, instead.
        if n_rows_after != n_rows_before:
            message = (
                f"Imputing {variable.impute_var} (variable #{variable_index}, "
                f"iteration {iteration}, implicate {self.number}) changed the "
                f"number of rows from {n_rows_before:,} to {n_rows_after:,} - "
                f"this is a bug in the imputation code (usually a join on "
                f"duplicated keys), not in the data."
            )
            self.logging.error(message)
            raise RuntimeError(message)

        if variable.impute_var not in self.chain_mean:
            self.chain_mean[variable.impute_var] = {}
            self.chain_std[variable.impute_var] = {}
        self.chain_mean[variable.impute_var][iteration] = impute.chain_mean
        self.chain_std[variable.impute_var][iteration] = impute.chain_std

        if impute.df_category_stats is not None:
            df_category = impute.df_category_stats.with_columns(
                pl.lit(variable_index).alias("variable_number")
            )
            if self.df_category_stats.get(iteration) is None:
                self.df_category_stats[iteration] = df_category
            else:
                #   .lazy().collect(): a resumed run's prior entry comes back
                #       from Serializable.load() as a LazyFrame.
                self.df_category_stats[iteration] = pl.concat(
                    [self.df_category_stats[iteration].lazy().collect(), df_category],
                    how="diagonal",
                )

        df_post_impute_statistics = impute.df_post_impute_statistics

        if df_post_impute_statistics is not None:
            cols_stats = (
                nw.from_native(df_post_impute_statistics)
                .lazy()
                .collect_schema()
                .names()
            )

            clear_name = []
            clear_name.append(
                nw.when(nw.col("#") == 0)
                .then(nw.col("Variable"))
                .otherwise(nw.lit(None))
                .alias("Variable")
            )

            if "By" in cols_stats:
                clear_name.append(
                    nw.when((nw.col("#") % 4) == 0)
                    .then(nw.col("By"))
                    .otherwise(nw.lit(None))
                    .alias("By")
                )

            with_ignore = [
                nw.lit(variable.impute_var).alias("ignore_Variable"),
                nw.lit(variable_index).alias("ignore_#"),
            ]
            cols_stats = cols_stats + ["ignore_Variable", "ignore_#"]
            df_post_impute_statistics = (
                nw.from_native(df_post_impute_statistics)
                .lazy()
                .collect()
                .with_row_index(name="#")
                .with_columns(with_ignore)
                .with_columns(clear_name)
                .with_columns(
                    nw.when(nw.col("#") == 0)
                    .then(nw.lit(variable_index))
                    .otherwise(nw.lit(None))
                    .alias("#")
                )
                .select(["#"] + cols_stats)
                .to_native()
            )

            if iteration not in self.df_summary_stats.keys():
                self.df_summary_stats[iteration] = df_post_impute_statistics
            else:
                self.df_summary_stats[iteration] = concat_wrapper(
                    [self.df_summary_stats[iteration], df_post_impute_statistics],
                    how="diagonal",
                )

        if self.parent.bootstrap.enabled:
            self.df = nw.from_native(self.df).drop(weight).to_native()

        del impute

    def _call_pre_post_functions(
        self,
        function_list: list[
            Variable.PrePost.Function
            | Variable.PrePost.NarwhalsExpression
            | Variable.PrePost.PolarsExpression
        ]
        | None = None,
        initialize: bool = False,
    ):
        if len(function_list):
            for fi in function_list:
                if type(fi) is Variable.PrePost.Function:
                    name = fi.delegate.__name__
                    self.logging.info(f"\n\nCalling {name}")
                    if initialize:
                        fi.call(self)
                    else:
                        self.df = fi.call(self.df)
                elif type(fi) is Variable.PrePost.NarwhalsExpression:
                    self.logging.info(
                        f"Updating data according to narwhals expression: {fi.expression}"
                    )
                    self.df = fi.call(self.df)
                elif type(fi) is Variable.PrePost.PolarsExpression:
                    self.logging.info(
                        f"Updating data according to polars expression: {fi.expression}"
                    )
                    self.df = fi.call(self.df)
                else:
                    #   Anything else here is a caller mistake, not a
                    #       silently-do-nothing case - fail loudly rather
                    #       than skip the transform unnoticed (this exact
                    #       failure mode - PolarsExpression added to
                    #       Variable.PrePost without a matching branch here
                    #       - already happened once: no error, no effect).
                    message = (
                        f"Variable.PrePost list contains an unrecognized type "
                        f"{type(fi)} - expected Variable.PrePost.Function, "
                        f"NarwhalsExpression, or PolarsExpression."
                    )
                    logger.error(message)
                    raise TypeError(message)

    def df_full(
        self, drop_flags: bool = False, with_appended_cols: bool = False
    ) -> IntoFrameT:
        """
        Combine imputed variables with the full dataset.

        Combine the information being imputed for this implicate
        with the full dataset.  Convenience function to make
        easier to work with this implicate's data without storing
        duplicate information

        Parameters
        ----------
        drop_flags : bool, optional
            Whether to drop imputation flags, by default False
        with_appended_cols : bool, optional
            Whether to include additionally saved columns, by default False

        Returns
        -------
        IntoFrameT
            Complete dataframe with imputed and non-imputed variables
        """

        df = self.df
        columns = safe_columns(df)
        #   A plain columns not in index filter, order-preserving (not
        #   list(set(...).difference(...)) - a set() roundtrip would
        #   reorder based on Python's per-process string hash
        #   randomization, breaking determinism across separate runs).
        replace_list = [c for c in columns if c not in self.parent.index]

        drop_list = []
        # Also drop ___imp_missing variables
        var_index = 0
        for vari in self.parent.variables:
            var_index += 1
            if drop_flags:
                drop_list.append(f"___imp_missing_{vari.impute_var}_{var_index}")

        if len(drop_list) > 0:
            df = drop_if_exists(df=df, columns=drop_list)

        appended_data = []
        appended_prefixes = []
        if with_appended_cols:
            (appended_data, appended_prefixes) = self._appended_files()

        return join_list(
            [
                drop_if_exists(
                    df=self.parent.df,
                    columns=replace_list + getattr(self, "dropped_columns", []),
                ),
                df,
            ]
            + appended_data,
            on=self.parent.index,
            how="left",
            prefixes=["", ""] + appended_prefixes,
        )

    def _appended_files(self) -> tuple[list, list[str]]:
        """
        The column sets saved with save_appended_cols_to_implicate(), as
        lazy frames, and the prefix each gets when merged ("{name}_").
        """
        path_glob = f"{self.path_appended_stat}/*.parquet"
        file_list = sorted(glob(path_glob))
        if not len(file_list):
            return ([], [])

        d_file_prefix = asterisk_matched_substring(
            pattern=path_glob, input_list=file_list
        )
        logger.info("Loading the following additional file(s):")
        prefixes = []
        for filei in file_list:
            logger.info(f"     {d_file_prefix[filei]}")
            prefixes.append(f"{d_file_prefix[filei]}_")

        #   Written by save_appended_cols_to_implicate() via a plain
        #   sink_parquet(), not Serializable's save/load, so there's no
        #   original type to restore - load as polars, matching self.df and
        #   self.parent.df (polars internally, see SRMI.__init__)
        data = [nw.scan_parquet(filei, backend="polars").to_native() for filei in file_list]
        return (data, prefixes)

    def df_with_appended_cols(self) -> tuple[IntoFrameT, list[str]]:
        """
        This implicate's data with its saved columns joined in, and the
        names those columns get - used by SRMI.load_to_continue_prior() to
        carry them into the continued run.
        """
        (appended_data, appended_prefixes) = self._appended_files()
        if not len(appended_data):
            return (self.df, [])

        names = []
        for dfi, prefixi in zip(appended_data, appended_prefixes):
            names.extend(
                f"{prefixi}{coli}"
                for coli in safe_columns(dfi)
                if coli not in self.parent.index
            )
        df = join_list(
            [drop_if_exists(df=self.df, columns=names)] + appended_data,
            on=self.parent.index,
            how="left",
            prefixes=[""] + appended_prefixes,
        )
        return (df, names)

    def save_appended_cols_to_implicate(
        self, df: IntoFrameT, columns: list[str], name: str
    ):
        """
        Save additional columns to be merged with implicate results.
            I.e., we want to calculate the SPM from the re-imputed data
            and save the results to be loaded with the implicate later

        Parameters
        ----------
        df : IntoFrameT
            Dataframe containing the columns to save
        columns : list[str]
            Column names to save
        name : str
            Name identifier for the saved column set
            This will be the file name and the prefix of the variables
            when loaded with the implicate in with_appended_cols
        """

        #   Run through wildcard check mapping to columns
        #   Remove the prefix if it's already there
        rename = {}
        append_cols = []
        for coli in columns:
            if coli.startswith(f"{name}_"):
                fromi = coli
                toi = coli[len(f"{name}_") :]

                rename[fromi] = toi
                append_cols.append(toi)
            else:
                append_cols.append(coli)

        if len(rename):
            df = nw.from_native(df).rename(rename).to_native()

        df = self._with_row_number(df)
        save_cols = columns_from_list(df=df, columns=self.parent.index + append_cols)
        create_folders_if_needed([self.path_appended_stat], quietly=True)
        save_path = f"{self.path_appended_stat}/{name}.parquet"

        (nw.from_native(df).select(save_cols).lazy().sink_parquet(save_path))

    def _with_row_number(self, df: IntoFrameT) -> IntoFrameT:
        """
        Add SRMI's internal row number back to a completed implicate (as
        df_implicates returns it, without the row number), from the index
        columns the caller gave SRMI, so saved columns merge back 1:1.
        """
        index = self.parent.index
        if "___rownumber" not in index or "___rownumber" in safe_columns(df):
            return df

        on = [c for c in index if c != "___rownumber"]
        if not on:
            message = (
                "save_appended_cols_to_implicate: df has no ___rownumber and "
                "SRMI(index=...) names no columns to find it from - pass "
                "SRMI(index=...) or a df that still has ___rownumber"
            )
            logger.error(message)
            raise ValueError(message)

        df_pl = nw.from_native(df).lazy().collect().to_polars()
        row_map = nw.from_native(self.parent.df).lazy().select(index).collect().to_polars()
        try:
            return df_pl.join(row_map, on=on, how="left", validate="1:1", maintain_order="left")
        except pl.exceptions.ComputeError as e:
            message = (
                f"save_appended_cols_to_implicate: {on} must identify each "
                f"row once to match df back to the implicate ({e})"
            )
            logger.error(message)
            raise ValueError(message) from e

    def _groups(self) -> dict:
        return getattr(self.parent, "groups", None) or {}

    def _pending_group_features(self, variable_index: int = 0) -> list[str]:
        """
        Group features built from variables not yet imputed at this point of
        the first iteration (this one included, unless it was already imputed
        by an earlier step) - left out of the first iteration's models.
        """
        groups = self._groups()
        if not groups:
            return []
        done = {vari.impute_var for vari in self.parent.variables[:variable_index]}
        pending = {
            vari.impute_var
            for vari in self.parent.variables[variable_index:]
            if vari.impute_var not in done
        }
        return [f for var in pending for f in unit_groups.features_of(groups, var)]

    def _subsequent_variables(self, variable_index: int = 0) -> list[str]:
        """
        Get a list of all variables after the current one in the imputation model

        Parameters
        ----------
        variable_index : int, optional
            What number variable is this. The default is 0.

        Returns
        -------
        list[str]
            List of variables after this.  Used by SRMI to drop the subsequent
            variables on the first iteration.

        """
        out_list = []
        for ivar in range(variable_index + 1, len(self.parent.variables)):
            vari = self.parent.variables[ivar]
            out_list.append(vari.impute_var)

            if "donate_list" in list(vari.parameters.keys()):
                if len(vari.parameters["donate_list"]):
                    out_list.extend(vari.parameters["donate_list"])

        return out_list

    def _iteration_summary_stats(self, iterationi: int):
        if self.df_summary_stats.get(iterationi) is not None:
            self._iteration_numeric_summary_stats(iterationi)
        else:
            self.logging.info(
                f"No numeric/boolean imputation statistics for iteration #{iterationi}"
            )

        df_category = self.df_category_stats.get(iterationi)
        if df_category is not None:
            self.logging.info(f"Imputation tabulations after iteration #{iterationi}")
            df_pooled = pool_category_stats(df_category.lazy().collect())
            for vari in df_pooled["Variable"].unique(maintain_order=True).to_list():
                self.logging.info(f"{vari}")
                print_longer_table(
                    category_stats_wide(df_pooled.filter(pl.col("Variable") == vari)),
                    logging=self.logging,
                )

    def _iteration_numeric_summary_stats(self, iterationi: int):
        #   Get the final summary stats for each variable
        #
        #   Two DIFFERENT Variables can legitimately report stats for
        #       the SAME underlying column in the same iteration (e.g.
        #       Variable.two_part()'s yn variable donating impute_var
        #       itself alongside yn, via donate_list, on top of value's
        #       own separate stats call for that same column) - "Variable"
        #       must still end up listed exactly once (Statistics(
        #       columns=var_list) below does a literal df.select(var_list),
        #       which errors on a repeated name), positioned at that
        #       column's own spot - the index of the Variable
        #       in self.parent.variables whose OWN impute_var it is -
        #       not wherever some other Variable's donate_list happened
        #       to mention it first (which, for two_part(), is exactly
        #       backwards: yn always runs before value, so sorting by
        #       "first mentioned" would sort value's own column into
        #       yn's position).
        with_variable_number = {
            vari.impute_var: idx
            for idx, vari in enumerate(self.parent.variables, start=1)
        }

        df_stats = (
            nw.from_native(self.df_summary_stats[iterationi])
            .lazy()
            .collect()
            .with_columns(
                nw.col("ignore_#").min().over("ignore_Variable").alias("ignore_min_#")
            )
            .filter(
                ~nw.col("Variable").is_null()
                & (nw.col("ignore_min_#") == nw.col("ignore_#"))
            )
        )
        var_list = sorted(
            set(df_stats.select("Variable")["Variable"].to_list()),
            #   Falls back to 0 (sorts first) for a donate_list entry
            #       that isn't itself any Variable's own impute_var -
            #       e.g. an already-fully-observed correlated column
            #       just riding along, never independently imputed.
            key=lambda vari: with_variable_number.get(vari, 0),
        )

        if self.parent.imputation_stats is not None:
            stats_to_calculate = self.parent.imputation_stats
        else:
            stats_to_calculate = Impute._post_impute_statistics_items()

        #   Statistics' default stat list (mean/std/quantiles) is numeric/
        #       boolean only - it silently drops any other-dtype column
        #       (Statistics._resolve_summary_df's cs.numeric()/
        #       cs.boolean() select), which crashes downstream
        #       ("No items to concatenate") if var_list ends up empty
        #       after that filter - e.g. an iteration where every
        #       variable imputed so far is a category label
        #       (Multinomial()/OrderedCategorical()). Pre-filter here so
        #       only genuinely summarizable variables reach Statistics -
        #       see _post_impute_statistics's identical guard.
        var_list_numeric = (
            nw.from_native(self.df)
            .lazy()
            .select(cs.numeric(), cs.boolean())
            .collect_schema()
            .names()
        )
        var_list_summarizable = [vari for vari in var_list if vari in var_list_numeric]

        if var_list_summarizable:
            statistics = Statistics(stats=stats_to_calculate, columns=var_list_summarizable)
            stats_final_iteration = StatCalculator(
                df=self.df, statistics=statistics, display=False, round_output=False
            )

            n_ignorej = (
                nw.from_native(self.df_summary_stats[iterationi])
                .select(nw.col("ignore_#").max())
                .lazy()
                .collect()
                .item(0, 0)
            )
            df_stats_final = (
                nw.from_native(stats_final_iteration.df_estimates)
                .lazy()
                .collect()
                .with_row_index(name="ignore_#")
                .with_columns(nw.col("ignore_#") + n_ignorej)
                .with_columns(
                    [
                        nw.lit(True).alias("ignore_final"),
                        nw.col("Variable").alias("ignore_Variable"),
                    ]
                )
            )

            self.df_summary_stats[iterationi] = concat_wrapper(
                [self.df_summary_stats[iterationi], df_stats_final], how="diagonal"
            )
        else:
            #   Nothing numeric/boolean to summarize this iteration (e.g.
            #       every variable imputed so far is a category label) -
            #       still merge in a zero-row, correctly-typed
            #       "ignore_final" column so it stays a real column
            #       across the whole implicate's accumulated history
            #       (df_full_summary_stats reads
            #       nw.col("ignore_final") == 1 unconditionally, which
            #       raises ColumnNotFoundError if the column never once
            #       appears anywhere in df_summary_stats) rather than
            #       being entirely absent whenever no iteration ever had
            #       a numeric variable to report a "final" row for.
            self.df_summary_stats[iterationi] = concat_wrapper(
                [
                    self.df_summary_stats[iterationi],
                    nw.from_native(self.df_summary_stats[iterationi])
                    .head(0)
                    .with_columns(nw.lit(True).alias("ignore_final"))
                    .to_native(),
                ],
                how="diagonal",
            )

        #   For displaying, put it in the StatCalculator (for rounding and printing)
        stats_calc = StatCalculator(round_output=True)

        drop_cols = [
            coli
            for coli in nw.from_native(self.df_summary_stats[iterationi])
            .lazy()
            .collect_schema()
            .names()
            if coli.startswith("ignore_")
        ]
        if len(drop_cols):
            stats_calc.df_estimates = (
                nw.from_native(self.df_summary_stats[iterationi])
                .drop(drop_cols)
                .to_native()
            )

        self.logging.info(f"Imputation statistics after iteration #{iterationi}")
        stats_calc.rounding.round_digits = 4
        stats_calc.rounding.round_all = True
        stats_calc.print(round_output=True, estimates_per_page=40, sub_log=self.logging)

    @property
    def path_implicate(self):
        """
        Folder where the implicate data saved

        Returns
        -------
        str
            Path.

        """
        return f"{self.parent.storage.path_model}/{self.number}"

    @property
    def path_logs(self):
        """
        Folder where the implicate logs

        Returns
        -------
        str
            Path.

        """
        return f"{self.parent.storage.path_model}/logs/{self.number}"

    @property
    def path_appended_stat(self) -> str:
        """
        Path for appended stats

        Parameters
        ----------
        name : str
            Name of appended stats group

        Returns
        -------
        str

        """

        return f"{self.parent.storage.path_model}/appended/{self.number}"

    def df_full_summary_stats(
        self, print_table: bool = False, print_by_variable: bool = True
    ):
        """
        Every iteration's numeric imputation statistics combined (printed
        and written to {number}.final_summary_stats.csv), followed by the
        categorical tabulations' per-iteration trace (printed and written
        to {number}.category_stats.csv - see df_full_category_stats).
        Returns the numeric table, or None if no iteration had any numeric/
        boolean variable to summarize.
        """
        df_out = self._full_numeric_summary_stats(
            print_table=print_table, print_by_variable=print_by_variable
        )
        self._full_category_stats(print_table=print_table)
        return df_out

    def df_full_category_stats(self) -> pl.DataFrame | None:
        """
        Every iteration's donors-vs-imputed tabulation for non-numeric
        imputed variables, pooled across by-groups/matching passes (see
        utilities/category_stats.pool_category_stats), long format with an
        "Iteration" column. None if there were no non-numeric variables.
        """
        df_list = [
            #   int(): keys come back as strings after a save()/load()
            #   .lazy().collect(): LazyFrame after a load()
            valuei.lazy()
            .collect()
            .with_columns(pl.lit(int(keyi), dtype=pl.Int64).alias("Iteration"))
            for keyi, valuei in self.df_category_stats.items()
            if valuei is not None
        ]
        if not df_list:
            return None
        return pool_category_stats(pl.concat(df_list, how="diagonal"))

    def _full_category_stats(self, print_table: bool = False):
        df_all = self.df_full_category_stats()
        if df_all is None:
            return

        if print_table:
            self.logging.info("\n\nImputed category shares by iteration")
            for vari in df_all["Variable"].unique(maintain_order=True).to_list():
                df_trace = category_shares_by_iteration(df_all, vari)
                if df_trace is not None:
                    print_longer_table(df_trace, logging=self.logging)

        df_all.select(
            "Iteration", "Variable", "Imputed", "Value", "n", "count", "share", "weighted"
        ).write_csv(
            f"{self.parent.storage.path_model}/{self.number}.category_stats.csv"
        )

    def _full_numeric_summary_stats(
        self, print_table: bool = False, print_by_variable: bool = True
    ):
        df_processed = []

        for keyi, valuei in self.df_summary_stats.items():
            #   None: no numeric/boolean stats that iteration
            if valuei is None:
                continue
            df_processed.append(
                (
                    nw.from_native(valuei)
                    .with_columns(cs.boolean().cast(nw.Int8))
                    #   int(): keys come back as strings after a
                    #       save()/load() round trip - as strings, iteration
                    #       10 would sort before iteration 2 below.
                    .with_columns(nw.lit(int(keyi)).alias("ignore_Iteration"))
                    .lazy()
                    .collect()
                    .with_row_index(name="row_number")
                    .to_native()
                )
            )

        if not df_processed:
            self.logging.info("No numeric/boolean imputation statistics to summarize")
            return None

        df_out = (
            nw.from_native(concat_wrapper(df_processed, how="diagonal"))
            .with_columns(
                nw.col("ignore_#").min().over("ignore_Variable").alias("ignore_min_#")
            )
            .sort(["ignore_min_#", "ignore_Iteration", "ignore_#", "row_number"])
            .filter(
                ~nw.col("mean").is_null()
                | (
                    nw.col("row_number")
                    == nw.col("row_number").max().over("ignore_Variable")
                )
            )
            .drop(["row_number"])
            .with_columns(
                nw.when(~nw.col("#").is_null() | (nw.col("ignore_final") == 1))
                .then(nw.col("ignore_Iteration"))
                .otherwise(nw.lit(None))
                .alias("Iteration")
            )
            .to_native()
        )

        df_out = nw.from_native(df_out).lazy().collect().to_native()

        df_final = (
            nw.from_native(df_out).filter(nw.col("ignore_final") == 1).to_native()
        )

        df_out = (
            nw.from_native(df_out).filter(nw.col("ignore_final").is_null()).to_native()
        )

        col_ordered = columns_from_list(df=df_out, columns="*", exclude=["ignore_*"])
        col_ordered.remove("Iteration")
        col_ordered = ["Iteration"] + col_ordered

        if print_table:
            stats_calc = StatCalculator()
            stats_calc.rounding.round_digits = 4
            stats_calc.rounding.round_all = True

            if print_by_variable:
                variable_list = (
                    nw.from_native(df_out)
                    .filter(
                        ~nw.col("Variable").is_null()
                        & (nw.col("ignore_min_#") == nw.col("ignore_#"))
                    )
                    .select("ignore_min_#", "Variable")
                    .unique()
                    .sort("ignore_min_#")["Variable"]
                    .to_list()
                )

                for vari in variable_list:
                    self.logging.info(f"\n\n{vari}")
                    stats_calc.df_estimates = (
                        nw.from_native(df_out)
                        .filter(nw.col("ignore_Variable") == vari)
                        .select(col_ordered)
                        .drop("Variable")
                        .filter(~nw.col("mean").is_null())
                        .to_native()
                    )
                    stats_calc.print(round_output=True, sub_log=self.logging)
            else:
                stats_calc.df_estimates = (
                    nw.from_native(df_out).select(col_ordered).to_native()
                )
                stats_calc.print(round_output=True, sub_log=self.logging)

            self.logging.info("\n\nFinal Estimates by Iteration")
            drop_list = ["#", "Imputed", "n"]
            #   Order-preserving filter (not list(set(...).intersection(...)),
            #   which would reorder based on Python's per-process string
            #   hash randomization).
            df_final_cols = set(
                nw.from_native(df_final).lazy().collect_schema().names()
            )
            drop_list = [c for c in drop_list if c in df_final_cols]

            stats_calc.df_estimates = (
                nw.from_native(df_final).select(col_ordered).to_native()
            )
            if len(drop_list):
                stats_calc.df_estimates = (
                    nw.from_native(stats_calc.df_estimates).drop(drop_list).to_native()
                )
            stats_calc.print(round_output=True, sub_log=self.logging)

        df_out = nw.from_native(df_out).select(col_ordered).to_native()
        df_final = nw.from_native(df_final).select(col_ordered).to_native()

        (
            nw.from_native(
                drb_round_table(nw.from_native(df_final).drop("Imputed").to_native())
            )
            .lazy()
            .collect()
            .write_csv(
                f"{self.parent.storage.path_model}/{self.number}.final_summary_stats.csv"
            )
        )

        df_out = concat_wrapper([df_out, df_final], how="diagonal")

        return df_out

    @property
    def paths_full(self) -> list[str]:
        paths = [f"{self.path_implicate}.srmi.implicate"]

        path_glob = f"{self.path_appended_stat}/*.parquet"
        paths.extend(glob(path_glob))

        return paths
