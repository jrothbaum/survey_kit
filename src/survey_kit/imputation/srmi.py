from __future__ import annotations
import copy
import os
import re
import time
import numpy as np
import polars as pl
import narwhals as nw
from narwhals.typing import IntoFrameT
import shutil
import random
import math
from pathlib import Path
from typing import TYPE_CHECKING

from ..utilities.inputs import create_folders_if_needed, list_input

from ..utilities.dataframe import (
    print_longer_table,
    safe_height,
    drop_if_exists,
    join_list,
    safe_columns,
    concat_wrapper,
    NarwhalsType,
    apply_expr,
    expression_kind,
)

from ..utilities.random import get_random_state, set_random_state, set_seed, RandomNumberGenerator
from ..utilities.dataframe_list import DataFrameList
from ..utilities.logging import fail

from ..orchestration.utilities import CallInputs
from ..orchestration.config import Config
from ..orchestration.from_python import FunctionFromPython
from ..orchestration.callers import run_function_list

from .utilities.progress import Console, Progress, elapsed
from .utilities.group_sets import group_columns, group_sets
from .utilities.tuning import load_tuned_params
from .utilities import tuning_jobs
from .utilities.cross_fit import fold_count
from .utilities.convergence_diagnostics import (
    convergence_table,
    convergence_long_table,
    calibrated_rhat_limit,
    drift,
    rhat,
)
from .utilities.quality_diagnostics import (
    observed_vs_imputed_long_table,
    density_long_table,
)
from .utilities.propensity_diagnostics import (
    fit_propensity,
    propensity_binned_table,
    propensity_residual_data,
)

#   SRMI modules
from .variable import Variable, default_parameters, yes_no_parameters
from . import groups as unit_groups
from .groups import Group
from .household import Household
from .selection import Selection
from .implicate import Implicate
from .impute import Impute
from . import add_variables, pre_check
from . import same_as as same_answers
from .imputer import Imputer, draws

from ..serializable import Serializable
from .. import logger

if TYPE_CHECKING:
    from .evaluation.validation import Validation

#   A file that marks a validation's folder, which the next one can replace
_IS_VALIDATION = "validation.txt"


class SRMI(Serializable):
    """
    Sequential Regression Multiple Imputation (SRMI) class for handling missing data imputation.

    This class manages the complete SRMI process including variable setup, model configuration,
    parallel execution, and result management across multiple implicates and iterations.

    Related settings are grouped into option objects (SRMI.Replication,
    SRMI.Parallel, SRMI.Storage, SRMI.Bootstrap, SRMI.Defaults); each is
    documented below. For a quick start without building Variables, see
    SRMI.simple_model().

    Parameters
    ----------
    df : IntoFrameT
        The data to impute, in any form narwhals supports (polars, pandas,
        pyarrow, DuckDB, ...). Results come back in the same form.
    variables : list[Variable]
        The variables to impute, in the order they are imputed. Each
        iteration runs the whole list. A variable with parent= must come
        after its parent.
    index : str | list[str], optional
        Columns that identify rows, used in logs and to join results back.
        They needn't be unique (a row number is always added). With groups,
        pass the unit and line columns, e.g. ["h_seq", "a_lineno"].
    weight : str, optional
        The survey weight, for every variable. By default unweighted.
    predictors : list[str], optional
        For add() and add_two_part(): columns that help predict every
        variable, such as age and education. By default None.
    modeltype : Variable.ModelType | SRMI.Imputer, optional
        The model for every variable that doesn't set its own. By default
        LightGBM for add() and add_two_part().
    parameters : dict, optional
        That model's settings, e.g. Parameters.LightGBM(...). By default its own.
    missing : expression, optional
        For add() and add_two_part(): rows where every variable is treated
        as missing, e.g. people whose whole interview was imputed.
    shared : str, optional
        For add_two_part(): a pair group, such as couples, to check for
        amounts its members often report identically (joint accounts).
    categorical : list[str], optional
        Columns that are categories without an order, such as region or
        occupation codes. Text already is. They're categories both when
        add() imputes them and when they predict other variables (in a list
        of predictors; a formula is used as you wrote it).
    ordered : dict[str, list] | list[str], optional
        Columns that are categories with an order, and the categories from
        lowest to highest: {"education": ["no degree", "high school",
        "college"], "health": None}. None is for the order of the numbers (or
        of an Enum), and a list of names is None for all of them. As
        predictors, trees use the order as a number, and a regression has a
        coefficient for each category. A category that isn't in either is an
        amount if it's a number.
    n_implicates, n_iterations, seed : optional
        How many imputations, how many passes through the variables for each
        (or an SRMI.Convergence, to run until they've converged), and the
        random seed. By default 5, 10 and none; see SRMI.Replication.
    path_model : str, optional
        The folder to save the run in; see storage.
    imputation_stats : list[str], optional
        Summary statistics saved for each imputed variable after each
        imputation (used by convergence()). By default n, n|notmissing,
        mean, std and their |not0 versions, among others.
    replication : SRMI.Replication, optional
        The same as n_implicates, n_iterations and seed, as one object.
    parallel : SRMI.Parallel | bool | CallInputs, optional
        How implicates run: True or False, a CallInputs such as
        CallInputs.budget(max_cpus=..., max_mem_in_mb=..., mem_per_job_mb=...),
        or an SRMI.Parallel. By default the implicates run in parallel,
        sharing the whole machine.
    storage : SRMI.Storage, optional
        Where the run is saved (path_model; ".srmi" is added), so it can
        be resumed with SRMI.load() and run() or extended with extend().
        Without a path_model, it's a temporary folder in
        config.path_temp_files, which is hard to resume and may be deleted
        after a week.
    bootstrap : SRMI.Bootstrap, optional
        The Bayesian bootstrap each implicate draws to carry parameter
        uncertainty. On by default.
    defaults : SRMI.Defaults, optional
        weight, predictors, modeltype and the others above, as one object,
        with the less common ones (model, selection, ...).
    groups : dict[str, SRMI.Group], optional
        Rows that belong together (households, couples, families). Each
        group adds features built from the other members' values
        ({group}_oth_{v}, {group}_tot_{v}, {group}_n_oth), and makes
        unit-level variables (Variable(unit=name)) and member-by-member
        draws possible. See the Households and Couples guide.
    household : SRMI.Household, optional
        Who lives together. Their answers help to predict each other's,
        and you can choose what else about them does. Makes the groups
        "hh" and "couple".
    auto_group_categoricals : bool, optional
        Use categories with few people in many of them, such as detailed
        occupations, as group_levels= in every model instead of as
        predictors. It's decided once, before the first iteration:
        categories without an order, with at least 20 that have fewer than
        100 people, and 5% of the people in those. Each one is a separate
        group: for nested ones, set group_levels= in add(). False leaves
        them as predictors. By default True.
    verbose : bool, optional
        Print everything the run logs, with summary tables for each variable.
        By default False: print the progress and any warnings, and save the
        rest in the run's logs folder, with summary tables for each iteration.

    Raises
    ------
    Exception
        If replication.n_implicates < 1 or replication.n_iterations < 1.

    Examples
    --------
    Basic usage:

    >>> srmi = SRMI(
    ...     df=data,
    ...     variables=[var1, var2],
    ...     replication=SRMI.Replication(n_implicates=5, n_iterations=10),
    ...     storage=SRMI.Storage(path_model="/path/to/model"),
    ... )
    >>> srmi.run()

    With parallel execution:

    >>> srmi = SRMI(
    ...     df=data,
    ...     variables=vars_list,
    ...     replication=SRMI.Replication(n_implicates=5, n_iterations=10),
    ...     parallel=True,
    ... )

    Capped at 8 GB, with each implicate allowed 2.5 GB (3 at a time):

    >>> srmi = SRMI(
    ...     df=data,
    ...     variables=vars_list,
    ...     parallel=CallInputs.budget(max_mem_in_mb=8000, mem_per_job_mb=2500),
    ... )
    """

    _save_suffix = "srmi"
    _save_exclude_items = ["implicates"]

    Group = Group
    Household = Household
    Imputer = Imputer

    class Convergence(Serializable):
        """
        Run until the implicates' chains have mixed, instead of a fixed
        number of iterations - pass as Replication(n_iterations=...), or
        n_iterations="auto" for the defaults.

        Each implicate is one chain. Every check_every iterations from
        min_iterations on, the rank-normalized split R-hat (Vehtari et al.
        2021, as SRMI.convergence() and mice's convergence() report) is
        computed over the second half of the iterations so far (the first
        half is warm-up), for the mean and sd of every numeric imputed
        variable's imputed values. The run stops when all are under
        rhat_limit, or at max_iterations, with a warning naming what
        hadn't mixed.

        Passing means no evidence the chains haven't mixed, not proof that
        they have - with a handful of implicates the check has limited
        power, hence a minimum. Needs at least 2 implicates (with 1, runs
        min_iterations and warns). Non-numeric imputed variables aren't
        monitored.
        """

        _save_suffix = "srmi.convergence"

        def __init__(
            self,
            min_iterations: int = 10,
            max_iterations: int = 50,
            rhat_limit: float | str = "calibrated",
            check_every: int = 5,
            alpha: float = 0.05,
        ):
            """
            Parameters
            ----------
            min_iterations : int, optional
                Iterations before the first check, by default 10. At least
                8, so the second half has enough draws to split.
            max_iterations : int, optional
                Stop here even if the check hasn't passed, by default 50.
            rhat_limit : float | str, optional
                A number (e.g. 1.1): every R-hat must be under it.
                "calibrated" (default): the limit perfectly mixed chains
                stay under, for all the statistics checked at once, with
                probability 1 - alpha, for this many implicates and
                iterations. With SRMI's short chains a fixed limit like 1.1
                is often exceeded by chance even by perfectly mixed chains
                (about half the time with 5 implicates at 10 iterations),
                so it would usually run to max_iterations.
            check_every : int, optional
                Iterations between checks, by default 5.
            alpha : float, optional
                For rhat_limit="calibrated": the chance perfectly mixed
                chains fail the check, by default 0.05.
            """
            if min_iterations < 8:
                raise ValueError(
                    f"Convergence(min_iterations={min_iterations}): needs at "
                    "least 8 - R-hat is computed on the second half of the "
                    "iterations, split in two."
                )
            if max_iterations < min_iterations:
                raise ValueError(
                    f"Convergence: max_iterations ({max_iterations}) is below "
                    f"min_iterations ({min_iterations})."
                )
            if check_every < 1:
                raise ValueError("Convergence: check_every must be at least 1.")
            if isinstance(rhat_limit, str):
                if rhat_limit != "calibrated":
                    raise ValueError(
                        f"Convergence(rhat_limit={rhat_limit!r}): use a number "
                        'or "calibrated".'
                    )
            elif not rhat_limit > 1:
                raise ValueError(
                    f"Convergence(rhat_limit={rhat_limit}): must be above 1."
                )
            if not 0 < alpha < 1:
                raise ValueError(f"Convergence(alpha={alpha}): must be in (0, 1).")

            self.min_iterations = min_iterations
            self.max_iterations = max_iterations
            self.rhat_limit = rhat_limit
            self.check_every = check_every
            self.alpha = alpha

    class Replication(Serializable):
        """How many implicates/iterations to run, and the base random seed."""

        _save_suffix = "srmi.replication"

        def __init__(
            self,
            n_implicates: int = 5,
            n_iterations: int | str | SRMI.Convergence = 10,
            seed: int = 0,
        ):
            """
            Parameters
            ----------
            n_implicates : int, optional
                Number of separate implicates to impute, by default 5
                (mice's own default m=5).
            n_iterations : int | str | SRMI.Convergence, optional
                Number of iterations in each implicate, by default 10.
                "auto" (= SRMI.Convergence()) or an SRMI.Convergence(...)
                runs until the implicates' chains have mixed instead - see
                SRMI.Convergence. Either way, SRMI.convergence() reports
                the diagnostics afterwards.
            seed : int, optional
                Random seed for replicability, by default 0 (no seed).
            """
            self.n_implicates = n_implicates
            self.seed = seed
            self._set_iterations(n_iterations)

        def _set_iterations(self, n_iterations) -> None:
            if isinstance(n_iterations, str):
                if n_iterations != "auto":
                    raise ValueError(
                        f"n_iterations={n_iterations!r}: use a number, "
                        '"auto", or SRMI.Convergence(...).'
                    )
                n_iterations = SRMI.Convergence()

            if isinstance(n_iterations, SRMI.Convergence):
                #   n_iterations is then the current target, raised as the
                #       run goes on; iterations_final once the check stops it
                self.convergence = n_iterations
                self.n_iterations = n_iterations.min_iterations
                self.iterations_final = False
            else:
                self.convergence = None
                self.n_iterations = n_iterations
                self.iterations_final = True

        def with_n_iterations(self, value: int | str | SRMI.Convergence) -> SRMI.Replication:
            new = self._with()
            new._set_iterations(value)
            return new

    class Parallel(Serializable):
        """Parallel execution settings for running implicates."""

        _save_suffix = "srmi.parallel"

        def __init__(
            self,
            enabled: bool = True,
            variables_per_job: int = 0,
            call_inputs: CallInputs | None = None,
            testing: bool = False,
            iterations_per_job: int = 0,
        ):
            """
            Parameters
            ----------
            enabled : bool, optional
                Run implicates in parallel, by default True.
            variables_per_job : int, optional
                Number of variables per parallel job (for memory management and to
                deal with memory leaks, if there are any), by default 0. Each
                job is then for one iteration.
            call_inputs : CallInputs | None, optional
                How to run the jobs, e.g. CallInputs.budget(max_mem_in_mb=...,
                mem_per_job_mb=...) to cap the run. By default None:
                CallInputs.budget(), the whole machine split evenly among the
                implicates, which all run at once. To choose the CPUs for
                each: CallInputs(n_cpu=...).
            testing : bool, optional
                Test parallel jobs without running them, by default False.
            iterations_per_job : int, optional
                Iterations each job (a new Python process) runs before
                another takes over. By default 0: one job for all of an
                implicate's iterations, which is fastest. If memory use grows
                during a long run, set it to 1 or more. The results are the
                same.
            """
            if iterations_per_job < 0:
                raise ValueError("Parallel(iterations_per_job=...): use 0 (all of them) or more")
            self.enabled = enabled
            self.iterations_per_job = iterations_per_job
            self.variables_per_job = variables_per_job
            self.call_inputs = call_inputs
            self.testing = testing

        @classmethod
        def from_setting(cls, parallel: SRMI.Parallel | bool | CallInputs | None) -> SRMI.Parallel:
            """SRMI(parallel=...): a Parallel, True/False, or a CallInputs to run with."""
            if isinstance(parallel, cls):
                return parallel
            if parallel is None:
                return cls()
            if isinstance(parallel, CallInputs):
                return cls(call_inputs=parallel)
            return cls(enabled=bool(parallel))

    class Storage(Serializable):
        """Where/how the imputation model's data and progress are saved."""

        _save_suffix = "srmi.storage"

        #   force_start is a one-time "wipe and restart" instruction for the
        #   construction call it's passed to - it must never be persisted, or
        #   replaying it via SRMI.load() (which reconstructs SRMI/Storage through
        #   this same __init__) would delete the very directory being loaded.
        _save_exclude_items = ["force_start"]

        def __init__(
            self,
            path_model: str = "",
            force_start: bool = False,
            save_every_variable: bool = False,
            save_every_iteration: bool = True,
        ):
            """
            Parameters
            ----------
            path_model : str, optional
                Directory to save model data and temporary files.
            force_start : bool, optional
                Delete any run already saved in path_model and start over. By
                default False: a folder with a saved run is an error.
                Not persisted - see _save_exclude_items above.
            save_every_variable : bool, optional
                Save data after each variable is imputed, by default False.
            save_every_iteration : bool, optional
                Save data after each iteration completes, by default True.
            """
            self.path_model = path_model
            self.force_start = force_start
            self.save_every_variable = save_every_variable
            self.save_every_iteration = save_every_iteration

    class Bootstrap(Serializable):
        """Bayesian Bootstrap settings for accounting for coefficient uncertainty."""

        _save_suffix = "srmi.bootstrap"

        def __init__(
            self,
            enabled: bool = True,
            index: list[str] | None = None,
        ):
            """
            Parameters
            ----------
            enabled : bool, optional
                Use Bayesian Bootstrap to account for uncertainty in coefficients,
                by default True.
            index : list, optional
                Index variables for resampling (i.e. if you want to resample by
                household, not person), by default None.
            """
            self.enabled = enabled
            self.index = index

    class Defaults(Serializable):
        """
        Fallback settings applied to each Variable added via AddVariable() when
        that Variable doesn't specify its own.
        """

        _save_suffix = "srmi.defaults"

        def __init__(
            self,
            weight: str = "",
            model: str | list = "",
            selection: Selection = None,
            preselection: Selection = None,
            modeltype: Variable.ModelType = None,
            parameters: dict = None,
            ordered_categorical: list[str] = None,
            predictors: list[str] | None = None,
            missing=None,
            shared: str | None = None,
            categorical: list[str] | None = None,
            ordered: dict[str, list | None] | list[str] | None = None,
        ):
            """
            Parameters
            ----------
            weight : str, optional
                The survey weight, by default "" (unweighted). There's one
                for the whole SRMI - every Variable is fit with it (or with
                the Bayesian bootstrap's perturbation of it); it isn't a
                per-Variable option.
            model : str | list, optional
                R string formula that is the default for the imputation.
            selection : Selection, optional
                Variable selection method used within the imputation (if any), by default None.
            preselection : Selection, optional
                Variable selection done before SRMI starts to pre-prune inputs, by default None.
            modeltype : Variable.ModelType | SRMI.Imputer, optional
                Imputation model type from the ModelType enumeration, by default None.
            parameters : dict, optional
                Model parameters dictionary, by default None.
            ordered_categorical : list, optional
                The old name of ordered.
            predictors : list[str], optional
                For SRMI.add() and add_two_part(): columns that help predict
                every variable, with the other added variables and the
                groups' columns. By default None.
            missing : expression, optional
                For SRMI.add() and add_two_part(): rows where every variable
                is treated as missing, e.g. people whose whole interview was
                imputed. By default None.
            shared : str, optional
                For SRMI.add_two_part(): the pair group to check for amounts
                its members often share. By default None.
            categorical, ordered : optional
                Which columns are categories. See SRMI.
            """
            self.categorical = categorical
            self.ordered = ordered if ordered is not None else ordered_categorical
            self.predictors = list(predictors) if predictors is not None else []
            self.missing = missing
            self.shared = shared
            self.weight = weight
            self.model = model

            if selection is None:
                selection = Selection(method=Selection.Method.No)
            self.selection = selection

            if preselection is None:
                preselection = Selection(method=Selection.Method.No)
            self.preselection = preselection

            self.modeltype = modeltype

            if parameters is None:
                parameters = {}
            self.parameters = parameters


    def __init__(
        self,
        df: IntoFrameT | None = None,
        variables: list[Variable] = None,
        index: list[str] = None,
        imputation_stats: list[str] | None = None,
        replication: SRMI.Replication = None,
        parallel: SRMI.Parallel | bool | CallInputs | None = None,
        storage: SRMI.Storage = None,
        bootstrap: SRMI.Bootstrap = None,
        defaults: SRMI.Defaults = None,
        groups: dict[str, Group] | None = None,
        *,
        weight: str | None = None,
        predictors: list[str] | None = None,
        modeltype: Variable.ModelType | None = None,
        parameters: dict | None = None,
        missing=None,
        shared: str | None = None,
        categorical: list[str] | None = None,
        ordered: dict[str, list | None] | list[str] | None = None,
        n_implicates: int | None = None,
        n_iterations: int | str | SRMI.Convergence | None = None,
        seed: int | None = None,
        path_model: str | None = None,
        household: Household | None = None,
        auto_group_categoricals: bool = True,
        verbose: bool = False,
    ):
        self.verbose = verbose
        self.auto_group_categoricals = auto_group_categoricals
        defaults = _options(
            SRMI.Defaults, "defaults", defaults, weight=weight, predictors=predictors,
            modeltype=modeltype, parameters=parameters, missing=missing, shared=shared,
            categorical=categorical, ordered=ordered,
        )
        replication = _options(
            SRMI.Replication, "replication", replication, n_implicates=n_implicates,
            n_iterations=n_iterations, seed=seed,
        )
        storage = _options(SRMI.Storage, "storage", storage, path_model=path_model)

        self.replication = replication if replication is not None else SRMI.Replication()
        self.groups = groups if groups is not None else {}
        if household is not None:
            made = household.groups()
            if both := [name for name in made if name in self.groups]:
                raise ValueError(f"SRMI: household= makes the groups {both}, so they can't be in groups= too")
            self.groups = {**made, **self.groups}
        self.parallel = SRMI.Parallel.from_setting(parallel)
        self.storage = storage if storage is not None else SRMI.Storage()
        self.bootstrap = bootstrap if bootstrap is not None else SRMI.Bootstrap()
        self.defaults = defaults if defaults is not None else SRMI.Defaults()
        #   n_iterations="auto"/SRMI.Convergence: every check's R-hats
        self.df_convergence_checks = None
        #   Run-level warnings (input checks, convergence) - see _warn and
        #       warnings(); each implicate keeps its own variables' warnings
        self.warning_records = []
        #   What simple_model() chose for each variable - see
        #       simple_model_summary()
        self.simple_model_records = []

        #   Error checking
        if self.replication.n_implicates < 1:
            fail(
                f"Must pass at least 1 implicate (passed {self.replication.n_implicates})",
                error=Exception,
            )

        if self.replication.n_iterations < 1:
            fail(
                f"Must pass at least 1 iteration (passed {self.replication.n_iterations})",
                error=Exception,
            )

        if index is None:
            index = []

        self.df = df
        if df is not None:
            self.nw_type = NarwhalsType(df)
            #   Run entirely in polars internally regardless of the
            #   caller's own backend (pandas/pyarrow/...) - self.nw_type
            #   above remembers that original backend so df_implicates/
            #   df_implicates_with_appended_cols/df_implicates_by_index
            #   can convert back to it when handing results out. Every
            #   NarwhalsType(df).to_polars()/.from_polars() round trip
            #   throughout impute.py's per-variable/iteration/implicate
            #   machinery is already a no-op once its input is already
            #   polars, so this one conversion is what makes all of
            #   those free instead of real conversions repeated on every
            #   call. Also incidentally fixes two pre-existing bugs
            #   below (the with_row_index() call on a non-unique custom
            #   index, and _find_nearest_neighbor_by()'s dict passed to
            #   from_polars() in impute.py) that only ever worked for a
            #   polars caller in the first place.
            self.df = self.nw_type.to_polars()
        else:
            self.nw_type = None

        if self.replication.seed > 0:
            set_seed(self.replication.seed)

        #   The index: the caller's columns (if any), which identify rows in
        #       logs (e.g. donors), plus a row number, which makes every
        #       merge back onto the data 1:1 whatever the caller's columns
        #       are. A copy - the caller's list isn't changed. self.df is
        #       already polars by this point (see above) - NOT self.nw_type's
        #       backend, which records the caller's original one for the
        #       final convert-back in df_implicates/etc.
        if type(index) is str:
            index = [index]
        self.index = [c for c in index if c != "___rownumber"] + ["___rownumber"]
        if self.df is not None:
            df_pl = nw.from_native(self.df).lazy().collect().to_native()
            if "___rownumber" in df_pl.columns:
                df_pl = df_pl.drop("___rownumber")
            self.df = df_pl.with_row_index(name="___rownumber")

        #   Made by household=, and {partner's column: the variable it's from}
        self.household_definition = household
        self.household_columns = []
        self.partner_columns = {}
        #   Household columns that can be missing for people who live without a partner or alone
        self.household_can_be_missing = []
        if household is not None:
            if self.df is None:
                raise ValueError("SRMI: household= needs df=")
            self.df = household.add_to(self.df)
            self.household_columns = household.columns()
            self.partner_columns = {household.partner_prefix + c: c for c in household.partner_in_every_model}
            if household.missing_value is None:
                self.household_can_be_missing = household.columns()

        if self.parallel.enabled and self.parallel.call_inputs is None:
            self.parallel.call_inputs = CallInputs.budget()

        self.imputation_stats = imputation_stats

        self.setup_complete = False

        #   No model path, use a temporary one (with temp, can't really continue)
        if self.storage.path_model == "":
            config = Config()
            if config.uses_default_temp_files and not config.require_path_temp_files:
                config.clean_temp_directory()
            self.storage.path_model = config.path_temp_with_random()

        #   For safety against accidental deletes, file path has .srmi suffix
        if not self.storage.path_model.endswith(".srmi"):
            self.storage.path_model = self.storage.path_model + ".srmi"

        #   Force start? - then delete any saved data. Otherwise a new run would
        #       return the saved one's values
        loading = self.storage.__dict__.pop("_loading", False)
        if os.path.isdir(self.storage.path_model) and self.storage.force_start:
            logger.info(f"Removing existing directory {self.storage.path_model}")
            shutil.rmtree(self.storage.path_model)
        elif not loading and os.path.isdir(f"{self.storage.path_model}/SRMI.{self._save_suffix}"):
            fail(
                f"{self.storage.path_model} already has a saved run. To replace it, use "
                "storage=SRMI.Storage(path_model=..., force_start=True)"
            )

        #   Columns add() and add_two_part() made, in imputation order
        self.added = []
        #   ...and the universes they were given (until run())
        self.universes = {}
        #   Universes that use imputed variables in other ways than a "yes": their column's name, and
        #       the imputed variables it uses (all) and the ones that are the same for everyone in it (same)
        self.universe_uses = {}
        #   ...and the expressions, until they're steps of the variables
        self.universe_steps = {}
        #   Which columns are categories: {name: the categories from lowest to
        #       highest, [] for numbers in their own order, or None if they
        #       don't have one}
        self.categories = {}
        #   ...and the orders that the data already has
        self.category_orders = {
            name: list(dtype.categories)
            for name, dtype in (nw.from_native(df).lazy().collect_schema().items() if df is not None else [])
            if dtype == nw.Enum
        }
        add_variables.define_categories(self, self.defaults.categorical, self.defaults.ordered)
        if self.groups and self.df is not None:
            columns = set(self.df.columns)
            if all(v in columns for g in self.groups.values() for v in g.sources):
                unit_groups.validate(self.df, self.groups)
                self.df = unit_groups.with_features(self.df, self.groups)
            else:
                #   Some are still to be added (checked in run())
                self.df = add_variables.with_group_index(self.df, self.groups)

        self.variables = []
        if variables is not None:
            for vari in variables:
                self.AddVariable(vari)

        self.implicates = []

        #   Defaults to false
        self.is_continuing_srmi = False
        self.continuing_cols = []
        #   load_to_continue_prior(append_to_original=): the prior run's
        #       path, the variables and their prefix
        self.append_to_original = None

    @classmethod
    def simple_model(
        cls,
        df: IntoFrameT,
        index: list[str] | str | None = None,
        variables_to_impute: list[str] | None = None,
        classes: dict[str, Variable.Class] | None = None,
        auto_binary: bool = True,
        ordered_categories: dict[str, list] | None = None,
        model: dict[Variable.Class, Variable.ModelType | tuple] | None = None,
        yn_pairs: dict[str, str] | None = None,
        exclude: dict[str, list[str]] | None = None,
        exclude_global: list[str] | None = None,
        categorical_predictors: list[str] | None = None,
        group_levels: list[str] | list[list[str]] | str | None = None,
        replication: SRMI.Replication = None,
        parallel: SRMI.Parallel | bool | CallInputs | None = None,
        storage: SRMI.Storage = None,
        bootstrap: SRMI.Bootstrap = None,
        auto_group_categoricals: bool = True,
        verbose: bool = False,
    ) -> SRMI:
        """
        Build an SRMI with a model picked for every column that has
        missing values - survey_kit's version of mice's `mice(data, m=5)`.

        It finds the columns to impute, decides whether each is binary,
        continuous or a category (text, or what you list in classes=), and
        picks a model for each (LightGBM, or a random forest for
        categories). The result is an ordinary
        SRMI: check its choices with simple_model_summary(), change
        anything on .variables, then call run(). For anything this
        doesn't cover, build the Variables yourself and pass them to
        SRMI(variables=[...]).

        Parameters
        ----------
        df : IntoFrameT
            The data to impute.
        index : list[str] | str | None, optional
            Same columns you'd pass to SRMI(index=...) directly (SRMI
            always adds a row number to them, so they needn't identify
            rows) - also auto-excluded from every variable's predictor
            list here. By default None.
        variables_to_impute : list[str] | None, optional
            Exactly which columns to impute - if given, no auto-
            discovery happens beyond this list (nothing else is scanned
            for missingness). If None (the default), every column
            (other than `index`) with any missing values is imputed.
        classes : dict[str, Variable.Class] | None, optional
            {var_name: Variable.Class} - declares a variable's
            statistical type explicitly. Any imputed variable NOT
            listed here gets auto-classified as binary (boolean dtype,
            or numeric with only 0/1 values present, see auto_binary),
            unordered_categorical (text) or continuous. Categories with
            an order, and categories stored as numbers, need an entry
            here: neither can be inferred from the data alone. By
            default None.
        auto_binary : bool, optional
            Whether an unclassified variable gets checked for binary-ness
            at all (see `classes`) - if False, every unclassified
            variable that isn't text defaults straight to continuous. By
            default True.
        ordered_categories : dict[str, list] | None, optional
            {var_name: [ordered levels]} - required for any variable
            classes declares ordered_categorical; raises a clear error
            if missing. By default None.
        model : dict[Variable.Class, Variable.ModelType | tuple] | None, optional
            Per-Class model override. A value can be a bare
            Variable.ModelType (uses a built-in sensible default
            Parameters for it) or a (ModelType, parameters_dict) tuple
            (uses your parameters exactly). Unlisted classes use the
            built-in defaults: LightGBM for binary/continuous,
            RandomForest-backed (Multinomial/OrderedCategorical's own
            default estimator) for both categorical classes. By default
            None.
        yn_pairs : dict[str, str] | None, optional
            {value_var: yn_var} - route this variable through
            Variable.two_part() (semicontinuous/hurdle imputation)
            instead of a plain single Variable; yn_var must already
            exist as a column in df. Processed regardless of whether
            variables_to_impute would otherwise have included
            value_var/yn_var. By default None.
        exclude : dict[str, list[str]] | None, optional
            {impute_var: [vars]} - predictor columns to exclude for
            just that one variable. By default None.
        exclude_global : list[str] | None, optional
            Columns never used as a predictor for ANY variable built
            here. By default None.
        categorical_predictors : list[str] | None, optional
            Categories stored as numbers, such as region codes, to treat
            as categorical wherever they're predictors. Text always is, so
            it needn't be listed - passed as categorical_feature=...
            for a native-categorical modeltype (LightGBM/XGBoost/
            CatBoost), or one-hot-encoded via a C(...) formula term
            otherwise (RandomForest/Multinomial/OrderedCategorical's
            default estimator/SklearnModel have no native categorical
            handling). By default None.
        group_levels : list[str] | list[list[str]] | str, optional
            Nested groups, from largest to smallest, or a list of separate
            sets of them (see add()).
            Passed as group_levels=[...] to every built variable whose
            modeltype supports it (all of the regressions, trees and category
            models). Also auto-folded into exclude_global, so it's never
            also used as an ordinary predictor. By default None.
        replication, parallel, storage, bootstrap : SRMI.Replication | SRMI.Parallel | SRMI.Storage | SRMI.Bootstrap, optional
            Same as passing these directly to SRMI(...) - unrelated to
            the auto-detection above. By default None (each group's own
            defaults).
        auto_group_categoricals, verbose
            See SRMI.

        Returns
        -------
        SRMI
            Constructed, not yet .run().
        """
        from .utilities.auto_detect import build_simple_model_variables

        #   The caller's library: build_simple_model_variables collects
        #       the data, and a collected DuckDB relation is a pyarrow table
        nw_type_input = NarwhalsType(df) if df is not None else None

        df, variables, decisions = build_simple_model_variables(
            df=df,
            index=index,
            variables_to_impute=variables_to_impute,
            classes=classes,
            auto_binary=auto_binary,
            ordered_categories=ordered_categories,
            model=model,
            yn_pairs=yn_pairs,
            exclude=exclude,
            exclude_global=exclude_global,
            categorical_predictors=categorical_predictors,
            group_levels=group_levels,
        )

        srmi = cls(
            df=df,
            variables=variables,
            index=index,
            replication=replication,
            parallel=parallel,
            storage=storage,
            bootstrap=bootstrap,
            auto_group_categoricals=auto_group_categoricals,
            verbose=verbose,
        )
        srmi.simple_model_records = decisions
        if nw_type_input is not None and srmi.nw_type is not None:
            #   Hand the implicates back in the caller's library
            srmi.nw_type = NarwhalsType(
                is_narwhals=nw_type_input.is_narwhals,
                is_lazy=nw_type_input.is_lazy,
                backend=nw_type_input.backend,
            )
        return srmi

    def AddVariable(self, variable: Variable) -> None:
        """
        Add a variable to the imputation model.

        This method validates the variable and applies default parameters
        from the SRMI instance if not specified in the variable.

        Parameters
        ----------
        variable : Variable
            The Variable instance to be added to the imputation sequence

        Notes
        -----
        - Applies SRMI-level defaults for weight, model, selection, etc.
        - Validates variable inputs and excludes the variable from its own
            (i.e. don't regress x on x)
        - Variables are processed in the order they are added
        """

        #   The survey weight is the SRMI's - one for every Variable
        variable.weight = self.defaults.weight

        str_override = ["model"]
        none_override = [
            "selection",
            "preselection",
            "modeltype",
            "parameters",
        ]

        for stri in str_override:
            if getattr(variable, stri) == "":
                setattr(variable, stri, getattr(self.defaults, stri))

        for obji in none_override:
            if getattr(variable, obji) is None:
                setattr(variable, obji, getattr(self.defaults, obji))

        if len(variable.parameters) == 0:
            #   The SRMI's, unless they're for another kind of model
            same_model = variable.modeltype is None or self.defaults.modeltype in (
                None,
                variable.modeltype,
            )
            if self.defaults.parameters and same_model:
                variable.parameters = self.defaults.parameters
            elif variable.modeltype is not None and variable.modelfunction is None:
                variable.parameters = default_parameters(
                    variable.modeltype, variable.impute_var
                )

        self._set_lightgbm_objective(variable)

        #   With group_levels the survey weight is also a predictor, as in
        #       mice: the group effects are fit unweighted (a weight inside a
        #       group would overstate how alike its members are - see
        #       Impute._fit_group_intercepts)
        weight = variable.weight
        if weight != "" and (variable.parameters or {}).get("group_levels"):
            if isinstance(variable.model, list):
                if weight not in variable.model:
                    variable.model = variable.model + [weight]
            elif isinstance(variable.model, str) and variable.model.strip() != "":
                if weight not in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", variable.model):
                    variable.model = f"{variable.model} + {weight}"

        self._set_universe(variable)

        #   Groups named by the variable must exist; a unit-level variable is
        #       fit and drawn on its group's representatives only
        unit = variable.unit
        within_unit = variable.within_unit
        for name in [unit] + ([within_unit] if isinstance(within_unit, str) else []):
            if name is not None and name not in self.groups:
                raise ValueError(
                    f"{variable.impute_var}: group {name!r} isn't in SRMI(groups=...)"
                )
        if unit is not None:
            representative = self.groups[unit].representative
            if representative is None:
                raise ValueError(
                    f"{variable.impute_var}: unit={unit!r} needs Group(representative=...)"
                )
            where = variable.sample.Where
            variable.sample.Where = (
                representative if where is None else (representative & where)
            )

        #   Remove the variable itself from its own model
        #       and any variables in variable.predictors.exclude
        variable.exclude_variables_from_models(df=self.df)

        #   Do some pre-checks to catch any errors that will stop things later
        variable.validate_inputs(df=self.df, added=self.variables)
        add_variables.check_category_model(self, variable)

        self.variables.append(variable)

    def add(
        self,
        name: str,
        value=None,
        missing=None,
        universe=None,
        unit: str | None = None,
        no_value=None,
        first_alone: bool = False,
        before: str | None = None,
        group_levels: list[str] | list[list[str]] | str | None = None,
        same_as: str | None = None,
        in_every_model: bool = True,
        partner_variables: list[str] | None = None,
        household_variables: list[str] | None = None,
        same_question: bool = True,
        **settings,
    ) -> SRMI:
        """
        Add one variable to impute: a y/n, a count or an amount, or a
        category if it's in SRMI(categorical=, ordered=). See add_category()
        for others.

        It's predicted from SRMI(predictors=...), every other added variable
        and the groups' columns. Variables are imputed in the order they're
        added. srmi.df and srmi.variables are updated right away, and can be
        changed until run(). Expressions can be polars or narwhals.

        Parameters
        ----------
        name : str
            The variable's name.
        value : expression, optional
            A recode that makes the variable from other columns, e.g.
            pl.col("ERN_YN") == 1. By default None: the variable is already
            the column called name.
        missing : expression, optional
            Where to impute it as well as where it's null, e.g. where the
            file's allocation flag is set. By default None.
        universe : expression, optional
            Who is in the universe: the name of a y/n, such as "worked" for
            hours, or any True/False expression, such as pl.col("age") >= 60,
            pl.col("worked") & (pl.col("age") >= 60) or
            ~pl.col("public_housing"). Variables in it that are imputed have
            to be added first. By default everyone.
        unit : str, optional
            The group it's collected for, e.g. the household: imputed on the
            group's representative and copied to every member. By default
            None (one value per row).
        no_value : optional
            What it is outside its universe. By default False for a y/n and
            0 for a number. A category or text with a universe needs one.
        first_alone : bool, optional
            Couples (or other groups) where more than one value is missing:
            draw the first person with a second model that doesn't use the
            others' values of this variable, rather than the last
            iteration's guesses at them. Everyone after sees the first's. It
            takes about twice as long, and hasn't been more accurate with a
            few iterations. By default False.
        before : str, optional
            Impute it before this variable, which was already added. By
            default after everything added so far.
        group_levels : list[str] | list[list[str]], optional
            Groups that matter for this variable, each with its own effect.
            Use it for groups with many values, which models hardly use
            otherwise. They're no longer in the list of predictors.

            Nested groups are one list, from largest to smallest:
            ["major_occupation", "occupation"]. Each occupation is in a major
            occupation, and small ones are pulled toward the one they're in.

            Separate groups are a list of lists, one for each kind of group:
            [["major_occupation", "occupation"], ["major_industry",
            "industry"]], or [["state"], ["occupation"]] without larger
            groups. Their effects are added together.

            One list is always nested, so ["industry", "occupation"] is an
            effect for each occupation in each industry, not one for
            occupation and another for industry.

            If the smallest group is imputed too, the larger ones follow it.
            For a y/n, the default model needs the optional polyagamma
            package (survey-kit[polyagamma]). By default None.
        same_as : str, optional
            A column with an answer that's often the same, such as the one
            from last year's survey. First, a model decides whether it's the
            same. If so, it's copied. If not, or if there's no other answer,
            the usual model imputes it, fit to everyone. A category that
            isn't the same is never given the other answer. If the other one
            is imputed as well, use same_as= for both. By default None.
        in_every_model : bool, optional
            Whether this variable helps predict all of the others. False for
            one with many small categories, such as an occupation: then it's
            only used where it's in group_levels=. By default True.
        partner_variables, household_variables : list[str], optional
            With household=, variables to have the partner's value of, or
            the total over the other household members (or one of its
            summaries=), in this one's model: partner_variables=["hours"]
            for earnings. For every model, see SRMI.Household(). By
            default None.
        same_question : bool, optional
            With household=, whether the partner's and other household
            members' answers to it help to predict it. By default True.
        **settings
            model=, modeltype=, parameters= (or anything else Variable()
            takes) for this variable, instead of the SRMI's.

        Returns
        -------
        SRMI
            This SRMI.

        Examples
        --------
        >>> c = pl.col
        >>> srmi = SRMI(
        ...     df,
        ...     index="person_id",
        ...     weight="weight",
        ...     predictors=["age", "sex", "education"],
        ... )
        >>> srmi.add_two_part("earnings", yn_var="worked", missing=c("earnings_flag") > 0)
        >>> srmi.add("hours", universe="worked", missing=c("hours_flag") > 0)
        >>> srmi.add_two_part("pension", yn_var="has_pension", universe=c("age") >= 60)
        >>> srmi.run()
        """
        if name in self.categories and "modeltype" not in settings:
            return self.add_category(
                name, value=value, missing=missing, universe=universe, unit=unit, no_value=no_value,
                first_alone=first_alone, before=before, group_levels=group_levels, same_as=same_as,
                in_every_model=in_every_model, partner_variables=partner_variables,
                household_variables=household_variables, same_question=same_question, **settings,
            )
        with add_variables.unchanged_if_it_fails(self):
            settings = add_variables.with_group_levels(self, name, group_levels, settings)
            add_variables.add(
                self, name, value, missing, universe, unit, no_value, first_alone, before, settings, same_as,
            )
            add_variables.set_in_every_model(self, name, in_every_model)
            add_variables.set_household(
                self, [name], partner_variables, household_variables, same_question, settings
            )
        return self

    def add_category(
        self,
        name: str,
        ordered: bool | None = None,
        categories: list | None = None,
        steps: list | None = None,
        split_within: bool = False,
        value=None,
        missing=None,
        universe=None,
        unit: str | None = None,
        no_value=None,
        first_alone: bool = False,
        before: str | None = None,
        group_levels: list[str] | list[list[str]] | str | None = None,
        same_as: str | None = None,
        in_every_model: bool = True,
        partner_variables: list[str] | None = None,
        household_variables: list[str] | None = None,
        same_question: bool = True,
        **settings,
    ) -> SRMI:
        """
        Add a category to impute, such as marital status or occupation, as
        text or as number codes. What's imputed is always the answer of
        someone in the data.

        add() does the same for a variable in SRMI(categorical=, ordered=).
        This is for one that isn't there, to change what it says, or for
        steps=. In the models of the other variables it's a category too, as
        it would be from SRMI().

        Parameters
        ----------
        name : str
            The variable's name.
        ordered : bool, optional
            Whether the categories have an order, such as education's. If
            so, it's imputed with OrderedCategorical, otherwise with
            Multinomial. By default what SRMI() says, or False.
        categories : list, optional
            With ordered=True, all of the categories from lowest to
            highest. Needed for text. By default the order of the numbers
            (or of an Enum or an ordered pandas category).
        steps : list, optional
            Impute it in steps, with expressions of the variable itself,
            each a y/n or a category: [pl.col("education") >= 39,
            pl.col("education") >= 43] is "finished high school?" and then,
            for those who did, "finished college?". Each step is a model of
            its own, for the people it can still make a difference for. By
            default None, one model for all of the categories. With an
            order, steps that are all y/n's use LightGBM, like any other
            y/n. For the forest instead, pass modeltype=OrderedCategorical.
        split_within : bool, optional
            With steps=, more than one category can be left at the end (a
            bachelor's or a doctorate). By default False: it's the category
            of the donor from the last step. True fits another model within
            each group to choose.
        value, missing, universe, unit, first_alone, before, group_levels, same_as, in_every_model
            As for add().
        partner_variables, household_variables, same_question
            As for add().
        no_value : optional
            What it is for people outside its universe, e.g. "" or -1.
            Needed with universe=.
        **settings
            model=, modeltype=, parameters= (or anything else Variable()
            takes) for this variable. modeltype= has to be one that imputes
            categories: Multinomial, OrderedCategorical, HotDeck, StatMatch
            or your own model. Or LightGBM, for the steps= of an ordered one.

        Returns
        -------
        SRMI
            This SRMI.

        Examples
        --------
        >>> srmi.add_category("marital")
        >>> srmi.add_category("health", ordered=True, categories=["poor", "fair", "good", "excellent"])
        >>> srmi.add_category(
        ...     "occupation", universe="worked", no_value=-1, steps=[pl.col("occupation") // 1000]
        ... )
        """
        with add_variables.unchanged_if_it_fails(self):
            add_variables.add_category(
                self, name, ordered, categories, steps, split_within, value, missing, universe, unit, no_value,
                first_alone, before, group_levels, settings, same_as,
            )
            add_variables.set_in_every_model(self, name, in_every_model)
            add_variables.set_household(
                self, [name], partner_variables, household_variables, same_question, settings
            )
        return self

    def add_two_part(
        self,
        name: str,
        yn_var: str,
        value=None,
        yn=None,
        missing=None,
        yn_missing=None,
        universe=None,
        unit: str | None = None,
        shared: str | None = None,
        first_alone: bool = False,
        before: str | None = None,
        transforms: Variable.Transforms | None = None,
        group_levels: list[str] | list[list[str]] | str | None = None,
        partner_variables: list[str] | None = None,
        household_variables: list[str] | None = None,
        same_question: bool = True,
        **settings,
    ) -> SRMI:
        """
        Add an amount that many people don't have, as two variables: receipt
        (y/n), and the amount among recipients. See add().

        Parameters
        ----------
        name : str
            The amount's name.
        yn_var : str
            The y/n's name.
        value, yn : expression, optional
            Recodes that make each from other columns. By default, the
            columns called name and yn_var. Without a y/n column, receipt is
            any amount but 0.
        missing, yn_missing : expression, optional
            Where to impute the amount and the y/n as well as where they're
            null, e.g. from their allocation flags. A missing y/n makes the
            amount missing too. By default None.
        universe, unit
            As for add(). Outside the universe it's a "no" and 0.
        shared : str, optional
            A pair group, such as couples: if its members often report the
            same amount (joint accounts), impute "is it the same as the
            partner's?" and then the amount if not. By default
            SRMI(shared=...).
        first_alone : bool, optional
            As for add(), for the amount. (Shared amounts always do this.)
        before : str, optional
            As for add().
        transforms : Variable.Transforms, optional
            Your own steps, expressions or functions, for the two together:
            pre runs before the y/n is imputed, and post after the amount
            is. By default None.
        group_levels : list[str] | list[list[str]], optional
            As for add(), for the amount. For the y/n as well, use
            yn_parameters=Parameters.LightGBM(group_levels=...).
        partner_variables, household_variables, same_question
            As for add(), for both.
        **settings
            model=, modeltype=, parameters= (or anything else
            Variable.two_part() takes) for this variable, instead of the
            SRMI's.

        Returns
        -------
        SRMI
            This SRMI.
        """
        with add_variables.unchanged_if_it_fails(self):
            add_variables.add_two_part(
                self, name, yn_var, value, yn, missing, yn_missing, universe, unit, shared,
                first_alone, before, transforms, group_levels, settings,
            )
            add_variables.set_household(
                self, [yn_var, name], partner_variables, household_variables, same_question, settings
            )
        return self

    def _set_lightgbm_objective(self, variable: Variable) -> None:
        """A True/False column gets a y/n (binary) LightGBM model, unless an objective is set."""
        parameters = variable.parameters or {}
        if (
            variable.modeltype != Variable.ModelType.LightGBM
            or parameters.get("quantiles")
            or "objective" in (parameters.get("parameters") or {})
            or self.df is None
        ):
            return
        schema = nw.from_native(self.df).lazy().collect_schema()
        if schema.get(variable.impute_var) == nw.Boolean:
            #   A copy: SRMI.Defaults' parameters are every variable's
            variable.parameters = yes_no_parameters(variable.modeltype, parameters)

    def _set_universe(self, variable: Variable) -> None:
        """Variable(parent=...): restrict to the parent's "yes", force no_value elsewhere."""
        var = variable.impute_var
        for added in self.variables:
            if added.parent == var:
                raise ValueError(
                    f"{added.impute_var} is imputed before its parent {var} - "
                    "add the parent first"
                )
        parent = variable.parent
        if parent is None or variable._universe_set:
            return
        dtype = nw.from_native(self.df).lazy().collect_schema()[var]
        no_value = variable.no_value
        if no_value is None:
            if dtype == nw.Boolean:
                no_value = False
            elif dtype.is_numeric():
                no_value = 0
            else:
                raise ValueError(f"{var}: Variable(parent=...) needs no_value for a {dtype} column")
        is_yes = nw.col(parent).cast(nw.Boolean)
        where = variable.sample.Where
        variable.sample.Where = is_yes if where is None else (is_yes & where)
        variable.transforms.pre.insert(
            0,
            Variable.PrePost.NarwhalsExpression(
                nw.when(~is_yes)
                .then(nw.lit(no_value))
                .otherwise(nw.col(var))
                .cast(dtype)
                .alias(var)
            ),
        )
        if (universe := self.universe_steps.get(parent)) is not None:
            #   Who's in it now
            step = Variable.PrePost.NarwhalsExpression
            if expression_kind(universe) == "polars":
                step = Variable.PrePost.PolarsExpression
            variable.transforms.pre.insert(0, step(universe.fill_null(False).alias(parent)))
        variable._universe_set = True

    def _universe_ancestors(self, name: str, same: bool = False) -> list[str]:
        """
        The imputed variables that decide whether name is asked. same: only the
        ones that are the same for everyone it's asked of.
        """
        parents = {v.impute_var: v.parent for v in self.variables}
        uses = self.universe_uses
        out, to_do = [], [name]
        while to_do:
            parent = parents.get(to_do.pop())
            if parent is None:
                continue
            above = uses[parent]["same" if same else "all"] if parent in uses else [parent]
            new = [v for v in above if v not in out]
            out.extend(new)
            #   (same already has the ones above it)
            if not (same and parent in uses):
                to_do.extend(new)
        return out

    def _exclude_universe_relatives(self, donate: bool = True) -> None:
        """
        Drop each variable's ancestors and descendants (by parent) from its
        predictors and, with donate, set up _donate_follow_ups().
        """
        ancestors = {v.impute_var: self._universe_ancestors(v.impute_var) for v in self.variables}

        for variable in self.variables:
            var = variable.impute_var
            follow_ups = [child for child, above in ancestors.items() if var in above]
            variable.asked_after = follow_ups
            related = self._universe_ancestors(var, same=True) + follow_ups
            if related:
                if donate:
                    logger.info(f"     {var}: excluding universe relatives {related}")
                variable.exclude_variables_from_models(
                    df=self.df, additional_exclude=related
                )
        if not donate:
            return
        for variable in self.variables:
            self._donate_follow_ups(
                variable,
                {
                    v.impute_var: v.imputation_flag
                    for v in self.variables
                    if variable.impute_var in ancestors[v.impute_var]
                    and v.sample.bimpute_if_missing
                    and v.unit == variable.unit
                    and not v.impute_var.startswith("___")
                },
            )

    def _donate_follow_ups(self, variable: Variable, follow_ups: dict[str, str]) -> None:
        """
        Someone drawn as a "yes" who was a "no" in the last iteration still has
        the "no" value of every follow-up (0 hours), and the other way around for
        what's only asked after a "no". The first follow-up's
        model would read the others' as answers, so they come from the y/n's
        donor until each one's own model draws it. follow_ups: {name: the
        column that says where it's imputed}.
        """
        parameters = variable.parameters or {}
        donated = parameters.get("donate_list") or []
        follow_ups = {v: flag for v, flag in follow_ups.items() if v not in donated}
        if not follow_ups:
            return
        if not add_variables.has_donors(variable):
            if len(follow_ups) + len(donated) > 1 and draws(variable.modeltype):
                self._warn(
                    f"{variable.impute_var}: {variable.modeltype.name} makes its own draws, so there is "
                    f'no donor. Someone who changes to a yes starts with the "no" values of '
                    f"{', '.join(follow_ups)} until they're imputed, which can bias them",
                    variable=variable.impute_var,
                )
            elif len(follow_ups) + len(donated) > 1:
                self._warn(
                    f"{variable.impute_var} is drawn without a donor, so someone who changes to "
                    f"a yes starts with the no values of {list(follow_ups)}, which biases them. "
                    "Use error=Parameters.ErrorDraw.pmm",
                    variable=variable.impute_var,
                )
            return
        #   (a copy: the parameters can be shared with other variables)
        #   A donor's occupation comes with the donor's major group (for group_levels=)
        larger = {
            group: v.impute_var
            for v in self.variables
            if v.impute_var in follow_ups
            for group in v.group_lookup
            if group not in donated and group not in follow_ups
        }
        variable.parameters = {**parameters, "donate_list": [*donated, *follow_ups, *larger]}
        variable.follow_ups = follow_ups
        variable.donated_groups = larger
        variable.group_refresh = [*variable.group_refresh, *follow_ups]

    def pre_check(self, threshold: float = pre_check.THRESHOLD) -> pl.DataFrame:
        """
        Look for predictors that could cause problems, before run().

        - Predictors that (nearly) perfectly predict a variable. They could be
          a sign of a modeling issue, such as follow-up questions added without
          a universe= (hours in the model for whether someone worked) or a
          column calculated from the variable.
        - Categories with few people in many of them, such as detailed
          occupations. A model can mistake chance differences between them for
          real ones, which weakens the variable's other relationships. They do
          better in group_levels=.
        - With SRMI.Household, a partner who wasn't asked a yes/no looks like
          one who said no. If people's own answers differ between the two, it
          suggests what to add to that variable's model.

        Call it after adding the variables. It doesn't change the SRMI, so you
        can fix what it finds and call it again.

        Parameters
        ----------
        threshold : float, optional
            What counts as almost perfectly: the AUC for a y/n or a category,
            and the R2 for a number. By default 0.9.

        Returns
        -------
        pl.DataFrame
            One row for each possible problem: variable, predictors (the
            ones behind it) and message. Empty if nothing was found.

        Examples
        --------
        >>> srmi.add("worked")
        >>> srmi.add("hours")
        >>> srmi.pre_check()    # hours gives worked away: it needs universe="worked"
        """
        #   The models as run() would set them up, on a copy
        srmi = copy.copy(self)
        srmi.warning_records = []
        srmi.variables = [copy.copy(v) for v in self.variables]
        for variable in srmi.variables:
            variable.model = copy.copy(variable.model)
            variable.parameters = copy.copy(variable.parameters)
        add_variables.finish(srmi)
        srmi._exclude_universe_relatives(donate=False)

        found, failed = pre_check.find(
            srmi, predictors_of=lambda variable: _model_predictors(variable)[0], threshold=threshold
        )
        records = pre_check.messages(found) + [
            dict(variable=name, predictors=[], message=f"The check of {name} didn't finish - see the log")
            for name in failed
        ]
        records += pre_check.others_not_asked(
            srmi, predictors_of=lambda variable: _model_predictors(variable)[0], universes=self.universes
        )
        for record in records:
            if self.simple_model_records and record["predictors"]:
                record["message"] += (
                    " (simple_model() has no universe=: use yn_pairs= or exclude=, or build it with SRMI() and add().)"
                )
            logger.warning(record["message"])

        small = pre_check.small_categories(srmi, predictors_of=lambda variable: _model_predictors(variable)[0])
        records += small
        #   (often the same ones for most of the variables, so they're logged together)
        for message, names in pre_check.by_message(small).items():
            logger.warning(f"{message} It's in the models for {', '.join(names)}.")
        if not records:
            logger.info("pre_check: no problems found")
        return pl.DataFrame(
            records, schema={"variable": pl.String, "predictors": pl.List(pl.String), "message": pl.String}
        )

    def validate(
        self,
        hide_share: float | None = None,
        hide_where=None,
        sample_share: float = 1.0,
        n_implicates: int | None = None,
        n_iterations: int | str | SRMI.Convergence | None = None,
        path_model: str | None = None,
    ) -> Validation:
        """
        Check the imputation on answers you know: hide some that were
        reported, impute them, and compare the two.

        Call it instead of run(), or before it, once you've added the
        variables. It imputes a copy, with the same models, and doesn't change
        this SRMI. The hidden people's answers to every variable are treated as
        missing, so nobody's imputed from them either.

        A predictor that you calculated from an answer before adding the
        variable, such as a total, still has the hidden answer in it. And the
        people who really didn't answer can differ from the ones who did in
        ways that this doesn't show.

        Parameters
        ----------
        hide_share : float, optional
            Hide the answers of this share of rows, chosen at random: whole
            households with household= (or whole groups, with groups= or
            Bootstrap(index=)). By default 0.2, without hide_where=.
        hide_where : expression, optional
            Hide the answers of these rows, such as pl.col("state") == 6: how
            well would they be imputed if none of them had answered? It can
            use the imputed variables too, such as pl.col("earnings") >
            100_000. A True/False column's name works as well. Use this or
            hide_share, not both.
        sample_share : float, optional
            Use a random share of the data (whole households, as for
            hide_share), for a faster check. By default 1, all of it.
        n_implicates, n_iterations : optional
            By default the same as run() would use. Coverage needs at least
            two implicates, and is more precise with five or more.
        path_model : str, optional
            The folder to save the run in. By default this SRMI's, with
            .validation at the end. A validation that's already there is
            replaced.

        Returns
        -------
        Validation
            summary has a row for each variable, with its bias and coverage,
            and estimates has every estimate behind them. compare() does the
            same for statistics of yours.

        Examples
        --------
        >>> check = srmi.validate(hide_share=0.2, n_iterations=5)
        >>> check.summary
        >>> srmi.run()
        """
        from .evaluation.validation import validate

        state = get_random_state()
        try:
            if self.replication.seed > 0:
                set_seed(self.replication.seed)
            return validate(self, hide_share, hide_where, sample_share, n_implicates, n_iterations, path_model)
        finally:
            #   (so that run() does what it would have without this)
            set_random_state(state)

    def _clear_validation(self) -> None:
        """Delete an earlier validation in this one's folder."""
        path = self.storage.path_model
        if not os.path.isdir(path):
            return
        if os.path.isdir(f"{path}/SRMI.{self._save_suffix}") and not os.path.isfile(f"{path}/{_IS_VALIDATION}"):
            fail(f"validate(): {path} has a saved run that isn't a validation. Use another path_model=")
        shutil.rmtree(path)

    def run(self) -> None:
        """
        Execute the SRMI imputation process.

        Orchestrates the complete imputation workflow including initialization,
        preprocessing, and execution in parallel or sequential mode.

        Notes
        -----
        The method performs these steps:
        1. Creates folders and initializes implicates to be run
        2. Preprocesses data (variable selection, hyperparameter tuning)
        3. Runs imputation in parallel or sequential mode
        4. Saves results and statistics

        For parallel execution, creates job files for each iteration and variable subset.
        For sequential execution, runs each implicate directly.
        """

        #   Create folder if needed
        create_folders_if_needed([self.storage.path_model, self.path_logs], quietly=True)
        start = time.time()
        logger.info(
            f"Imputing {len(self.variables)} variable(s): {self.replication.n_implicates} implicates, "
            f"{self.replication.n_iterations} iterations. The logs are in {self.path_logs}"
        )

        with self._console() as console:
            self._set_up(console)

        convergence = self.replication.convergence
        if (
            convergence is not None
            and not self.replication.iterations_final
            and self.replication.n_implicates < 2
        ):
            self._warn(
                "n_iterations='auto'/SRMI.Convergence needs at least 2 implicates "
                "(each is one chain) - running min_iterations="
                f"{convergence.min_iterations} without a convergence check."
            )
            self.replication.iterations_final = True
            self.save()

        self._run_iterations(first_iteration=1)

        if convergence is not None and not self.replication.iterations_final:
            self._run_until_converged()

        #   (self.df keeps the missing flags, so the run can be extended;
        #       df_implicates drops them)
        self._finished(start)

    def _set_up(self, console: Console) -> None:
        """Create or load the implicates, and for a new run, finish and save the models."""
        #   Create/Load the implicates
        n_before = len(self.implicates)
        if not self.setup_complete:
            #   (what add(same_as=) imputes is part of each implicate's data)
            same_answers.prepare(self)
        self._initialize_implicates()

        if not self.setup_complete:
            #   Save the initial input data

            add_variables.finish(self)

            #   Do we need to create any missing flags for bimpute_if_missing
            missing_cols = []

            var_index = 0
            for vari in self.variables:
                var_index += 1

                impute_flag = f"___imp_missing_{vari.impute_var}_{var_index}"
                vari.imputation_flag = impute_flag
                if vari.sample.bimpute_if_missing:
                    missing_expr = (
                        nw.col(vari.impute_var)
                        .is_null()
                        .cast(nw.Boolean)
                        .alias(impute_flag)
                    )

                    missing_cols.append(missing_expr)

                    vari.where_impute_add_flag(impute_flag)

            if len(missing_cols) > 0:
                self.df = nw.from_native(self.df).with_columns(missing_cols).to_native()
            add_variables.add_steps(self)
            self._exclude_universe_relatives()
            add_variables.use_others_as_needed(self)
            self._preprocess(console)

            #   Done, save the srmi information
            self.setup_complete = True
            self.save()
        elif len(self.implicates) > n_before:
            #   Implicates were added: parallel jobs read how many from disk
            self.save()

    def extend(self, n_iterations: int) -> None:
        """
        Run a finished SRMI on to n_iterations in all, e.g. when
        convergence() or plot_convergence() shows the chains still
        trending. Each implicate continues from its state before its
        finalize hooks, which run again at the new last iteration, with the
        same settings and its seeds carried on, so the result matches a
        run of n_iterations from the start. Works on a run in memory or
        one loaded with SRMI.load().
        """
        done = self.replication.n_iterations
        if not self.complete:
            raise ValueError("SRMI.extend() is for a finished run - run() continues an unfinished one.")
        if n_iterations <= done:
            raise ValueError(f"SRMI.extend({n_iterations}): the run already has {done} iterations.")

        if any(impi.df_unfinalized is None for impi in self.implicates):
            raise ValueError(
                "SRMI.extend(): this run was saved without its state before the "
                "finalize hooks (an older survey_kit) - rerun it to extend it."
            )

        #   Each implicate restores its pre-finalize state when it runs
        logger.info(f"Extending the SRMI run from {done} to {n_iterations} iterations")
        create_folders_if_needed(self.path_logs, quietly=True)
        start = time.time()
        self._run_to(n_iterations, final=True, first_iteration=done + 1)
        self._finished(start)

    @property
    def path_logs(self) -> str:
        """The folder with the run's logs: run.log, and one folder for each implicate."""
        return f"{self.storage.path_model}/logs"

    def _console(self) -> Console:
        #   (getattr: runs saved before verbose)
        return Console(self.verbose, path_log=f"{self.path_logs}/run.log")

    def _finished(self, start: float) -> None:
        """The end of a run: what was imputed (unless verbose), and any warnings."""
        if not self.verbose and not self.parallel.testing:
            logger.info(f"Finished in {elapsed(time.time() - start)}")
            table = self._imputed_means()
            if table is not None:
                logger.info("Average of the imputed values, and its range across the completed files:")
                logger.info(table)
        self._replay_warnings()
        if self.append_to_original and self.complete:
            self._append_to_original()

    def _append_to_original(self) -> None:
        """Save a continued run's variables with the implicates of the run that it continued."""
        path, columns, prefix = (self.append_to_original[k] for k in ["path", "columns", "prefix"])
        original = SRMI.load(path)
        data = [impi.df_full(drop_flags=True) for impi in self.implicates]
        if missing := [c for c in columns if c not in safe_columns(data[0])]:
            fail(
                f"append_to_original={columns}: {missing} isn't in the continued run, which is finished and saved in "
                f"{self.storage.path_model}. Nothing was added to {path}"
            )
        for impi, df in zip(original.implicates, data):
            impi.save_appended_cols_to_implicate(df=df, columns=columns, name=prefix)
        names = ", ".join(f"{prefix}_{c.removeprefix(f'{prefix}_')}" for c in columns)
        logger.info(f"Saved with the implicates in {path}: {names}")

    def _imputed_means(self, max_variables: int = 25) -> str | None:
        """The mean of each numeric variable's imputed values, over implicates (None if there are too many)."""
        def show(value: float) -> str:
            return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.4g}"

        rows = []
        for variable in dict.fromkeys(v.impute_var for v in self.variables):
            if variable.startswith("___"):
                continue
            means = []
            for impi in self.implicates:
                by_iteration = {int(k): v for k, v in impi.chain_mean.get(variable, {}).items()}
                last = by_iteration.get(self.replication.n_iterations)
                if last is not None:
                    means.append(last)
            if means:
                rows.append((variable, show(np.mean(means)), f"{show(min(means))} to {show(max(means))}"))
        if not rows or len(rows) > max_variables:
            return None
        width = max(len(name) for name, _, _ in rows)
        return "\n".join(f"  {name:<{width}}  {mean:>12}   ({spread})" for name, mean, spread in rows)

    def _run_to(self, n_iterations: int, final: bool, first_iteration: int) -> None:
        """
        Set the iteration target (final or not), save it - parallel jobs
        read it from disk - and run the implicates from first_iteration.
        """
        self.replication.n_iterations = n_iterations
        self.replication.iterations_final = final
        self.save()
        self._run_iterations(first_iteration=first_iteration)

    def _run_iterations(self, first_iteration: int = 1) -> None:
        """
        Run every implicate through iteration replication.n_iterations
        (iterations already done are skipped). Parallel jobs are only set
        up from first_iteration on.
        """
        n_iterations = self.replication.n_iterations
        with self._console() as console:
            progress = Progress(console, [impi.path_logs for impi in self.implicates], n_iterations)
            if not self.parallel.enabled:
                #   Just run it
                for impi in self.implicates:
                    impi.run(progress=progress.update)
                return

            #   Set up jobs to run the implicates in parallel
            variables_per_job = self.parallel.variables_per_job
            iterations_per_job = self.parallel.iterations_per_job or n_iterations
            if variables_per_job > 0:
                iterations_per_job = 1
            n_jobs_per_loop = (
                math.ceil(len(self.variables) / variables_per_job) if variables_per_job > 0 else 1
            )

            f_implicates = []
            for impi in self.implicates:
                previous = None
                for iterationi in range(first_iteration, n_iterations + 1, iterations_per_job):
                    for sub_job in range(n_jobs_per_loop):
                        variable_start = 0
                        variable_end = 0
                        if variables_per_job > 0:
                            variable_start = sub_job * variables_per_job + 1
                            variable_end = variable_start + variables_per_job - 1

                        #   Dummy inputs and outputs to order an implicate's jobs properly
                        output = f"{self.path_logs}/iteration_{impi}_{iterationi}_{sub_job}.log"
                        f_implicates.append(
                            FunctionFromPython(
                                function=run_implicate_async,
                                parameters={
                                    "path_model": Path(self.storage.path_model).as_posix(),
                                    "implicate": impi.number,
                                    "iteration": iterationi,
                                    "variable_start": variable_start,
                                    "variable_end": variable_end,
                                    "iteration_end": min(
                                        iterationi + iterations_per_job - 1, n_iterations
                                    ),
                                },
                                inputs=[previous] if previous is not None else [],
                                outputs=[output],
                            )
                        )
                        previous = output

            run_function_list(
                function_list=f_implicates,
                call_input=self.parallel.call_inputs,
                run_all=True,
                testing=self.parallel.testing,
                function_check_every=progress.update,
                params_check_every={},
            )

            #   The jobs ran (and saved) in other processes - reload
            self.implicates = []
            for number in range(1, self.replication.n_implicates + 1):
                impi = Implicate(parent=self, number=number, load=True)
                impi.parent = self
                self.implicates.append(impi)
            if not self.parallel.testing:
                self._raise_if_failed(f_implicates)

    def _raise_if_failed(self, jobs: list) -> None:
        """
        An error if a parallel job failed: its implicate stopped there, with
        values still missing. (Not in parallel, the error stops the run itself.)
        """
        final = self.replication.iterations_final
        unfinished = [
            impi.number
            for impi in self.implicates
            if not impi.status_iteration_complete
            or impi.status_iteration < self.replication.n_iterations
            or (final and impi.df_unfinalized is None)
        ]
        if not unfinished:
            return
        lines = []
        for number in unfinished:
            lines.append(f"  Implicate {number}: didn't finish")
            for job in jobs:
                text = f"{job.call_status.stderr or ''}\n{job.call_status.log or ''}"
                #   The error itself, not the traceback above it
                error = re.findall(r"^(?:KILLED: .+|[\w.]*(?:Error|Exception)\b.*)$", text, re.MULTILINE)
                if job.parameters["implicate"] == number and error:
                    variable = re.findall(r"^\s*Name:\s+(\S+)", text, re.MULTILINE)
                    iteration = re.findall(r"^\s*Variable:\s+(\d+)\.\d+", text, re.MULTILINE)
                    where = f"iteration {iteration[-1] if iteration else job.parameters['iteration']}" + (
                        f", {variable[-1]}" if variable else ""
                    )
                    lines[-1] = f"  Implicate {number} ({where}): {error[-1]}"
                    break
        fail(
            f"The imputation failed for {len(unfinished)} of {self.replication.n_implicates} implicates:\n"
            + "\n".join(lines)
            + f"\nThe logs are in {self.path_logs}",
            error=RuntimeError,
        )

    def _run_until_converged(self) -> None:
        """
        n_iterations="auto"/SRMI.Convergence: check, and extend by
        check_every until the check passes or max_iterations - then mark
        the iteration count final, which lets the implicates complete
        (and run their finalize hooks) at the iteration they stopped on.
        """
        convergence = self.replication.convergence
        while True:
            n_iterations = self.replication.n_iterations
            converged, df_check = self._convergence_check()
            if converged:
                logger.info(
                    f"Convergence: chains mixed by iteration {n_iterations} - stopping"
                )
                break
            if n_iterations >= convergence.max_iterations:
                not_mixed = (
                    df_check.filter(~pl.col("passed"))
                    .select(pl.format("{} ({})", "variable", "statistic"))
                    .to_series()
                    .to_list()
                )
                self._warn(
                    f"Convergence: reached max_iterations={convergence.max_iterations} "
                    f"without the chains mixing for: {', '.join(not_mixed)}. "
                    "Check SRMI.convergence()/plot_convergence() - more "
                    "iterations, a different model, or fewer near-duplicate "
                    "predictors may help."
                )
                break

            next_iterations = min(
                n_iterations + convergence.check_every, convergence.max_iterations
            )
            logger.info(
                f"Convergence: not yet mixed at iteration {n_iterations} - "
                f"continuing to {next_iterations}"
            )
            self._run_to(next_iterations, final=False, first_iteration=n_iterations + 1)

        #   Final: the implicates complete at the current iteration
        n_iterations = self.replication.n_iterations
        self._run_to(n_iterations, final=True, first_iteration=n_iterations)

    def _convergence_check(self) -> tuple[bool, pl.DataFrame]:
        """
        R-hat over the second half of the iterations so far, for the mean
        and sd of each numeric imputed variable's imputed values, against
        the Convergence's rhat_limit. Returns (all passed, a table of the
        checks, also appended to self.df_convergence_checks and logged).
        """
        convergence = self.replication.convergence
        n_iterations = self.replication.n_iterations
        chain_mean, chain_std = self._collect_chain_arrays()

        rows = []
        for statistic, source in (("mean", chain_mean), ("sd", chain_std)):
            for variable, values in source.items():
                draws = values[n_iterations // 2 : n_iterations]
                if np.isnan(draws).any():
                    #   Non-numeric variable, or nothing imputed in some
                    #       iteration - nothing to check
                    continue
                rows.append(
                    {
                        "variable": variable,
                        "statistic": statistic,
                        "rhat": rhat(draws),
                        "drift": drift(draws),
                    }
                )

        if not rows:
            self._warn(
                "Convergence: no numeric imputed variable to monitor - stopping "
                f"at iteration {n_iterations}",
                iteration=n_iterations,
            )
            return True, pl.DataFrame()

        n_draws = n_iterations - n_iterations // 2
        n_chains = len(self.implicates)
        if convergence.rhat_limit == "calibrated":
            limit = calibrated_rhat_limit(
                n_draws=n_draws,
                n_chains=n_chains,
                n_tests=len(rows),
                alpha=convergence.alpha,
                rng=RandomNumberGenerator(),
            )
        else:
            limit = float(convergence.rhat_limit)

        df_check = pl.DataFrame(rows).with_columns(
            pl.lit(n_iterations).alias("iteration"),
            pl.lit(limit).alias("limit"),
            #   NaN (e.g. a statistic constant across every draw) can't fail
            (pl.col("rhat").is_nan() | (pl.col("rhat") < limit)).alias("passed"),
        )
        converged = bool(df_check["passed"].all())

        logger.info(
            f"Convergence check at iteration {n_iterations}: R-hat over the last "
            f"{n_draws} iterations of {n_chains} implicates, limit {limit:.3f}"
            + (
                f" (calibrated, alpha={convergence.alpha}, {len(rows)} statistics)"
                if convergence.rhat_limit == "calibrated"
                else ""
            )
        )
        #   drift: reported, not part of the stopping rule
        print_longer_table(
            df_check.select("variable", "statistic", "rhat", "drift", "passed").with_columns(
                pl.col("rhat").round(3), pl.col("drift").round(2)
            ),
            logging=logger,
        )

        previous = self.df_convergence_checks
        self.df_convergence_checks = (
            df_check
            if previous is None or safe_height(previous) == 0
            else pl.concat([nw.from_native(previous).lazy().collect().to_native(), df_check], how="diagonal")
        )
        return converged, df_check

    def _initialize_implicates(self) -> None:
        if self.is_continuing_srmi:
            #   Less processing for continuing srmi
            for impi in self.implicates:
                if not self.setup_complete:
                    impi.df = self._continuing_data(impi)
                impi.seed = random.randint(1, 2**32 - 1)

                #   Reset progress
                impi.status_iteration = 0
                impi.status_variable = 0
                impi.status_iteration_complete = False
                impi.df_unfinalized = None
                impi.in_progress = False
                impi.df_summary_stats = {}
                impi.df_category_stats = {}

                impi.save()
        else:
            keep_vars = self.vars_implicate

            #   implicate dataframe has ONLY the variables to be imputed
            #       and the index for merging
            df_initial = nw.from_native(self.df).select(keep_vars).to_native()

            #   run() calls _initialize_implicates() unconditionally,
            #       every time it's called - including a second call on
            #       an already-loaded SRMI (e.g. SRMI.load(path) then
            #       .run() again to extend to a higher n_iterations,
            #       after checking SRMI.convergence()). self.implicates
            #       is already fully populated in that case (by
            #       SRMI.load()'s own explicit per-implicate loading
            #       loop), so appending unconditionally here would
            #       silently duplicate every implicate:
            #       len(self.implicates) doubles, the run loop (indexed
            #       by number, not iterating the list) only ever touches
            #       the ORIGINAL entries so the duplicates just sit
            #       there stale, but anything that iterates
            #       self.implicates directly (e.g. SRMI.convergence()'s
            #       own m = len(self.implicates)) silently corrupts on
            #       the phantom extras. Skip any number already present.
            existing_numbers = {impi.number for impi in self.implicates}
            #   Implicate k's seed is the k-th draw from the run's seed, so ones
            #       added to a finished run are what they'd have been from the
            #       start, and not copies of the first ones
            seed = self.replication.seed
            rng = random.Random(seed) if seed else random
            for impi in range(self.replication.n_implicates):
                number = impi + 1
                seed = rng.randint(1, 2**32 - 1)
                if number in existing_numbers:
                    continue

                this_implicate = Implicate(parent=self, number=number, seed=seed)

                if not this_implicate.in_progress:
                    this_implicate.df = df_initial

                    this_implicate.save()

                self.implicates.append(this_implicate)

    def _continuing_data(self, implicate: Implicate) -> IntoFrameT:
        """
        What a continued run starts an implicate with. Its version of a column
        is used, not self.df's: it can come from what the prior run imputed,
        e.g. a total. Only what self.df has been prepared with is from there:
        the variables that are new in add(), and the package's own columns.
        """
        keep = list(dict.fromkeys(self.vars_implicate + self.continuing_cols))
        columns = safe_columns(implicate.df)
        new = {v for v in self.vars_imputed if v in self.added and v not in self.continuing_cols}
        from_main = [c for c in keep if c in new or c not in columns]

        #   (the larger groups of an imputed category are filled in from it)
        prepared = {*new, *unit_groups.automatic_features(self.groups)}
        for variable in self.variables:
            for levels in group_sets((variable.parameters or {}).get("group_levels")):
                if levels[-1] in self.vars_imputed:
                    prepared.update(levels[:-1])
        others = [c for c in columns if c not in keep and c not in prepared and not c.startswith("___")]

        df = nw.from_native(implicate.df).select([c for c in keep if c not in from_main] + others).to_native()
        if from_main:
            main = nw.from_native(self.df).select(self.index + from_main).to_native()
            df = join_list([df, main], on=self.index, how="left")
        return df

    def _preprocess(self, console: Console) -> None:
        #   Check for two-sample variables
        # for vari in self.variables:
        # if vari.modeltype == Variable.ModelType.TwoSampleRegression:
        #     #   Is there any data?
        #     vari.parameters["any_values"] = (
        #         nw.from_native(self.df)
        #         .select(nw.col(vari.impute_var).is_not_missing().cast(nw.Int64).sum())
        #         .item(0,0)
        #      ) > 0

        #     #   No selection if there are no values (this is the receiver of the imputes)
        #     if not vari.parameters["any_values"] or vari.parameters["load_from_save"]:
        #         vari.selection.method = Selection.Method.No
        #         vari.preselection.method = Selection.Method.No

        #   Pre-select variables for each model
        logger.info("Variable selection before SRMI run, if necessary")
        for vari in self.variables:
            self._preprocess_selection(vari)

        logger.info("Hyperparameter tuning before SRMI run, if necessary")
        for vari in self.variables:
            #   A tuner without a save folder saves in the run's:
            #       the imputation fits read tuned parameters from the file
            if (
                vari.parameters.get("tuner") is not None
                and vari.parameters.get("tune_hyperparameter_path", "") == ""
            ):
                vari.parameters["tune_hyperparameter_path"] = os.path.join(
                    self.storage.path_model, "tuning"
                )
        tuning_jobs.tune(self, console)

    def _preprocess_selection(self, variable: Variable):
        selection_method = variable.preselection.method

        logger.info(f"     {variable.impute_var}: {selection_method}")

        if selection_method == Selection.Method.No:
            return

        df = self._before_model(variable)
        [fb, _, _] = variable.process_model(df=df, NoConstant=True)

        selected_model = variable.preselection.run(
            df=df,
            y=variable.impute_var,
            formula=fb.formula,
            weight=variable.weight,
        )
        if selected_model != "":
            variable.model = variable.union_required_predictors(selected_model)

        #   LASSO preselection then LASSO selection: with the selection's
        #       optimal_lambda_from_pre (the default), it reuses the lambda
        #       the preselection used (given or cross-validated) instead of
        #       cross-validating again at every imputation - unless the
        #       selection was given a lambda of its own.
        if (
            variable.selection is not None
            and variable.preselection.method == Selection.Method.LASSO
            and variable.selection.method == Selection.Method.LASSO
            and variable.selection.parameters.get("optimal_lambda_from_pre", True)
            and variable.selection.parameters.get("optimal_lambda") is None
            and variable.preselection.optimal_lambda_used is not None
        ):
            variable.selection.parameters["optimal_lambda"] = (
                variable.preselection.optimal_lambda_used
            )
            logger.info(
                f"     {variable.impute_var}: selection uses the preselection's "
                f"lambda ({variable.preselection.optimal_lambda_used:.6g})"
            )

    def _before_model(self, variable: Variable) -> IntoFrameT:
        """The data after the variable's pre steps, as its model has it in the run."""
        df = self.df
        if self.is_continuing_srmi:
            #   The prior run's variables are filled in there, but not in self.df
            df = unit_groups.with_features(self.implicates[0].df_full(), self.groups)
            df = nw.from_native(df).lazy().collect().to_native()
        for step in variable.transforms.pre:
            df = step.call(df)
        return df

    def _impute_for_tuning(self, variable: Variable) -> Impute:
        """What imputes the variable, which knows the models that it fits."""
        return Impute(
            df=self._before_model(variable),
            parent=self,
            variable=variable,
            index=self.index,
            variable_number=0,
            implicate_number=0,
            weight=self.defaults.weight,
        )

    def _preprocess_tune(self, variable: Variable):
        #   Tunable models
        if variable.modeltype == Variable.ModelType.LightGBM:
            tuner = variable.parameters["tuner"]
            for fitted, models, folds, about in self._impute_for_tuning(variable).models_to_tune():
                path = fitted.path_tuned()
                if not variable.parameters["tune_overwrite"] and load_tuned_params(path) is not None:
                    continue
                logger.info(f"Tuning {' '.join(fitted.tuned_as())}: {', '.join(about['predicts'])}")
                tuner.path_save, tuner.about = path, about
                for model in models:
                    model.tuner = tuner
                #   (each fit sees as many donors as the imputation's cross-fit models)
                models[0].tune(also=models[1:], folds=folds)
                logger.info("TUNING COMPLETE")

        elif variable.modeltype in (
            Variable.ModelType.RandomForest,
            Variable.ModelType.XGBoost,
            Variable.ModelType.CatBoost,
            Variable.ModelType.SklearnModel,
        ):
            self._preprocess_tune_estimator(variable)

    @staticmethod
    def _tuning_folds(variable: Variable, df_tune) -> int:
        """The imputation's cross-fit fold count (5 without cross-fitting)."""
        folds = fold_count(
            variable.parameters.get("cv_folds", 0), df_tune, variable.impute_var
        )
        return folds if folds > 1 else 5

    def _preprocess_tune_estimator(self, variable: Variable):
        """
        RandomForest()/XGBoost()/CatBoost()/SklearnModel()'s own tune=True
        counterpart to LightGBM's branch above - runs a Tuner.run_estimator()
        pass (once, before the SRMI run itself starts) against
        variable.parameters["estimator"]() as the template estimator, and
        saves the result to tuner.path_save (via Tuner.run() itself).
        Deliberately does NOT mutate variable.parameters["estimator"] with
        the tuned result in place - Impute._tuned_model_factory re-reads
        the saved file fresh, at actual fit time, every iteration (same
        "always re-read from disk" reasoning as LightGBM's own
        load_tuned_parameters - safe across the deepcopy(variable) every
        Impute instance makes, and across parallel worker processes).
        """
        tune = variable.parameters["tune"]
        tune_overwrite = variable.parameters["tune_overwrite"]
        tuner = variable.parameters["tuner"]

        if tuner is None:
            return

        path_save = variable.path_tuned()
        if path_save != "":
            owner, model = variable.tuned_as()
            tuner.path_save, tuner.about = path_save, dict(variable=owner, model=model, predicts=[owner])

        if path_save != "" and not (tune_overwrite and tune):
            if load_tuned_params(path_save) is not None:
                tune = False

        if tune:
            df_tune = (
                nw.from_native(self._before_model(variable))
                .filter(~nw.col(variable.impute_var).is_null())
                .to_native()
            )
            df_tune = variable.df_where(df_tune)

            impute = Impute(
                df=df_tune,
                parent=self,
                variable=variable,
                index=self.index,
                variable_number=0,
                implicate_number=0,
                weight=self.defaults.weight,
            )
            X, y, sample_weight = impute._prepare_tuning_data()

            model_factory = variable.parameters["estimator"]
            fit_params = (
                {"sample_weight": sample_weight} if sample_weight is not None else None
            )

            #   Run the tuning - Tuner.run()/run_estimator() itself saves
            #       the result to tuner.path_save (if set); nothing further
            #       to persist here.
            tuner.run_estimator(
                estimator=model_factory(),
                X=X,
                y=y,
                cv=self._tuning_folds(variable, df_tune),
                fit_params=fit_params,
            )
            logger.info("TUNING COMPLETE")

    @classmethod
    def load_to_continue_prior(
        cls,
        path: str,
        path_model_new: str | None = None,
        path_append: list[str] | None = None,
        append_condition: nw.Expr | pl.Expr | None = None,
        append_to_index: list[str] | str | None = None,
        seed: int = 0,
        append_to_original: list[str] | str | None = None,
        append_prefix: str = "",
    ) -> SRMI:
        """
        Load a previous SRMI run and prepare it for continuation with new data.

        Supppose you have run an imputation model, but now you want to impute
            another set of variables.  This will load the model so you can
            do so.

        To change the data first, e.g. to merge on a file with a new variable
            to impute, use pipe(), which changes the main data and every
            implicate. If a column is in both, the implicate's is used.

        >>> srmi = SRMI.load_to_continue_prior(
        ...     path, append_to_original=["z"], append_prefix="new"
        ... )
        >>> srmi.pipe(lambda df: join_list([df, new_file], on="id", how="left"))
        >>> srmi.add("z")
        >>> srmi.run()
        >>> SRMI.load(path).df_implicates_with_appended_cols  # has new_z

        Parameters
        ----------
        path : str
            Path to the existing SRMI model to load
        path_model_new : str, optional
            Path for the new continued model and its logs (must differ from
                path). By default, a new folder next to the original:
                "{path}_continued", then "{path}_continued_2", ...
                (it's in the returned SRMI's storage.path_model)
                This will save the new imputation model separately from the
                old and there is a function to load them both together
        path_append : list[str] | None
            List of paths to additional SRMI models to append
                This lets you run any number of downstream models
                and combine them into one "srmi" set of implicates
        append_condition : nw.Expr | pl.Expr | None
            Condition for including appended data
                I.e., maybe one model was run on the cps in 2023
                    but another predicted SSI state payments in 2023
                    using data from 2017-2022.  This limits which
                    rows get merged so that only the 2023 data from one
                    merges to the 2023 data from the other
        append_to_index : list[str] | str | None
            Additional index columns to add
        seed : int, optional
            Random seed for the continued run, by default 0
        append_to_original : list[str] | str | None, optional
            Variables to save with the original run's implicates when this
                run finishes, as save_appended_cols_to_implicate() does.
                Nothing that's already in the original's folder changes,
                except an earlier file with the same prefix, which is
                replaced. Not available with path_append.
        append_prefix : str, optional
            The prefix they're read back with (z is new_z with "new"), and
                the name of their file. Needed with append_to_original.

        Returns
        -------
        SRMI
            New SRMI instance ready for continuation

        Raises
        ------
        Exception
            If path equals path_model_new (would overwrite original)
        """

        if append_to_original:
            if not append_prefix:
                fail("append_to_original= needs append_prefix=, e.g. \"new\" to read z back as new_z")
            if path_append:
                fail(
                    "append_to_original= isn't available with path_append=, as the rows are from several runs. "
                    "Use save_appended_cols_to_implicate() for each"
                )
        elif append_prefix:
            fail("append_prefix= is for append_to_original=, the variables to save with the original run")

        #   Compare with ".srmi" on both, as SRMI.Storage adds it: "run"
        #       and "run.srmi" are the same directory
        path_prior = path if path.endswith(".srmi") else path + ".srmi"
        new_folder = path_model_new is None
        if new_folder:
            base = f"{path_prior.removesuffix('.srmi')}_continued"
            path_model_new, n = base, 1
            while os.path.exists(f"{path_model_new}.srmi"):
                n += 1
                path_model_new = f"{base}_{n}"
        if not path_model_new.endswith(".srmi"):
            path_model_new = path_model_new + ".srmi"

        if os.path.normpath(path_prior) == os.path.normpath(path_model_new):
            fail(
                "To avoid overwriting the prior SRMI, path cannot equal path_model_new",
                error=Exception,
            )
        srmi_prior = SRMI.load(path)

        srmi_prior.replication.seed = seed

        if srmi_prior.replication.seed > 0:
            set_seed(srmi_prior.replication.seed)

        #   Columns saved with each implicate (save_appended_cols_to_implicate)
        #       come along: joined into that implicate's data, so the new
        #       variables can use them and they come back with the
        #       continued run. Read before storage.path_model moves to
        #       path_model_new, as the files are under the prior run's path.
        appended_cols = []
        for impi in srmi_prior.implicates:
            (impi.df, names) = impi.df_with_appended_cols()
            appended_cols.extend(names)

        if path_append is not None:
            srmis_to_append = []
            for pathi in path_append:
                srmi_other = SRMI.load(pathi)

                do_append = True
                if append_condition is not None:
                    do_append = (
                        apply_expr(
                            nw.from_native(srmi_other.df),
                            "select",
                            append_condition,
                            name=f"{pathi}'s data",
                        )
                        .lazy()
                        .collect()
                        .item(0, 0)
                    )
                if do_append:
                    for impi in srmi_other.implicates:
                        (impi.df, names) = impi.df_with_appended_cols()
                        appended_cols.extend(names)
                    srmis_to_append.append(srmi_other)
            if len(srmis_to_append):
                for i in range(0, srmi_prior.replication.n_implicates + 1):
                    df_concat = [srmi_prior.df_containers[i].df] + [
                        srmi_other.df_containers[i].df for srmi_other in srmis_to_append
                    ]

                    srmi_prior.df_containers[i].df = concat_wrapper(
                        df_concat, how="diagonal"
                    )

        if append_to_index is not None:
            if isinstance(append_to_index, str):
                append_to_index = [append_to_index]
            srmi_prior.index.extend(append_to_index)

        srmi_prior.is_continuing_srmi = True
        srmi_prior.setup_complete = False
        #   Everything already in the implicates: an earlier continuation's
        #       columns, this run's imputed variables, and the saved columns
        srmi_prior.continuing_cols = list(
            dict.fromkeys(
                (srmi_prior.continuing_cols or [])
                + srmi_prior.vars_imputed
                + appended_cols
            )
        )
        srmi_prior.append_to_original = (
            dict(path=path_prior, columns=list_input(append_to_original), prefix=append_prefix)
            if append_to_original
            else None
        )
        srmi_prior.storage.path_model = path_model_new
        if new_folder:
            #   So the next one to continue this run gets another folder
            create_folders_if_needed([path_model_new], quietly=True)
            logger.info(f"The continued run is saved in {path_model_new}")

        srmi_prior.variables = []
        return srmi_prior

    class SRMIContinueLoad:
        def __init__(
            self, path: str, varlist: list[str], fill_null: dict | object | None = None
        ):
            self.path = path
            self.varlist = varlist
            self.fill_null = fill_null

    @classmethod
    def load_with_continued(
        cls,
        path: str,
        srmi_continue: list[SRMIContinueLoad],
        filter_cond: nw.Expr | pl.Expr | None,
    ) -> SRMI:
        """
        Load SRMI with additional continued imputation results.
            This combines the results of multiple imputation models
            into one set of implicates to work with

        Parameters
        ----------
        path : str
            Path to the main SRMI model
        srmi_continue : list[SRMIContinueLoad]
            List of continuation data specifications
        filter_cond : nw.Expr | pl.Expr | None
            Filter condition for continued data

        Returns
        -------
        SRMI
            SRMI instance with continued data merged in
        """
        srmi = cls.load(path)

        for srmi_continue_i in srmi_continue:
            srmi_i = cls.load(srmi_continue_i.path)

            #   Replace/append the value of varlist to the original SRMI
            for i in range(0, srmi.replication.n_implicates):
                dfi = srmi_i.implicates[i].df
                if filter_cond is not None:
                    dfi = apply_expr(
                        dfi, "filter", filter_cond, name=f"{srmi_continue_i.path}'s data"
                    )
                dfi = (
                    nw.from_native(dfi)
                    .select(srmi.index + srmi_continue_i.varlist)
                    .to_native()
                )
                srmi.implicates[i].df = join_list(
                    [
                        drop_if_exists(
                            df=srmi.implicates[i].df, columns=srmi_continue_i.varlist
                        ),
                        dfi,
                    ],
                    on=srmi.index,
                    how="left",
                )

                if srmi_continue_i.fill_null is not None:
                    if type(srmi_continue_i.fill_null) is dict:
                        with_null_fill = []
                        for vari, valuei in srmi_continue_i.fill_null.items():
                            with_null_fill.append(nw.col(vari).fill_null(valuei))
                    else:
                        with_null_fill = [
                            nw.col(srmi_continue_i.varlist).fill_null(
                                srmi_continue_i.fill_null
                            )
                        ]

                    if len(with_null_fill):
                        srmi.implicates[i].df = (
                            nw.from_native(srmi.implicates[i].df)
                            .with_columns(with_null_fill)
                            .to_native()
                        )

        return srmi

    @property
    def in_progress(self) -> bool:
        #   Any in progress?
        for impi in self.implicates:
            if impi.in_progress:
                return True

        #   No
        return False

    @property
    def complete(self) -> bool:
        """
        Check if all implicates have completed imputation.

        Returns
        -------
        bool
            True if all implicates are complete, False otherwise
        """
        all_completed = True
        #   Any in progress?
        for impi in self.implicates:
            all_completed = all_completed and impi.complete

        return all_completed

    @property
    def vars_imputed(self) -> list[str]:
        """
        Get list of all variables that will be imputed.

        Returns
        -------
        list[str]
            Variable names including donated variables
        """
        keep_vars = []
        for vari in self.variables:
            keep_vars.append(vari.impute_var)

            if "donate_list" in vari.parameters.keys():
                if len(vari.parameters["donate_list"]):
                    keep_vars.extend(vari.parameters["donate_list"])

        #   Remove duplicates, preserving order - a plain set() roundtrip
        #   would reorder based on Python's per-process string hash
        #   randomization, silently breaking determinism/replicability
        #   across separate runs even with the same seed (this feeds
        #   _initialize_implicates()'s column selection, i.e. every
        #   Implicate's own initial column order).
        keep_vars = list(dict.fromkeys(keep_vars))
        return keep_vars

    @property
    def vars_implicate(self) -> list[str]:
        keep_vars = self.vars_imputed
        keep_vars.extend(self.index)

        #   Remove duplicates, preserving order - see vars_imputed's own
        #   comment above on why a plain set() roundtrip isn't safe here.
        keep_vars = list(dict.fromkeys(keep_vars))
        return keep_vars

    def _completed(self, df: IntoFrameT) -> IntoFrameT:
        """A completed implicate for the user: no internal row number."""
        return self._to_original_type(drop_if_exists(df, ["___rownumber"]))

    def _to_original_type(self, df: IntoFrameT) -> IntoFrameT:
        #   self.df/Implicate.df run entirely in polars internally (see
        #   __init__) - convert back to whatever backend the caller
        #   originally passed in, right here where results are actually
        #   read out. self.nw_type is None only if this SRMI was never
        #   given a df at all, in which case there's nothing to convert.
        if self.nw_type is None:
            return df

        converted = self.nw_type.from_polars(df)
        #   from_polars() returns the native polars object unchanged
        #   when the original caller's own backend was polars (nothing
        #   further to do), but hands back a narwhals-wrapped LazyFrame
        #   for any other backend - collect + unwrap so callers get a
        #   plain native object back (pandas.DataFrame, pyarrow.Table,
        #   ...), matching what df_implicates has always returned.
        #   A lazy-only backend (DuckDB) stays lazy: collecting a DuckDB
        #   relation gives a pyarrow table
        if isinstance(converted, nw.LazyFrame) and self.nw_type.backend == "duckdb":
            return converted.to_native()
        if isinstance(converted, (nw.LazyFrame, nw.DataFrame)):
            return converted.lazy().collect().to_native()
        return converted

    @property
    def df_implicates(self) -> DataFrameList:
        """
        Get all completed implicates as a DataFrameList.

        Returns
        -------
        DataFrameList
            List containing the full dataframe for each implicate
        """
        df_out = []
        for impi in self.implicates:
            df_out.append(self._completed(impi.df_full(drop_flags=True)))

        return DataFrameList(df_out)

    @property
    def df_implicates_with_appended_cols(self) -> DataFrameList:
        """
        Get all completed implicates as a DataFrameList with any downstream
            data appended to them.  We use this for getting
            post-imputation variables, such as NEWS's final household
            income estimates that are calculated separately for
            each implicate.

        Returns
        -------
        DataFrameList
            List containing the full dataframe for each implicate
        """
        df_out = []
        for impi in self.implicates:
            df_out.append(
                self._completed(impi.df_full(drop_flags=True, with_appended_cols=True))
            )

        return DataFrameList(df_out)

    def df_implicates_by_index(
        self, index: int, drop_flags: bool = False, with_appended_cols: bool = False
    ) -> DataFrameList:
        return self._to_original_type(
            self.implicates[index].df_full(
                drop_flags=drop_flags, with_appended_cols=with_appended_cols
            )
        )

    def _warn(
        self, message: str, iteration: int | None = None, variable: str | None = None
    ) -> None:
        """Log a run-level warning and record it (see warnings())."""
        logger.warning(message)
        self.warning_records.append(
            dict(
                implicate=None,
                iteration=iteration,
                variable_number=None,
                variable=variable,
                message=message.strip(),
            )
        )

    def simple_model_summary(self) -> pl.DataFrame:
        """
        Each variable's model, one row per variable, in imputation order:
          variable
          modeltype
          predictors, categorical_predictors (the ones treated as
              categories), group_levels
        and, for variables built by SRMI.simple_model(), what it chose and
        why (null for variables you built yourself):
          class: binary, continuous, ordered_categorical or
              unordered_categorical
          class_from: "given" (in classes=), "detected" (from the data),
              "default" (continuous, with auto_binary=False) or "two-part"
          model_from: "default" or "override" (model=)
          two_part: for a yn_pairs variable, its role - "y/n for <var>" or
              "value, when <yn var>"
        """
        choices = {
            record["variable"]: record
            for record in self.simple_model_records
        }
        rows = []
        for variable in self.variables:
            predictors, categorical = _model_predictors(variable)
            choice = choices.get(variable.impute_var, {})
            rows.append(
                {
                    "variable": variable.impute_var,
                    "modeltype": variable.modeltype.name
                    if variable.modeltype is not None
                    else None,
                    "predictors": predictors,
                    "categorical_predictors": categorical,
                    "group_levels": group_columns((variable.parameters or {}).get("group_levels")),
                    "class": choice.get("class"),
                    "class_from": choice.get("class_from"),
                    "model_from": choice.get("model_from"),
                    "two_part": choice.get("two_part"),
                }
            )
        schema = {
            "variable": pl.String,
            "modeltype": pl.String,
            "predictors": pl.List(pl.String),
            "categorical_predictors": pl.List(pl.String),
            "group_levels": pl.List(pl.String),
            "class": pl.String,
            "class_from": pl.String,
            "model_from": pl.String,
            "two_part": pl.String,
        }
        return pl.DataFrame(rows, schema=schema)

    def warnings(self) -> pl.DataFrame:
        """
        Every warning recorded during the run - from setup and the
        convergence checks, and from each implicate's variable steps - with
        where it happened: implicate and iteration (null for run-level
        ones), variable_number/variable, and the message. Kept with the
        saved model, so it's there after SRMI.load() too.
        """
        records = list(self.warning_records)
        for impi in self.implicates or []:
            records.extend(impi.warning_records)
        schema = {
            "implicate": pl.Int64,
            "iteration": pl.Int64,
            "variable_number": pl.Int64,
            "variable": pl.String,
            "message": pl.String,
        }
        return pl.DataFrame(records, schema=schema).sort(
            "iteration", "variable_number", "implicate", nulls_last=False, maintain_order=True
        )

    def _replay_warnings(self) -> None:
        """
        Log every warning again at the end of the run, so they can be seen
        in one place instead of searched for in the per-variable logs. The
        same message from several implicates/iterations is listed once.
        """
        df = self.warnings()
        if df.height == 0:
            return
        df_grouped = df.group_by(
            "variable_number", "variable", "message", maintain_order=True
        ).agg(
            pl.col("implicate").drop_nulls().unique().sort(),
            pl.col("iteration").drop_nulls().unique().sort(),
        )
        logger.warning(
            f"{df.height} warning(s) during this run, listed once each below - "
            "SRMI.warnings() returns them all, with where they happened:"
        )
        for row in df_grouped.iter_rows(named=True):
            where = []
            if row["variable"] is not None:
                where.append(row["variable"])
            if row["iteration"]:
                where.append(f"iteration(s) {_ranges(row['iteration'])}")
            if row["implicate"]:
                where.append(f"implicate(s) {_ranges(row['implicate'])}")
            prefix = f"[{', '.join(where)}] " if where else ""
            logger.warning(f"  {prefix}{row['message']}")

    def convergence(self, diagnostic: str = "all", parameter: str = "mean") -> IntoFrameT:
        """
        Convergence diagnostics for the imputed variables, across
        implicates and iterations - matches mice's own convergence()
        function (R/convergence.R) as closely as possible, including
        the exact algorithm it delegates to for the potential scale
        reduction factor (rstan::Rhat(), i.e. the rank-normalized,
        folded, split-Rhat of Vehtari et al. 2021 - see
        utilities/convergence_diagnostics.py's module docstring for the
        verified-against-source details).

        Callable any time after at least 3 iterations of at least 2
        implicates have run (mid-run is fine, not just after a
        completed SRMI) - it reads whatever each Impute.chain_mean/
        chain_std has already accumulated on self.implicates, the same
        mean/std of each variable's own newly-imputed values every
        iteration that Impute._post_impute_statistics computes (and
        that already respects the Variable's own Where restriction,
        since it's read from df_impute, which Impute.df_impute() has
        already filtered by Where before this ever sees it).

        Parameters
        ----------
        diagnostic : str, optional
            "all" (ac, psrf and drift), "ac" (lag-1 autocorrelation
            only), "psrf"/"gr" (potential scale reduction factor only), or
            "drift": the implicates' shared trend over the second half of
            the iterations so far (the convergence check's window), as a
            multiple of the between-implicate sd - R-hat can't see chains
            moving in parallel, as they agree with each other. Not in
            mice. By default "all".
        parameter : str, optional
            "mean" or "sd" - diagnose the chain means or the chain
            standard deviations. By default "mean".

        Returns
        -------
        IntoFrameT
            One row per (iteration, variable) - columns ".it", "vrb",
            and "ac"/"psrf"/"drift" per `diagnostic` (mice's names, plus
            drift). NaN
            wherever a variable has no numeric/boolean imputed values to
            track for that (iteration, implicate) - e.g. a Multinomial()/
            OrderedCategorical() category-label target, or an iteration
            where that variable had nothing to impute.
        """
        chain_mean, chain_std = self._collect_chain_arrays()

        return convergence_table(
            chain_mean=chain_mean,
            chain_std=chain_std,
            diagnostic=diagnostic,
            parameter=parameter,
        )

    def _collect_chain_arrays(self) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Shared data-gathering for convergence()/plot_convergence(): read
        each implicate's Impute.chain_mean/chain_std accumulation into
        {variable: (n_iterations, n_implicates) numpy array} pairs, with
        mice's own m>=2/iterations>=3 validation (convergence()
        docstring has the full explanation of what these values are and
        where they come from).
        """
        m = len(self.implicates)
        if m < 2:
            fail(
                f"SRMI.convergence()/plot_convergence(): the number of "
                f"implicates should be at least two (m > 1), got {m}."
            )

        #   Implicate.chain_mean/chain_std are {impute_var: {iteration:
        #       value}} - the inner "iteration" keys are plain Python
        #       ints on a freshly-run (in-memory) implicate, but come
        #       back as STRINGS after a save()/load() round trip (JSON
        #       object keys are always strings) - int(...) here makes
        #       this work identically either way, which matters for
        #       exactly the "reload and run more iterations" workflow
        #       convergence()/plot_convergence() exist to support.
        max_it = 0
        for impi in self.implicates:
            for chain_mean_var in impi.chain_mean.values():
                if chain_mean_var:
                    max_it = max(max_it, max(int(it) for it in chain_mean_var.keys()))
        if max_it < 3:
            fail(
                f"SRMI.convergence()/plot_convergence(): the number of "
                f"iterations should be at least three (maxit > 2), got "
                f"{max_it}."
            )

        vrbs = []
        for vari in self.variables:
            if vari.impute_var not in vrbs:
                vrbs.append(vari.impute_var)

        chain_mean = {v: np.full((max_it, m), np.nan) for v in vrbs}
        chain_std = {v: np.full((max_it, m), np.nan) for v in vrbs}

        for chain_idx, impi in enumerate(self.implicates):
            for v in vrbs:
                for it_raw, val in impi.chain_mean.get(v, {}).items():
                    it = int(it_raw)
                    if it <= max_it and val is not None:
                        chain_mean[v][it - 1, chain_idx] = val
                for it_raw, val in impi.chain_std.get(v, {}).items():
                    it = int(it_raw)
                    if it <= max_it and val is not None:
                        chain_std[v][it - 1, chain_idx] = val

        return chain_mean, chain_std

    def plot_convergence(
        self, parameter: str = "both", path: str | None = None
    ) -> "plotly.graph_objects.Figure":  # noqa: F821
        """
        Plot the trace lines of the SRMI algorithm - matches mice's own
        plot(imp) (plot.mids(), R/mids.R) as closely as possible: for
        each imputed variable, one line per implicate, the chain mean
        (and/or chain sd) against iteration number. On convergence, the
        lines within a panel should intermingle and be free of any
        trend - the same "worm plot" reading as mice's own.

        Purely a plotting convenience on top of the same data
        convergence() reads (Impute.chain_mean/chain_std, accumulated
        on self.implicates) - there's no "auto-plot" flag anywhere in
        SRMI's own run() - call this whenever you want, including on an
        SRMI you've just SRMI.load()ed in a completely different
        process/environment from the one that ran the imputation (e.g.
        one where plotly wasn't installed at run time, but is now).

        Requires the optional 'plotly' package - not a survey_kit
        dependency at all (imputation itself never needs it), so
        nothing about running SRMI requires having it installed; only
        calling this specific method does.

        Parameters
        ----------
        parameter : str, optional
            "both" (mice's own default - one row of panels for chain
            means, one for chain sds), "mean", or "sd". By default
            "both".
        path : str | None, optional
            If given, also save the figure there as a self-contained
            HTML file (fig.write_html) - no extra dependency beyond
            plotly itself needed for that, unlike a static image export
            (which would need kaleido too). By default None (don't
            save - just return the Figure; display it yourself, e.g.
            fig.show() in a script or automatically in a notebook).

        Returns
        -------
        plotly.graph_objects.Figure
            Always returned (even when `path` is also given) so you can
            further customize it, .show() it, or save it yourself in a
            different format.
        """
        try:
            import plotly.express as px
        except ImportError as e:
            fail(
                "SRMI.plot_convergence() needs the 'plotly' package, "
                "which isn't installed - it's optional (nothing about "
                "running SRMI itself needs it, only this diagnostic "
                "plot). Install it with `uv add --dev plotly` (or `pip "
                "install plotly`), then call this again - the "
                "underlying chain_mean/chain_std data is already saved "
                "with the SRMI, so this works just as well on an "
                "SRMI.load()ed object in a totally separate "
                "process/environment from the one that ran the "
                "imputation, any time after.",
                error=ImportError, cause=e,
            )

        if parameter not in ("both", "mean", "sd"):
            fail(
                f"SRMI.plot_convergence(): parameter={parameter!r} not "
                f"recognized - use 'both', 'mean', or 'sd'."
            )

        chain_mean, chain_std = self._collect_chain_arrays()
        df_long = convergence_long_table(chain_mean=chain_mean, chain_std=chain_std)

        nw_df = nw.from_native(df_long)
        if parameter != "both":
            nw_df = nw_df.filter(nw.col("parameter") == parameter)
        df_pd = (
            nw_df.with_columns(nw.col("implicate").cast(nw.String))
            .lazy()
            .collect()
            .to_pandas()
        )

        fig = px.line(
            df_pd,
            render_mode="svg",  # WebGL, its choice past 1,000 points, can be unavailable
            x=".it",
            y="value",
            color="implicate",
            facet_row="parameter" if parameter == "both" else None,
            facet_col="vrb",
            facet_col_spacing=_panel_spacing(df_pd),
            labels={
                ".it": "Iteration",
                "value": "",
                "implicate": "Implicate",
                "vrb": "",
            },
            title="SRMI convergence (mice plot.mids()-equivalent trace plot)",
        )
        #   Free y-scale per panel - matches mice's own
        #       scales=list(y=list(relation="free")) (different
        #       variables/parameters are rarely on comparable scales).
        _free_panels(fig)

        if path is not None:
            fig.write_html(path)

        return fig

    def _resolve_variables(
        self, variable: str | int | list[str | int] | None
    ) -> list[Variable]:
        if variable is None:
            return list(self.variables)
        if not isinstance(variable, list):
            variable = [variable]
        resolved = []
        for vi in variable:
            if isinstance(vi, bool):
                raise TypeError(f"variable entry {vi!r} must be a str or int, not bool")
            if isinstance(vi, int):
                resolved.append(self.variables[vi])
            elif isinstance(vi, str):
                match = next((v for v in self.variables if v.impute_var == vi), None)
                if match is None:
                    fail(
                        f"No variable named {vi!r} in self.variables - have: "
                        f"{[v.impute_var for v in self.variables]}."
                    )
                resolved.append(match)
            else:
                raise TypeError(
                    f"variable entry {vi!r} must be a str (name) or int "
                    f"(0-indexed position in self.variables), got {type(vi)}"
                )
        return resolved

    def _observed_vs_imputed_data(
        self, variables: list[Variable]
    ) -> dict[str, dict[str, list]]:
        """
        {impute_var: {"observed": [...], "implicates": [[...], ...]}} -
        split via each Variable's own imputation_flag column (the exact
        same "was this row originally missing" indicator SRMI's own
        engine uses to decide what needed imputing in the first place -
        more robust than re-deriving it from self.df's own null
        pattern, since it's already the canonical source of truth,
        already present on every implicate's own df). "observed" is
        read from implicate 0 alone - the truly-observed values never
        differ across implicates, so there's nothing to gain (and
        something to lose - it'd overweight it M-fold) from repeating
        them M times, matching mice's own densityplot()/stripplot()
        convention of a single "observed" group set alongside M
        "imputed" ones.
        """
        data = {}
        df0 = nw.from_native(self.implicates[0].df).lazy().collect().to_native()
        for vari in variables:
            impute_col = vari.impute_var
            flag_col = vari.imputation_flag
            if impute_col not in df0.columns or flag_col not in df0.columns:
                continue

            observed = df0.filter(~pl.col(flag_col))[impute_col].drop_nulls().to_list()

            implicates_values = []
            for impi in self.implicates:
                dfi = nw.from_native(impi.df).lazy().collect().to_native()
                imputed_i = (
                    dfi.filter(pl.col(flag_col))[impute_col].drop_nulls().to_list()
                )
                implicates_values.append(imputed_i)

            data[impute_col] = {"observed": observed, "implicates": implicates_values}

        return data

    def plot_imputation_quality(
        self,
        variable: str | int | list[str | int] | None = None,
        kind: str = "density",
        sample_k: int | None = None,
        seed: int | None = None,
        path: str | None = None,
    ) -> "plotly.graph_objects.Figure":  # noqa: F821
        """
        Plot observed vs. imputed values - a DIFFERENT question from
        plot_convergence()'s "did the chain stabilize": here it's "do
        the imputed values look plausible next to the observed ones."
        Matches mice's own densityplot()/stripplot()/bwplot() as
        closely as possible (see utilities/quality_diagnostics.py's
        module docstring for the verified-against-source convention):
        one group for the truly observed values (pooled once), plus one
        group per implicate holding ONLY that implicate's own newly
        imputed values - never the whole column.

        Not built here (a materially bigger lift - needs a fitted
        propensity/detrending model, not just a reshape): mice's
        propensity-score xyplot() and its own "worm plot" (a detrended
        Q-Q plot conditional on a covariate - unrelated to the trace
        lines plot_convergence() draws, despite the similar-sounding
        name).

        No "auto-plot" flag in run() here either, same as
        plot_convergence() - call this whenever you want, including on
        an SRMI you've just SRMI.load()ed.

        Requires the optional 'plotly' package, same as
        plot_convergence() - raises a clear ImportError if it isn't
        installed, only when this is actually called.

        Parameters
        ----------
        variable : str | int | list[str | int] | None, optional
            Which variable(s) to plot - a name (impute_var), a 0-indexed
            position in self.variables, a list mixing either, or None
            for every variable in self.variables. By default None (all).
        kind : str, optional
            "density" (kernel density per group - numeric/boolean
            variables only, silently skips a group with fewer than 2
            distinct finite values, same wall mice's own densityplot()
            hits with no workaround), "strip" (every individual point,
            one column per group), or "box" (five-number-summary box
            plot per group). By default "density".
        sample_k : int | None, optional
            Only meaningful for kind="strip" - randomly sample at most
            this many points per (group, variable) to avoid overplotting
            a large dataset (mice's own guidance: stripplot is best for
            small datasets, use bwplot/box for large ones - this is the
            other way to cope with a large one and still see individual
            points). Ignored for "density"/"box", which should always
            use every point. By default None (no sampling).
        seed : int | None, optional
            Seed for the sample_k random sample. By default None.
        path : str | None, optional
            If given, also save the figure there as a self-contained
            HTML file. By default None.

        Returns
        -------
        plotly.graph_objects.Figure
        """
        try:
            import plotly.express as px
        except ImportError as e:
            fail(
                "SRMI.plot_imputation_quality() needs the 'plotly' "
                "package, which isn't installed - it's optional (nothing "
                "about running SRMI itself needs it, only this diagnostic "
                "plot). Install it with `uv add --dev plotly` (or `pip "
                "install plotly`), then call this again - it works just "
                "as well on an SRMI.load()ed object as on one you just ran.",
                error=ImportError, cause=e,
            )

        if kind not in ("density", "strip", "box"):
            fail(
                f"SRMI.plot_imputation_quality(): kind={kind!r} not "
                f"recognized - use 'density', 'strip', or 'box'."
            )

        variables = self._resolve_variables(variable)
        data = self._observed_vs_imputed_data(variables)

        if kind == "density":
            df_long = density_long_table(data)
            df_pd = nw.from_native(df_long).lazy().collect().to_pandas()
            fig = px.line(
                df_pd,
                render_mode="svg",  # WebGL, its choice past 1,000 points, can be unavailable
                x="x",
                y="density",
                color="group",
                facet_col="vrb",
                facet_col_spacing=_panel_spacing(df_pd),
                labels={"x": "", "density": "Density", "group": ""},
                title="Observed vs. imputed - density (mice densityplot()-equivalent)",
            )
        else:
            df_long = observed_vs_imputed_long_table(
                data, sample_k=sample_k if kind == "strip" else None, seed=seed
            )
            df_pd = nw.from_native(df_long).lazy().collect().to_pandas()
            plot_fn = px.strip if kind == "strip" else px.box
            fig = plot_fn(
                df_pd,
                x="group",
                y="value",
                color="group",
                facet_col="vrb",
                facet_col_spacing=_panel_spacing(df_pd),
                labels={"group": "", "value": ""},
                title=(
                    "Observed vs. imputed - individual points "
                    "(mice stripplot()-equivalent)"
                    if kind == "strip"
                    else "Observed vs. imputed - box plot (mice bwplot()-equivalent)"
                ),
            )

        _free_panels(fig, x=True)

        if path is not None:
            fig.write_html(path)

        return fig

    def _variable_categorical_predictors(self, vari: Variable) -> list[str]:
        """
        The variable's own imputation model may already declare which
        of its predictors are native categoricals - CatBoost()/
        XGBoost()/RandomForest()/SklearnModel()/OrderedCategorical() all
        store this at parameters["categorical_feature"] (see
        Parameters._sklearn_model_params), while LightGBM() stores it
        nested inside its own raw parameters dict at
        parameters["parameters"]["categorical_feature"]. Reused so the
        propensity model (also a LightGBM fit) treats the same columns
        as categorical rather than mis-coding them as numeric.
        """
        declared = vari.declared_categories()
        codes = [c for c, order in vari.categories.items() if order is None]
        model = vari.model if isinstance(vari.model, list) else []
        return declared + [c for c in model if c in codes and c not in declared]

    def _variable_predictors(self, vari: Variable, df0: IntoFrameT) -> list[str]:
        """
        Plain list of raw predictor column names for vari, for the
        propensity model - deliberately NOT the same model-matrix
        machinery vari's own imputation model may use, since the
        propensity model is a from-scratch LightGBM fit that handles
        categoricals/interactions natively and has no use for
        engineered dummy columns. A list-form vari.model is already a
        resolved column list, used as-is. A formula-string vari.model
        is reduced to its raw right-hand-side variable names via
        FormulaBuilder.columns_rhs (pre-transform - a simplification
        for a formula using C(...)/interactions, which this does NOT
        expand, since those become irrelevant once LightGBM is doing
        its own native categorical/interaction handling anyway).
        Either way, any categorical_feature columns not already
        present are unioned in raw - mirroring how impute.py's own
        _run_regression appends categorical_feature columns that
        aren't referenced in the formula (see its "categorical_feature
        columns not referenced in the formula" comment) - otherwise a
        CatBoost() variable whose categorical predictor is deliberately
        kept OUT of the formula (added only via categorical_feature)
        would silently vanish from the propensity model entirely.
        """
        model = vari.model
        if isinstance(model, list):
            predictors = list(model)
        else:
            from ..utilities.formula_builder import FormulaBuilder

            predictors = list(FormulaBuilder(df=df0, formula=model).columns_rhs)

        for c in self._variable_categorical_predictors(vari):
            if c not in predictors:
                predictors.append(c)

        return predictors

    def _propensity_data(
        self, variables: list[Variable], parameters: dict | None = None
    ) -> dict[str, dict]:
        """
        {impute_var: {"observed": {"y": [...], "propensity": [...]},
        "implicates": [{"y": [...], "propensity": [...]}, ...]}} - the
        propensity model is fit ONCE per variable, on implicate 0's own
        completed predictors (a single LightGBM fit, not one per
        implicate - a deliberate simplification, since the propensity
        is meant to summarize each row's own covariate profile, which
        is usually close to stable across implicates), then joined
        by self.index onto every implicate's own df so each implicate's
        newly-imputed rows get scored on that same shared propensity
        scale. Skips a variable with no imputation_flag column (never
        actually imputed) or with no variation in that flag (nothing,
        or everything, missing - no propensity model to fit).
        """
        df0 = nw.from_native(self.implicates[0].df).lazy().collect().to_native()
        for name, group in self.groups.items():
            if group.automatic:
                df0 = unit_groups.with_others(df0, group, name, group.sources)
        data = {}
        for vari in variables:
            impute_col = vari.impute_var
            flag_col = vari.imputation_flag
            if impute_col not in df0.columns or flag_col not in df0.columns:
                continue

            if df0[flag_col].drop_nulls().n_unique() < 2:
                logger.info(
                    f"plot_propensity(): skipping {impute_col!r} - its "
                    f"imputation_flag has no variation (nothing, or "
                    f"everything, missing) to fit a propensity model on."
                )
                continue

            propensity = fit_propensity(
                df0,
                predictors=self._variable_predictors(vari, df0),
                flag_col=flag_col,
                categorical_feature=self._variable_categorical_predictors(vari),
                parameters=parameters,
            )
            df0_p = df0.with_columns(pl.Series("___propensity", propensity))

            observed_df = (
                df0_p.filter(~pl.col(flag_col))
                .select([impute_col, "___propensity"])
                .drop_nulls(subset=[impute_col])
            )
            observed = {
                "y": observed_df[impute_col].to_list(),
                "propensity": observed_df["___propensity"].to_list(),
            }

            propensity_lookup = df0_p.select(self.index + ["___propensity"])

            implicates_data = []
            for impi in self.implicates:
                dfi = nw.from_native(impi.df).lazy().collect().to_native()
                dfi_p = dfi.join(propensity_lookup, on=self.index, how="left", maintain_order="left")
                imputed_df = (
                    dfi_p.filter(pl.col(flag_col))
                    .select([impute_col, "___propensity"])
                    .drop_nulls(subset=[impute_col])
                )
                implicates_data.append(
                    {
                        "y": imputed_df[impute_col].to_list(),
                        "propensity": imputed_df["___propensity"].to_list(),
                    }
                )

            data[impute_col] = {"observed": observed, "implicates": implicates_data}

        return data

    def plot_propensity(
        self,
        variable: str | int | list[str | int] | None = None,
        kind: str = "density",
        n_bins: int = 10,
        cv_folds: int = 5,
        lightgbm_parameters: dict | None = None,
        residual_model_parameters: dict | None = None,
        path: str | None = None,
    ) -> "plotly.graph_objects.Figure":  # noqa: F821
        """
        Response-propensity diagnostic - a different, conditional
        question from plot_imputation_quality()'s marginal density/
        strip/box comparison: instead of "does the imputed marginal
        distribution look like the observed marginal distribution"
        (which a correct MAR imputation can legitimately fail, since
        missing rows can differ systematically on the predictors),
        this asks "conditional on how similar a row's covariate
        profile is to a typically-missing row (its response
        propensity, from a binary LightGBM model of the imputation_flag
        on that variable's own predictors), does the imputed value
        track the observed one." See utilities/propensity_diagnostics.py's
        module docstring for the full rationale, including how
        kind="density" matches the diagnostic used in Raghunathan &
        Bondarenko (2007)/Bondarenko & Raghunathan (2016) - and in the
        user's own SRMI/CPS-ASEC paper (Hokayem, Raghunathan &
        Rothbaum) - rather than an invented convenience.

        No "auto-plot" flag, same as plot_convergence()/
        plot_imputation_quality() - call this whenever you want,
        including on an SRMI you've just SRMI.load()ed. Requires the
        optional 'plotly' package, same as the other two.

        Parameters
        ----------
        variable : str | int | list[str | int] | None, optional
            Which variable(s) to plot - a name (impute_var), a 0-indexed
            position in self.variables, a list mixing either, or None
            for every variable in self.variables. By default None (all).
        kind : str, optional
            "density" (default) - regress y on the propensity (a
            LightGBM regression, one continuous feature, fit on the
            observed rows only), then compare the KERNEL DENSITY of the
            residuals - observed vs. each implicate's own imputed rows,
            scored against that same fit. Similar location AND spread
            across groups is the good outcome; a shifted or
            differently-spread residual density for an implicate
            suggests the imputation model is missing something the
            missingness mechanism itself depends on. The observed
            group's own residuals come from cv_folds-way cross-
            validated (out-of-fold) predictions specifically to avoid
            biasing them tighter than the (always out-of-sample)
            implicate residuals - see
            propensity_diagnostics.propensity_residual_data()'s
            docstring for why that matters for a single-feature model.
            "binned_mean" - a simpler, cruder alternative: bin rows by
            propensity (quantiles of the pooled sample) and compare
            mean(y), not residuals, within each bin.
        n_bins : int, optional
            Only used by kind="binned_mean" - number of quantile bins
            of the pooled propensity to group rows into, by default 10.
            Must be >= 2.
        cv_folds : int, optional
            Only used by kind="density" - number of cross-validation
            folds for the observed group's out-of-fold residuals, by
            default 5. Must be >= 2 to matter; a variable with too few
            observed rows for the requested fold count (fewer than
            2*cv_folds) is silently skipped (logged), same as any other
            insufficient-data case elsewhere in these diagnostics.
        lightgbm_parameters : dict | None, optional
            Overrides for the propensity model's LightGBM parameters -
            merged onto propensity_diagnostics.DEFAULT_PROPENSITY_PARAMETERS
            (a deliberately shallow/regularized default - an
            unregularized GBM overfits the in-sample propensity toward
            0/1 and collapses the diagnostic). By default None. Each
            variable's own categorical_feature (from its CatBoost()/
            XGBoost()/RandomForest()/SklearnModel()/LightGBM()
            parameters, whichever it uses) is detected and passed to
            the propensity model automatically - no need to repeat it
            here unless you want to override it.
        residual_model_parameters : dict | None, optional
            Only used by kind="density" - overrides for the y~propensity
            LightGBM regression's own parameters, merged onto
            propensity_diagnostics.DEFAULT_RESIDUAL_MODEL_PARAMETERS.
            By default None.
        path : str | None, optional
            If given, also save the figure there as a self-contained
            HTML file. By default None.

        Returns
        -------
        plotly.graph_objects.Figure
        """
        try:
            import plotly.express as px
        except ImportError as e:
            fail(
                "SRMI.plot_propensity() needs the 'plotly' package, "
                "which isn't installed - it's optional (nothing about "
                "running SRMI itself needs it, only this diagnostic "
                "plot). Install it with `uv add --dev plotly` (or `pip "
                "install plotly`), then call this again - it works just "
                "as well on an SRMI.load()ed object as on one you just ran.",
                error=ImportError, cause=e,
            )

        if kind not in ("density", "binned_mean"):
            fail(
                f"SRMI.plot_propensity(): kind={kind!r} not recognized - "
                f"use 'density' or 'binned_mean'."
            )

        if kind == "binned_mean" and n_bins < 2:
            fail(f"SRMI.plot_propensity(): n_bins={n_bins} must be >= 2.")

        if kind == "density" and cv_folds < 2:
            fail(f"SRMI.plot_propensity(): cv_folds={cv_folds} must be >= 2.")

        variables = self._resolve_variables(variable)
        data = self._propensity_data(variables, parameters=lightgbm_parameters)

        if kind == "density":
            resid_data = propensity_residual_data(
                data, cv_folds=cv_folds, parameters=residual_model_parameters
            )
            df_long = density_long_table(resid_data)
            df_pd = nw.from_native(df_long).lazy().collect().to_pandas()
            fig = px.line(
                df_pd,
                render_mode="svg",  # WebGL, its choice past 1,000 points, can be unavailable
                x="x",
                y="density",
                color="group",
                facet_col="vrb",
                facet_col_spacing=_panel_spacing(df_pd),
                labels={
                    "x": "Residual of y ~ response propensity",
                    "density": "Density",
                    "group": "",
                },
                title=(
                    "Observed vs. imputed - residual density by response "
                    "propensity (Raghunathan & Bondarenko (2007)-style)"
                ),
            )
        else:
            df_long = propensity_binned_table(data, n_bins=n_bins)
            df_pd = (
                nw.from_native(df_long)
                .lazy()
                .collect()
                .sort(["vrb", "group", "propensity"])
                .to_pandas()
            )
            fig = px.line(
                df_pd,
                render_mode="svg",  # WebGL, its choice past 1,000 points, can be unavailable
                x="propensity",
                y="mean_y",
                color="group",
                facet_col="vrb",
                facet_col_spacing=_panel_spacing(df_pd),
                markers=True,
                labels={
                    "propensity": "Predicted P(missing)",
                    "mean_y": "Mean of variable",
                    "group": "",
                },
                title="Observed vs. imputed - mean value by response-propensity bin",
            )

        _free_panels(fig, x=True)

        if path is not None:
            fig.write_html(path)

        return fig

    def save_appended_cols_to_implicates(
        self, df_list: DataFrameList | list[IntoFrameT], columns: list[str], name: str
    ):
        for i in range(0, self.replication.n_implicates):
            self.implicates[i].save_appended_cols_to_implicate(
                df_list[i], columns=columns, name=name
            )

    def pipe(self, pipe, pipe_args=None):
        """
        Change the data and each implicate: df = pipe(df, **pipe_args).

        The data has every column, and the implicates only the index and what
        changes from one to another, so pipe has to work on both, e.g. rounding
        or filtering on the index. To add what's worked out from the completed data, see
        save_appended_cols_to_implicates().

        After load_to_continue_prior() and before run(), it can merge on a file
        with a new variable to impute, or work out a predictor from what the
        prior run imputed.
        """
        if pipe_args is None:
            pipe_args = {}

        for obji in self.df_containers:
            obji.df = obji.df.pipe(pipe, **pipe_args)

    @property
    def paths_full(self) -> list[str]:
        paths = [self.storage.path_model]

        for i in range(0, self.replication.n_implicates):
            paths.extend(self.implicates[i].paths_full)

        return paths

    @property
    def df_containers(self) -> list:
        #   A list to make editing the underlying dataframes easier
        containers = [self]
        for i in range(0, self.replication.n_implicates):
            containers.append(self.implicates[i])

        return containers

    #####################################################
    #   Serializable - BEGIN
    #####################################################
    def save(self):
        path = f"{self.storage.path_model}/SRMI"
        super().save(path)

        for impi in self.implicates:
            impi.save()

    @classmethod
    def _init_from_dict(cls, data: dict):
        #   (its folder has a saved run: this one)
        data["storage"]._loading = True
        return super()._init_from_dict(data)

    @classmethod
    def load(
        cls, path_model: str = "", implicate_number: int = 0, **df_kwargs
    ) -> SRMI | None:
        """
        Load a saved run from its storage path, to resume it with run(),
        add iterations with extend(), or read df_implicates and the
        diagnostics.

        Parameters
        ----------
        path_model : str
            The run's SRMI.Storage(path_model=...).
        implicate_number : int, optional
            Load only this implicate's data (1, 2, ...). By default 0, all
            of them.
        **df_kwargs
            Passed on when the saved data are read.

        Returns
        -------
        SRMI
        """
        if isinstance(cls, SRMI) and path_model == "":
            path_model = cls.storage.path_model
        else:
            path_model = os.path.normpath(path_model)
            if not os.path.isdir(path_model) and os.path.isdir(
                os.path.normpath(f"{path_model}.{cls._save_suffix}")
            ):
                path_model = os.path.normpath(f"{path_model}.{cls._save_suffix}")

        obj = super().load(os.path.normpath(f"{path_model}/SRMI"), **df_kwargs)

        #   Load the implicates:
        for impi in range(1, obj.replication.n_implicates + 1):
            impi = Implicate(
                parent=obj,
                number=impi,
                load=(implicate_number == 0) or (implicate_number == impi),
                **df_kwargs,
            )
            impi.parent = obj
            obj.implicates.append(impi)
        return obj

    #####################################################
    #   Serializable - END
    #####################################################

    # return self


def _options(kind: type, name: str, given, **settings):
    """
    An option group (SRMI.Defaults, ...) from the settings passed straight to
    SRMI(), or the one given - not both, so neither is silently ignored.
    """
    settings = {k: v for k, v in settings.items() if v is not None}
    if not settings:
        return given
    if given is not None:
        both = ", ".join(f"{k}=" for k in settings)
        raise ValueError(f"SRMI: pass {both} in {name}=SRMI.{kind.__name__}(...) or directly, not both ways")
    return kind(**settings)


def _model_predictors(variable: Variable) -> tuple[list[str], list[str]]:
    """
    A variable's predictors, and which of them are treated as categories:
    a formula's C(...) terms, or a predictor list's categorical_feature
    (LightGBM's nested in its own parameters).
    """
    model = variable.model
    if isinstance(model, list):
        predictors = [str(p) for p in model]
        categories = {*variable.declared_categories(), *variable.categories_as_indicators()}
        return predictors, [p for p in predictors if p in categories]

    terms = [t.strip() for t in str(model or "").split("~")[-1].split("+")]
    predictors, categorical = [], []
    for term in terms:
        if term in ("", "1", "0", "-1"):
            continue
        if term.startswith("C(") and term.endswith(")"):
            term = term[2:-1].strip()
            categorical.append(term)
        predictors.append(term)
    return predictors, categorical


def _panel_spacing(df) -> float:
    """Room between a faceted figure's columns (one per "vrb") for tick labels."""
    return min(0.06, 0.3 / df["vrb"].nunique())


def _free_panels(fig, x: bool = False) -> None:
    """
    Each panel of a faceted plotly figure gets its own y scale (and x), with
    its tick labels, and is titled by its value ("y1", not "vrb=y1").
    """
    fig.update_yaxes(matches=None, showticklabels=True)
    if x:
        fig.update_xaxes(matches=None, showticklabels=True)
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=", 1)[-1]))


def _ranges(values: list[int]) -> str:
    """[1, 2, 3, 5] -> '1-3, 5'"""
    out = []
    start = prev = values[0]
    for v in values[1:] + [None]:
        if v is not None and v == prev + 1:
            prev = v
            continue
        out.append(f"{start}" if start == prev else f"{start}-{prev}")
        if v is not None:
            start = prev = v
    return ", ".join(out)


def run_implicate_async(
    path_model: str,
    implicate: int,
    iteration: int,
    variable_start: int = 0,
    variable_end: int = 0,
    iteration_end: int = 0,
):
    srmi = SRMI.load(path_model=path_model, implicate_number=implicate)

    srmi.implicates[implicate - 1].run(
        iteration_number=iteration,
        variable_start=variable_start,
        variable_end=variable_end,
        iteration_end=iteration_end,
    )
