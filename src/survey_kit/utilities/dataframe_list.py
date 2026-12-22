from __future__ import annotations


import narwhals as nw
import narwhals.selectors as cs
from narwhals.typing import IntoFrameT

from ..utilities.dataframe import (
    concat_wrapper,
    join_list,
)

from ..utilities.inputs import list_input

from ..statistics.statistics import Statistics
from ..statistics.calculator import StatCalculator

from ..serializable import Serializable



class DataFrameList(Serializable):
    """
    A list of dataframes that also works like one dataframe.

    Index, loop over, append and add to it like a list. Any narwhals method
    (filter, with_columns, select, ...) runs on every dataframe and returns
    the results as a new DataFrameList. SRMI.df_implicates is one.

    Parameters
    ----------
    df_list : list[IntoFrameT]
        The dataframes.

    Examples
    --------
    >>> df_list = DataFrameList([df1, df2])
    >>> adults = df_list.filter(nw.col("age") >= 18)   # both dataframes
    >>> adults[0]                                      # the first one
    """

    _save_suffix = "df_list"

    def __init__(self, df_list: list[IntoFrameT]):
        self._df_list = df_list

    def __getitem__(self, index):
        return self._df_list[index]

    def __setitem__(self, index, value):
        self._df_list[index] = value

    def __len__(self):
        return len(self._df_list)

    def append(self, df: IntoFrameT):
        """Add a dataframe to the end of the list."""
        self._df_list.append(df)

    def extend(self, iterable: DataFrameList | list[IntoFrameT]):
        """Add several dataframes to the end of the list."""
        if type(iterable) is DataFrameList:
            self._df_list.extend(iterable._df_list)
        else:
            self._df_list.extend(iterable)

    def __add__(self, other: DataFrameList | list[IntoFrameT]):
        return DataFrameList(self._df_list + list(other))

    def __repr__(self):
        #   Mimic how lists of polars tables are displayed
        return ",\n".join([dfi.__repr__() for dfi in self._df_list])

    def __iter__(self):
        return iter(self._df_list)

    def __getattr__(self, attr):
        """
        Delegate attribute to polars LazyFrame | DataFrame
            Determines lazy/data based on df_list object 0

        """
        if attr.startswith("_"):
            #   Not a dataframe method (copy and pickle ask for these before
            #       _df_list exists)
            raise AttributeError(attr)

        if hasattr(nw.from_native(self._df_list[0]), attr):
            this_attr = getattr(nw.from_native(self._df_list[0]), attr)
            if callable(this_attr):

                def wrapper(*args, **kwargs):
                    output = [
                        getattr(nw.from_native(dfi), attr)(*args, **kwargs)
                        for dfi in self._df_list
                    ]
                    if isinstance(output[0], (nw.LazyFrame, nw.DataFrame)):
                        return DataFrameList([dfi.to_native() for dfi in output])
                    else:
                        return DataFrameList([itemi for itemi in output])

                return wrapper
            else:
                output = [getattr(nw.from_native(dfi), attr) for dfi in self._df_list]
                if isinstance(output[0], (nw.LazyFrame, nw.DataFrame)):
                    return DataFrameList([dfi.to_native() for dfi in output])
                else:
                    return DataFrameList([itemi for itemi in output])

        else:
            raise AttributeError(
                f"{type(nw.from_native(self._df_list[0]))} has no attribute '{attr}'"
            )

    def join_to_list(
        self,
        df_join: list[IntoFrameT],
        on: list[str],
        how: str,
        suffixes: list[str] | None = None,
        prefixes: list[str] | None = None,
    ) -> DataFrameList:
        """
        Join the same dataframes onto each one in the list (in place).

        Parameters
        ----------
        df_join : list[IntoFrameT]
            The dataframes to join on.
        on : list[str]
            The columns to join by.
        how : str
            The kind of join, e.g. "left".
        suffixes, prefixes : list[str], optional
            One for each dataframe in df_join, added to its column names.

        Returns
        -------
        DataFrameList
            This list.
        """
        prefixes = list_input(prefixes)
        suffixes = list_input(suffixes)

        if len(prefixes) and len(prefixes) == len(df_join):
            prefixes = [""] + prefixes
        if len(suffixes) and len(suffixes) == len(df_join):
            suffixes = [""] + suffixes

        for i in range(0, len(self._df_list)):
            self._df_list[i] = join_list(
                [self._df_list[i]] + df_join,
                on=on,
                how=how,
                prefixes=prefixes,
                suffixes=suffixes,
            )
        return self

    def append_list(self, df_append: list[IntoFrameT]) -> DataFrameList:
        """
        Add the rows of the same dataframes to each one in the list (in
        place). Columns that only some have are filled with nulls.
        """
        for i in range(0, len(self._df_list)):
            self._df_list[i] = concat_wrapper(
                df_list=[self._df_list[i]] + df_append, how="diagonal"
            )

        return self

    def calculate_stats(
        self,
        statistics: list[Statistics] | Statistics | None = None,
        weight: str = "",
        scale_wgts_to: float = 0.0,
        by: dict[str, list[str]] | None = None,
        display: bool = True,
        display_all_vars: bool = True,
        display_max_vars: int = 20,
        round_output: bool | int = True,
    ) -> DataFrameList:
        """
        The same statistics for each dataframe.

        The arguments are StatCalculator's. For estimates and standard errors
        across implicates, use mi_ses_from_function instead.

        Returns
        -------
        DataFrameList
            Each dataframe's table of estimates.
        """
        return DataFrameList(
            [
                StatCalculator(
                    df=dfi,
                    statistics=statistics,
                    weight=weight,
                    scale_wgts_to=scale_wgts_to,
                    by=by,
                    display=display,
                    display_all_vars=display_all_vars,
                    display_max_vars=display_max_vars,
                    round_output=round_output,
                ).df_estimates
                for dfi in self._df_list
            ]
        )

    def calculate_stats_average(
        self,
        statistics: list[Statistics] | Statistics | None = None,
        weight: str = "",
        scale_wgts_to: float = 0.0,
        by: dict[str, list[str]] | None = None,
        display: bool = True,
        display_all_vars: bool = True,
        display_max_vars: int = 20,
        round_output: bool | int = True,
    ) -> StatCalculator:
        """
        calculate_stats(), averaged over the dataframes.

        Returns
        -------
        StatCalculator
            With the averages as its estimates (and no standard errors).
        """
        args = dict(
            statistics=statistics,
            weight=weight,
            scale_wgts_to=scale_wgts_to,
            by=by,
            display=False,
            display_all_vars=display_all_vars,
            display_max_vars=display_max_vars,
            round_output=round_output,
        )
        average = self.calculate_stats(**args).average()
        sc = StatCalculator(df=self[0], calculate=False, **args)
        sc.df_estimates = average

        if display:
            sc.print()

        return sc

    def average(self, order_by: list[str] | str | None = None) -> IntoFrameT:
        """
        One dataframe with the mean of each numeric column, row by row.

        Row 1 is the average of every dataframe's row 1, and so on, so they
        need the same rows in the same order. Other columns come from the
        first dataframe.

        Parameters
        ----------
        order_by : list[str] | str, optional
            Columns that identify a row, such as an id: each dataframe is
            sorted by them first, and they aren't averaged. Default is None
            (use the order the rows are in).

        Returns
        -------
        IntoFrameT
        """
        index = "__df_average_row_index__"
        order_by = list_input(order_by)
        lazy = isinstance(nw.from_native(self._df_list[0]), nw.LazyFrame)

        df_list = []
        for dfi in self._df_list:
            dfi = nw.from_native(dfi).lazy().collect()
            if len(order_by):
                dfi = dfi.sort(order_by)
            df_list.append(dfi.with_row_index(name=index))
        df = nw.from_native(concat_wrapper(df_list, how="diagonal"))

        all_cols = df.columns
        cols_numeric = [
            c for c in df.select(cs.numeric() | cs.boolean()).columns if c not in order_by + [index]
        ]
        cols_first = [c for c in all_cols if c not in cols_numeric + [index]]

        df_out = df.group_by(index).agg(nw.col(cols_numeric).mean()) if cols_numeric else df.select(index).unique()
        if len(cols_first):
            df_out = df_list[0].select([index] + cols_first).join(df_out, on=index, how="left")
        df_out = df_out.sort(index).select([c for c in all_cols if c != index])
        return (df_out.lazy() if lazy else df_out).to_native()

    @classmethod
    def _init_from_dict(cls, data: dict, init_kwargs: dict | None = None, **kwargs):
        return cls(data["_df_list"])
