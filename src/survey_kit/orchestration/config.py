import os
import psutil
import json
import tempfile
from pathlib import Path
from datetime import datetime


class TypedEnvVar:
    def __init__(self, env_name: str, default=None, convert=str):
        self.env_name = env_name
        self.default = default
        self.convert = convert

    def __get__(self, obj, objtype=None):
        value = os.getenv(self.env_name)
        if value is None:
            return self.default

        if self.convert in [list, dict]:
            return json.loads(value)

        return self.convert(value)

    def __set__(self, obj, value):
        # Convert to JSON when setting
        if isinstance(value, (list, dict)):
            os.environ[self.env_name] = json.dumps(value)
        else:
            os.environ[self.env_name] = str(value)


class Config:
    """
    survey-kit's settings: folders, CPUs and memory.

    Use the shared instance, `from survey_kit import config`. Each setting is
    stored in an environment variable, so processes started from this one get
    the same values, and setting the variable before Python starts works too.

    Attributes
    ----------
    data_root : str
        Folder for survey-kit's files (`_survey_kit_data_root_`). By default
        a `.scratch` folder where the package is installed.
    path_temp_files : str
        Folder for temporary files (`_survey_kit_path_temp_files_`). Default
        is `temp_files` in data_root.
    code_root : str
        The package's own folder, set on import.
    cpus : int
        CPUs to use, which is also the thread limit for polars, numpy,
        LightGBM and others (`_survey_kit_n_cpus_`). By default the first of
        POLARS_MAX_THREADS, OMP_NUM_THREADS, NUMEXPR_NUM_THREADS,
        MKL_NUM_THREADS and OPENBLAS_NUM_THREADS that is set, or else every
        CPU. Setting it sets all five, but libraries already loaded can keep
        their old limit (polars does), so set it first or in the environment.
    ram : int
        Memory in bytes (`_survey_kit_ram_`). Default is the machine's total.
    mem_in_gb, mem_in_mb, mem_in_kb : int
        ram in other units, rounded down (read-only).
    stata_path : str
        The Stata installation folder, for the Stata adapters
        (`_survey_kit_stata_path_`). Default is "".
    stata_edition : str
        The Stata edition: "be", "se" or "mp" (`_survey_kit_stata_edition_`).
        Default is "".

    Examples
    --------
    >>> from survey_kit import config
    >>> config.data_root = "/projects/data/myproject"
    >>> config.cpus = 16
    >>> print(config.path_temp_files)
    /projects/data/myproject/temp_files

    The same from the shell, before Python starts:

    ```bash
    export _survey_kit_data_root_="/projects/data/myproject"
    export _survey_kit_n_cpus_=16
    ```
    """

    # parameter_files : dict
    #     Dictionary of parameter file paths. Set via `_survey_kit_parameter_files_`.
    #     Default is {}.
    # pbs_log_path : str
    #     Path for PBS job logs. Set via `_survey_kit_pbs_log_path_`.
    #     Default is "".
    # versions : list
    #     (IGNORE - INTENDED FOR FUTURE USE)
    #     List of version strings (e.g., ["V3", "V2"]). Used to construct
    #     versioned data paths. Set via `_survey_kit_versions_`. Default is [].
    # latest_version : str
    #     (IGNORE - INTENDED FOR FUTURE USE)
    #     Most recent version string from versions list (read-only).
    # data_with_version : str
    #     (IGNORE - INTENDED FOR FUTURE USE)
    #     Path combining data_root with latest_version (read-only).

    _code_root_key = "_survey_kit_code_root_"
    _data_root_key = "_survey_kit_data_root_"
    _version_key = "_survey_kit_versions_"
    _cpus_key = "_survey_kit_n_cpus_"
    _path_temp_files_key = "_survey_kit_path_temp_files_"
    _ram_key = "_survey_kit_ram_"
    _parameter_files_key = "_survey_kit_parameter_files_"
    _pbs_log_path_key = "_survey_kit_pbs_log_path_"
    _stata_path_key = "_survey_kit_stata_path_"
    _stata_edition_key = "_survey_kit_stata_edition_"

    code_root = TypedEnvVar(_code_root_key, default="", convert=str)
    data_root = TypedEnvVar(_data_root_key, default="", convert=str)
    versions = TypedEnvVar(_version_key, default=[], convert=list)

    _path_temp_files = TypedEnvVar(_path_temp_files_key, "", str)
    _cpus = TypedEnvVar(_cpus_key, None, int)
    ram = TypedEnvVar(_ram_key, psutil.virtual_memory().total, convert=int)
    parameter_files = TypedEnvVar(_parameter_files_key, {}, convert=dict)
    pbs_log_path = TypedEnvVar(_pbs_log_path_key, "", str)
    stata_path = TypedEnvVar(_stata_path_key, default="", convert=str)
    stata_edition = TypedEnvVar(_stata_edition_key, default="", convert=str)

    _cpu_env_vars = [
        "POLARS_MAX_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
    ]

    def _cpus_default(self) -> int:
        _cpus_to_set = 0
        for vari in self._cpu_env_vars:

            if _cpus_to_set == 0:
                env_value = os.getenv(vari)
                if env_value is not None:
                    try:
                        _cpus_to_set = int(env_value)
                        from .. import logger
                        logger.info(f"Setting survey-kit cpus from env var {vari}={_cpus_to_set}")

                    except ValueError:
                        # Ignore invalid values and continue
                        pass

        if _cpus_to_set > 0:
            self.cpus = _cpus_to_set
        else:
            self.cpus = os.cpu_count()

        return self.cpus

    @property
    def latest_version(self) -> str:
        versions = self.versions

        if len(versions):
            return versions[0]

        return ""

    @property
    def data_with_version(self) -> str:
        versions = self.versions

        output = self.data_root
        if len(versions):
            latest = str(versions[0])
            output = os.path.join(output, latest)

        return output

    

    @property
    def cpus(self) -> int:
        value = self._cpus
        if value is None:
            return self._cpus_default()
        return value

    @cpus.setter
    def cpus(self, value: int):
        self._cpus = value

        self._set_thread_limits()

    @property
    def path_temp_files(self) -> int:
        if self._path_temp_files != "":
            return self._path_temp_files
        else:
            if self.data_root == "":
                from .. import logger

                message = "You must set Configs().data_root to get a default temp file directory"
                logger.error(message)
                raise Exception(message)

            return Path(self.data_root) / "temp_files"

    @path_temp_files.setter
    def path_temp_files(self, value: str):
        self._path_temp_files = value

    def _set_thread_limits(self):
        n_cpus = self.cpus

        for vari in Config._cpu_env_vars:
            os.environ[vari] = str(n_cpus)

        #   Limited to fewer cores than the machine has - typically one of
        #       several worker processes sharing it (e.g. SRMI.Parallel's
        #       implicate workers). Idle OpenMP threads then sleep instead
        #       of spinning: several OpenMP runtimes get loaded (the
        #       system's, scikit-learn's bundled copy, ...), each with its
        #       own pool, and spinning pools across processes oversubscribe
        #       the cores - LightGBM imputations went from ~6s to several
        #       minutes with 4 workers. Not set when using the whole
        #       machine, where spinning is faster (~20% for LightGBM). Only
        #       a default: an OMP_WAIT_POLICY already set is kept. Takes
        #       effect for OpenMP runtimes not yet loaded.
        if n_cpus < (os.cpu_count() or n_cpus):
            os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

    @property
    def mem_in_gb(self) -> int:
        return self._mem("gb")

    @property
    def mem_in_mb(self) -> int:
        return self._mem("mb")

    @property
    def mem_in_kb(self) -> int:
        return self._mem("kb")

    def _mem(self, unit: str) -> int:
        unit = unit.lower()

        if unit == "gb":
            power = 3
        elif unit == "mb":
            power = 2
        elif unit == "kb":
            power = 1
        else:
            from .. import logger

            message = f"Must pass kb, mb, or gb ({unit})"

            logger.error(message)
            raise Exception(message)

        return int(self.ram / 1024**power)

    def path_temp_with_random(
        self, as_parquet: bool = False, underscore_prefix: bool = False
    ) -> str:
        """
        A path for a new temporary file in path_temp_files (not created).

        Parameters
        ----------
        as_parquet : bool, optional
            Add .parquet extension. Default is False.
        underscore_prefix : bool, optional
            Prefix filename with underscore. Default is False.

        Returns
        -------
        str
            Full path to a uniquely-named temporary file.

        Examples
        --------
        >>> config.path_temp_with_random()
        '/data/temp_files/abc123xyz'

        >>> config.path_temp_with_random(as_parquet=True)
        '/data/temp_files/abc123xyz.parquet'
        """
        if as_parquet:
            parquet_suffix = ".parquet"
        else:
            parquet_suffix = ""

        if underscore_prefix:
            prefix = "_"
        else:
            prefix = ""

        return os.path.normpath(
            f"{self.path_temp_files}/{prefix}{next(tempfile._get_candidate_names())}{parquet_suffix}"
        )

    def clean_temp_directory(self, clean_older_than_days: int = 7):
        """
        Delete old files from path_temp_files, at most once a day.

        Parameters
        ----------
        clean_older_than_days : int, optional
            Delete files older than this. Default is 7.
        """
        from .. import logger

        try:
            path_to_clean = self.path_temp_files

            CleanTempDirectory.clean_old_files(
                temp_dir_path=path_to_clean, clean_older_than_days=clean_older_than_days
            )
        except Exception:
            from .. import logger

            logger.info("No temp directory to clean")


class CleanTempDirectory:
    LAST_CLEANED_FILE = "survey_kit_last_cleaned.txt"

    @staticmethod
    def clean_old_files(temp_dir_path: str, clean_older_than_days: int = 7):
        """
        Clean old files from temp directory, at most once per day.

        Parameters
        ----------
        temp_dir_path : str, optional
            Path to the temp directory. If None, uses the default temp path.
        clean_older_than_days : int, optional
            Delete files older than this many days. Default is 7.
        """
        from .. import logger

        # Convert to Path object and ensure it exists
        temp_dir_path = Path(temp_dir_path)

        if not temp_dir_path.exists():
            logger.warning(f"Temp directory does not exist: {temp_dir_path}")
            return

        # Check if already cleaned today
        if CleanTempDirectory._already_cleaned_today(temp_dir_path):
            logger.info("Temp directory already cleaned today, skipping")
            return

        # Clean old files
        logger.info(
            f"Cleaning files older than {clean_older_than_days} days from {temp_dir_path}"
        )
        CleanTempDirectory._delete_old_files(temp_dir_path, clean_older_than_days)

        # Update last cleaned timestamp
        CleanTempDirectory._update_last_cleaned(temp_dir_path)

    @staticmethod
    def _already_cleaned_today(temp_dir_path: Path) -> bool:
        """Check if the temp directory was already cleaned today."""
        from .. import logger

        last_cleaned_file = temp_dir_path / CleanTempDirectory.LAST_CLEANED_FILE

        if not last_cleaned_file.is_file():
            return False

        try:
            last_cleaned_str = last_cleaned_file.read_text().strip()
            last_cleaned = datetime.strptime(last_cleaned_str, "%Y-%m-%d").date()
            current_date = datetime.now().date()

            return last_cleaned == current_date
        except Exception as e:
            logger.warning(f"Error reading last cleaned file: {e}")
            return False

    @staticmethod
    def _update_last_cleaned(temp_dir_path: Path):
        """Update the last cleaned timestamp file."""
        from .. import logger

        last_cleaned_file = temp_dir_path / CleanTempDirectory.LAST_CLEANED_FILE
        current_date = datetime.now().date().strftime("%Y-%m-%d")

        try:
            last_cleaned_file.write_text(current_date)
            logger.info(f"Updated last cleaned timestamp to {current_date}")
        except Exception as e:
            logger.error(f"Error updating last cleaned file: {e}")

    @staticmethod
    def _delete_old_files(temp_dir_path: Path, clean_older_than_days: int = 7):
        """
        Recursively delete files older than specified days from temp directory.

        Parameters
        ----------
        temp_dir_path : Path
            Path to clean
        clean_older_than_days : int, optional
            Delete files older than this many days. Default is 7.
        """
        from .. import logger

        current_date = datetime.now().date()

        try:
            for entry in temp_dir_path.iterdir():
                try:
                    # Skip the last cleaned file itself
                    if (
                        entry.is_file()
                        and entry.name == CleanTempDirectory.LAST_CLEANED_FILE
                    ):
                        continue

                    if entry.is_file():
                        days_since_modified = (
                            current_date
                            - datetime.fromtimestamp(entry.stat().st_mtime).date()
                        ).days

                        if days_since_modified > clean_older_than_days:
                            logger.info(f"Removing old file: {entry}")
                            try:
                                entry.unlink()
                            except Exception as e:
                                logger.warning(f"Failed to remove {entry}: {e}")

                    elif entry.is_dir():
                        # Recursively clean subdirectories
                        CleanTempDirectory._delete_old_files(
                            entry, clean_older_than_days
                        )

                        # Delete empty directories
                        try:
                            if not any(entry.iterdir()):  # Check if directory is empty
                                logger.info(f"Deleting empty directory: {entry}")
                                entry.rmdir()
                        except Exception as e:
                            logger.warning(f"Failed to delete directory {entry}: {e}")

                except Exception as e:
                    logger.warning(f"Error processing {entry}: {e}")
        except Exception as e:
            logger.error(f"Error scanning directory {temp_dir_path}: {e}")
