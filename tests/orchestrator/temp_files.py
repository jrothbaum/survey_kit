"""
The default temporary folder: private, cleaned of whole old runs only, and
replaced by path_temp_files or data_root. In its own TMPDIR.
"""

import os
import shutil
import tempfile
import time
from pathlib import Path

root = Path(tempfile.mkdtemp())
tempfile.tempdir = str(root)
for name in [k for k in os.environ if k.startswith("_survey_kit")]:
    del os.environ[name]

from survey_kit import config, logger  # noqa: E402

path = Path(config.path_temp_files)
assert path.parent == root and path.is_dir() and config.uses_default_temp_files
posix = hasattr(os, "getuid")
if posix:
    assert path.stat().st_mode & 0o777 == 0o700
    #   Opened up since: closed again
    path.chmod(0o755)
    assert Path(config.path_temp_files).stat().st_mode & 0o777 == 0o700

old = time.time() - 10 * 24 * 60 * 60


def run_folder(name, ages):
    folder = path / name / "sub"
    folder.mkdir(parents=True)
    for i, age in enumerate(ages):
        (folder / str(i)).write_text("x")
        os.utime(folder / str(i), (age, age))
    for made in (folder, path / name):
        os.utime(made, (old, old))


#   A run with anything new in it is kept whole
run_folder("old_run", [old, old])
run_folder("active_run", [old, time.time()])
config.clean_temp_directory()
assert not (path / "old_run").exists()
assert len(list((path / "active_run" / "sub").iterdir())) == 2

config.require_path_temp_files = True
try:
    config.path_temp_files
except ValueError as error:
    assert "config.path_temp_files" in str(error)
else:
    raise AssertionError("require_path_temp_files should raise")
config.data_root = str(root / "mine")
assert config.path_temp_files == root / "mine" / "temp_files" and not config.uses_default_temp_files
config.data_root = ""
config.require_path_temp_files = False

if posix:
    #   Someone else's link under the same name isn't followed
    (root / "elsewhere").mkdir()
    shutil.rmtree(path)
    path.symlink_to(root / "elsewhere")
    try:
        config.path_temp_files
    except PermissionError:
        pass
    else:
        raise AssertionError("a link should be refused")

shutil.rmtree(root)
logger.info("temp_files tests passed")
