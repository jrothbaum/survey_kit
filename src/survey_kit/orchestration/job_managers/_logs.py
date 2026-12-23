"""Helpers shared by the job managers."""

from __future__ import annotations

import os


def read_and_delete(path: str) -> str:
    """A job's log file's contents ("" if there's none), deleting the file."""
    if path != "" and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            output = f.read()
        os.remove(path)
    else:
        output = ""

    return output
