"""Windows long-path helpers (experiment dirs exceed MAX_PATH=260)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Union

PathLike = Union[str, Path]


def to_long_path(path: PathLike) -> str:
    """Return a filesystem path that works beyond Windows MAX_PATH."""
    p = str(Path(path))
    if os.name != "nt":
        return p
    # already extended
    if p.startswith("\\\\?\\") or p.startswith("\\\\.\\"):
        return p
    # UNC: \\server\share\... -> \\?\UNC\server\share\...
    if p.startswith("\\\\"):
        return "\\\\?\\UNC\\" + p.lstrip("\\")
    return "\\\\?\\" + str(Path(p).resolve())


def path_exists(path: PathLike) -> bool:
    return os.path.exists(to_long_path(path))


def ensure_parent(path: PathLike) -> None:
    parent = Path(path).parent
    os.makedirs(to_long_path(parent), exist_ok=True)
