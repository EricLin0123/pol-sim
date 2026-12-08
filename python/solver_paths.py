"""Default paths to the CUDA executables produced by CMake."""

import os
from pathlib import Path


def default_solver_path(name: str) -> Path:
    root = Path(__file__).resolve().parents[1]
    if os.name == 'nt':
        return root / 'build-windows' / f'{name}.exe'
    return root / 'build' / name
