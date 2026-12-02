from __future__ import annotations

import os
import sys
from pathlib import Path

from PySide6.QtCore import QProcess, QProcessEnvironment


def start_package_module(
    process: QProcess,
    root: Path,
    module: str,
    arguments: list[str] | None = None,
) -> None:
    """Start an application CLI without depending on a ``scripts`` directory.

    The explicit PYTHONPATH makes the same command work both from a source
    checkout (``src`` layout) and from the portable client distribution where
    the package is placed next to the launcher.
    """

    root = Path(root).resolve()
    environment = QProcessEnvironment.systemEnvironment()
    import_roots = [root / "src", root]
    existing = environment.value("PYTHONPATH")
    python_path = os.pathsep.join(
        [str(path) for path in import_roots if path.exists()]
        + ([existing] if existing else [])
    )
    environment.insert("PYTHONPATH", python_path)
    environment.insert("PYTHONIOENCODING", "utf-8")
    process.setProcessEnvironment(environment)
    process.setWorkingDirectory(str(root))
    process.start(sys.executable, ["-m", module, *(arguments or [])])
