"""Every module in this package registers its grammar(s) on import; ``load_all`` imports them all (new grammar files need no wiring)."""
from __future__ import annotations

import importlib
import pkgutil


def load_all() -> None:
    for m in pkgutil.iter_modules(__path__):
        importlib.import_module(f"{__name__}.{m.name}")
