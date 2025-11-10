"""Load the bundled Ultralytics package under the top-level `ultralytics` name."""

from importlib import util as _importlib_util
from pathlib import Path as _Path
import sys as _sys

_PKG_DIR = (_Path(__file__).resolve().parent / "ultralytics")
_SPEC = _importlib_util.spec_from_file_location(
    __name__,
    _PKG_DIR / "__init__.py",
    submodule_search_locations=[str(_PKG_DIR)],
)
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Unable to locate bundled ultralytics package at {_PKG_DIR}")

_MODULE = _importlib_util.module_from_spec(_SPEC)
_MODULE.__package__ = __name__
_MODULE.__path__ = [str(_PKG_DIR)]
_sys.modules[__name__] = _MODULE
_SPEC.loader.exec_module(_MODULE)
