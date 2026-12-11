"""Target bindings. Importing this package registers every experiment and binding.

Every module in validation/experiments/ and in this package is imported (alphabetically), so adding a layer
needs no edit here."""
import importlib
import pkgutil

from .. import experiments as _experiments

for _m in pkgutil.iter_modules(_experiments.__path__):
    importlib.import_module(f"{_experiments.__name__}.{_m.name}")
for _m in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{_m.name}")

# targets the circulation fit is tuned to count as same-source (validation/calibration.py)
from .. import calibration as _calibration  # noqa: E402
from ..registry import BINDINGS as _BINDINGS  # noqa: E402

_calibration.apply(_BINDINGS)
