"""
Lazy package exports (PEP 562), shared by every package in the backend.

A package lists the names it exports and the module that defines each one.
A name loads on first use, so importing one part of a package never depends on
every other part importing (or on their heavy dependencies being installed).

    __getattr__, __dir__ = lazy_exports(__name__, globals(), {"Name": ".module"}, ("subpackage",))
"""
import importlib
from typing import Any, Callable, Dict, Iterable, List, Mapping, Tuple


def lazy_exports(
    package: str,
    namespace: Dict[str, Any],
    exports: Mapping[str, str],
    subpackages: Iterable[str] = (),
) -> Tuple[Callable[[str], Any], Callable[[], List[str]]]:
    """
    :param package: the package's __name__ (relative module paths resolve against it)
    :param namespace: the package's globals(); a loaded name is cached there
    :param exports: public name -> module (relative, e.g. ".flight_models") that defines it
    :param subpackages: submodule names exposed as attributes
    :returns: the package's module-level __getattr__ and __dir__
    """
    subpackages = frozenset(subpackages)
    clashes = subpackages & set(exports)
    if clashes:
        raise ValueError(f"{package}: names both exported and a subpackage: {sorted(clashes)}")

    def __getattr__(name: str) -> Any:
        if name in subpackages:
            value = importlib.import_module(f".{name}", package)
        elif name in exports:
            value = getattr(importlib.import_module(exports[name], package), name)
        else:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        namespace[name] = value  # cached: later lookups skip __getattr__
        return value

    def __dir__() -> List[str]:
        return sorted({*namespace, *subpackages, *exports})

    return __getattr__, __dir__
