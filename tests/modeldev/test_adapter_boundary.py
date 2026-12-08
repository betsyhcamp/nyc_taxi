import ast
from pathlib import Path

import modeldev

_PACKAGE = Path(modeldev.__file__).parent


def _imported_modules(path: Path) -> list[str]:
    """The absolute module names a file imports, from its syntax tree."""
    modules: list[str] = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.append(node.module)
    return modules


def _from_fcstnyctaxi(modules: list[str]) -> list[str]:
    return [m for m in modules if m == "fcstnyctaxi" or m.startswith("fcstnyctaxi.")]


def test_only_the_adapter_imports_fcstnyctaxi() -> None:
    """A direct import elsewhere hides a dependency from the move out of this repo."""
    imports = {
        path.relative_to(_PACKAGE).as_posix(): _imported_modules(path)
        for path in _PACKAGE.rglob("*.py")
    }
    adapter = imports.pop("_train.py")

    assert _from_fcstnyctaxi(adapter), "the detector finds no import at all"
    assert any("modeldev._train" in modules for modules in imports.values())
    assert {
        name: _from_fcstnyctaxi(modules)
        for name, modules in imports.items()
        if _from_fcstnyctaxi(modules)
    } == {}
