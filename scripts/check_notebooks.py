"""Validate JSON, notebook structure, and per-cell Python syntax without data/GPU.

Run from any location: python scripts/check_notebooks.py
Requires nbformat (installed by the all/dev extra).
"""
from pathlib import Path

import nbformat

notebooks = Path(__file__).resolve().parents[1] / "notebooks"
count = 0
for path in sorted(notebooks.rglob("*.ipynb")):
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    for n, cell in enumerate(nb.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"{path.name}, cell {n}", "exec")
            if cell.outputs or cell.execution_count is not None:
                raise AssertionError(f"Notebook must be committed without outputs: {path}")
    count += 1
    print(f"PASS {path.name} ({len(nb.cells)} cells)")
if count < 9:
    raise AssertionError(f"Expected at least 9 notebooks, got {count}")
