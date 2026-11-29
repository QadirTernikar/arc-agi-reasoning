"""Execute every checked-in notebook in memory without changing its source."""

from pathlib import Path

import nbformat
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
for notebook in sorted((root / "notebooks").glob("*.ipynb")):
    document = nbformat.read(notebook, as_version=4)
    executed = NotebookClient(
        document, timeout=100, resources={"metadata": {"path": str(root)}}
    ).execute()
    assert any(cell.get("outputs") for cell in executed.cells if cell.cell_type == "code")
    print(f"PASS {notebook.name}", flush=True)
