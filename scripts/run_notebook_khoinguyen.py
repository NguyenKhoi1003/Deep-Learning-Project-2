"""Execute a notebook using the project kernel and local Jupyter directories."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for key, relative in {
    "JUPYTER_CONFIG_DIR": ".cache/jupyter/config",
    "JUPYTER_DATA_DIR": ".venv_task2/share/jupyter",
    "JUPYTER_RUNTIME_DIR": ".cache/jupyter/runtime",
    "IPYTHONDIR": ".cache/ipython",
    "MPLCONFIGDIR": ".cache/matplotlib",
}.items():
    folder = ROOT / relative
    folder.mkdir(parents=True, exist_ok=True)
    os.environ[key] = str(folder)

import nbformat
from nbclient import NotebookClient


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook", nargs="?", default="task2_preprocessing_khoinguyen.ipynb")
    args = parser.parse_args()
    source = ROOT / args.notebook
    notebook = nbformat.read(source, as_version=4)
    nbformat.validate(notebook)
    client = NotebookClient(notebook, timeout=3600, kernel_name="renewable-energy",
                            resources={"metadata": {"path": str(ROOT)}})
    client.execute()
    # Save only a completely executed notebook, avoiding partial/error outputs.
    nbformat.write(notebook, source)
    print(f"Executed {len(notebook.cells)} cells successfully: {source.name}")


if __name__ == "__main__":
    main()
