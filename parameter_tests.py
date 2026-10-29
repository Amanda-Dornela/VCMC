#!/usr/bin/env python3
"""Run the optional VCMC clustering-parameter validation notebook."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def run() -> None:
    notebook_path = Path(__file__).resolve().parent / "parameter_tests.ipynb"
    if not notebook_path.is_file():
        raise FileNotFoundError(
            f"Parameter-test notebook not found: '{notebook_path}'."
        )

    # Parameter testing creates many figures. A non-interactive backend keeps
    # terminal execution portable and prevents a succession of GUI windows.
    os.environ.setdefault("MPLBACKEND", "Agg")

    with notebook_path.open("r", encoding="utf-8") as file:
        notebook = json.load(file)

    code_cells = [
        (cell_number, "".join(cell.get("source", [])))
        for cell_number, cell in enumerate(notebook.get("cells", []), start=1)
        if cell.get("cell_type") == "code"
    ]
    if not code_cells:
        raise ValueError("The parameter-test notebook has no code cells.")

    namespace = {
        "__name__": "__vcmc_parameter_tests__",
        "__file__": str(notebook_path),
    }

    print("VCMC parameter-validation suite")
    print("===============================")
    print(f"Notebook: {notebook_path.name}")
    print(f"Code cells: {len(code_cells)}")
    print(
        "This optional suite can take considerably longer than the final "
        "clustering workflow."
    )

    for position, (cell_number, source) in enumerate(code_cells, start=1):
        print(
            f"\nRunning parameter-test cell {position}/{len(code_cells)} "
            f"(notebook cell {cell_number})...",
            flush=True,
        )
        try:
            compiled = compile(
                source,
                f"{notebook_path}:cell_{cell_number}",
                "exec",
            )
            exec(compiled, namespace)
        except Exception as error:
            raise RuntimeError(
                f"Parameter testing failed in notebook cell {cell_number}: "
                f"{error}"
            ) from error

    print()
    print("Parameter-validation suite completed.")


def main() -> int:
    try:
        run()
    except KeyboardInterrupt:
        print("\nOperation cancelled by the user.", file=sys.stderr)
        return 130
    except ModuleNotFoundError as error:
        print(f"Error: missing Python package '{error.name}'.", file=sys.stderr)
        print(
            "Install the dependencies with "
            "'python3 -m pip install -r requirements.txt'.",
            file=sys.stderr,
        )
        return 1
    except Exception as error:
        if os.environ.get("VCMC_DEBUG") == "1":
            raise
        print(f"Error: {error}", file=sys.stderr)
        print(
            "Set VCMC_DEBUG=1 to display the complete traceback.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
