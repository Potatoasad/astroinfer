"""Execute every documentation example on its own, each in a fresh Jupyter kernel.

    uv run --with nbclient --with ipykernel --with nbformat python scripts/check_docs.py [name ...]

The units are:

    every page of docs/ with code cells, run from the page's folder as Jupyter Book runs it;
    every tab of the landing page (docs/index.md): its setup cells, then the cells from one
        run_snippet(...) to the next, so that no tab depends on names left by another;
    every tutorial, exported by scripts/export_tutorials.py to docs/examples/<name>.ipynb.

A cell tagged raises-exception must raise, and every other cell must run without an error.
Names on the command line select the units whose name contains one of them. The script exits
non-zero when any unit fails. The gravitational-wave notebooks in docs/examples/gw are not
run: their outputs are committed, made by scripts/export_gw_examples.py, and several need saved
data or Julia.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SKIP = ("_build", "_prototype", "snippets")
CELL = re.compile(r"```\{code-cell\} python\n((?::[^\n]*\n)*)(.*?)\n```", re.DOTALL)
SNIPPET = re.compile(r"^run_snippet\(\s*['\"]([^'\"]+)", re.MULTILINE)


@dataclass
class Unit:
    name: str
    cwd: Path
    cells: list = field(default_factory=list)   # (source, tags)
    notebook: Path | None = None


def page_cells(path: Path):
    """``[(source, tags)]`` of the code cells of a MyST page."""
    out = []
    for options, source in CELL.findall(path.read_text()):
        tags = []
        for line in options.splitlines():
            key, _, value = line[1:].partition(":")
            if key.strip() == "tags":
                tags = [t.strip() for t in value.strip().strip("[]").split(",") if t.strip()]
        out.append((source, tags))
    return out


def page_units(path: Path) -> list[Unit]:
    cells = page_cells(path)
    if not cells:
        return []
    name = str(path.relative_to(DOCS))
    starts = [i for i, (src, _) in enumerate(cells) if SNIPPET.search(src)]
    if not starts:
        return [Unit(name, path.parent, cells)]
    setup = cells[:starts[0]]
    units = []
    for a, b in zip(starts, starts[1:] + [len(cells)]):
        tab = SNIPPET.search(cells[a][0]).group(1)
        units.append(Unit(f"{name} [{tab}]", path.parent, setup + cells[a:b]))
    return units


def tutorial_units() -> list[Unit]:
    subprocess.run([sys.executable, str(ROOT / "scripts" / "export_tutorials.py")], check=True,
                   stdout=subprocess.DEVNULL)
    out = []
    for nb in sorted((DOCS / "examples").glob("[0-9]*.ipynb")):
        out.append(Unit(f"examples/{nb.name}", nb.parent, notebook=nb))
    return out


def as_notebook(unit: Unit):
    if unit.notebook is not None:
        return nbformat.read(unit.notebook, as_version=4)
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    for source, tags in unit.cells:
        cell = nbformat.v4.new_code_cell(source)
        if tags:
            cell.metadata["tags"] = tags
        nb.cells.append(cell)
    return nb


def run(unit: Unit, timeout: int) -> tuple[str, bool, float, str]:
    """Execute one unit; ``(name, ok, seconds, message)``."""
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    start = time.time()
    nb = as_notebook(unit)
    client = NotebookClient(nb, timeout=timeout, kernel_name="python3",
                            resources={"metadata": {"path": str(unit.cwd)}})
    try:
        client.execute()
    except CellExecutionError as e:
        return unit.name, False, time.time() - start, _short(str(e))
    except Exception:  # noqa: BLE001 - a kernel that dies or times out is a failure too
        return unit.name, False, time.time() - start, _short(traceback.format_exc())
    for i, cell in enumerate(nb.cells):
        if cell.cell_type != "code" or "raises-exception" not in cell.metadata.get("tags", []):
            continue
        if not any(o.get("output_type") == "error" for o in cell.get("outputs", [])):
            first = cell.source.strip().splitlines()[0] if cell.source.strip() else ""
            return (unit.name, False, time.time() - start,
                    f"cell {i} is tagged raises-exception but ran without an error: {first}")
    return unit.name, True, time.time() - start, ""


def _short(text: str, lines: int = 30) -> str:
    text = re.sub(r"\x1b\[[0-9;]*m", "", text)
    kept = text.strip().splitlines()
    return "\n".join(kept if len(kept) <= lines else ["..."] + kept[-lines:])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("names", nargs="*", help="run only the units whose name contains one of these")
    parser.add_argument("--jobs", type=int, default=max(1, min(4, (os.cpu_count() or 2) // 2)))
    parser.add_argument("--timeout", type=int, default=1800, help="seconds allowed per cell")
    parser.add_argument("--no-tutorials", action="store_true", help="skip the exported tutorials")
    args = parser.parse_args()

    pages = sorted(p for p in DOCS.rglob("*.md") if not set(p.relative_to(DOCS).parts) & set(SKIP))
    units = [u for p in pages for u in page_units(p)]
    if not args.no_tutorials:
        units += tutorial_units()
    if args.names:
        units = [u for u in units if any(n in u.name for n in args.names)]
    print(f"running {len(units)} units with {args.jobs} kernels at a time", flush=True)

    failures = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run, u, args.timeout) for u in units]
        for future in as_completed(futures):
            name, ok, seconds, message = future.result()
            print(f"{'ok  ' if ok else 'FAIL'} {seconds:7.1f}s  {name}", flush=True)
            if not ok:
                failures.append((name, message))
    for name, message in sorted(failures):
        print(f"\n==== {name}\n{message}")
    print(f"\n{len(units) - len(failures)} of {len(units)} units ran", flush=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
