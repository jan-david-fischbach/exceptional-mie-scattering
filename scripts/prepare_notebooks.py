"""Convert the jupytext scripts in notebooks/ to .ipynb files for the MyST website.

Each notebook gets a leading markdown cell with its page frontmatter. The .ipynb files
are written next to the scripts, so that `from mie import ...` works during execution.
"""

from pathlib import Path

import jupytext
import nbformat

NOTEBOOKS = Path(__file__).resolve().parent.parent / "notebooks"

PAGES = {
    "01_analytical": {
        "title": "Analytical EP3s",
        "intro": "Locates the EP3s of the TE resonances of a non-magnetic sphere analytically, "
        "estimates their quality factors, and generates `EP_locations.pdf` and `Radial_Profiles.pdf`.",
    },
    "02_numerics": {
        "title": "Resonances Around an EP3",
        "intro": "Tracks the poles of the Mie coefficient around the EP3 at $\\ell = 12$ "
        "and generates `main_fig.pdf`.",
    },
    "03_riemann_surface": {
        "title": "Riemann Surface",
        "intro": "Renders the Riemann surface of the three poles around the EP3 with Blender "
        "for the first figure. This notebook is not executed for the website.",
        "skip_execution": True,
    },
}

for name, page in PAGES.items():
    notebook = jupytext.read(NOTEBOOKS / f"{name}.py")
    notebook.metadata.pop("jupytext", None)
    frontmatter = f"title: {page['title']}"
    if page.get("skip_execution"):
        frontmatter += "\nexecute:\n  skip: true"
    notebook.cells.insert(0, nbformat.v4.new_markdown_cell(f"---\n{frontmatter}\n---\n\n{page['intro']}"))
    nbformat.write(notebook, NOTEBOOKS / f"{name}.ipynb")
    print(f"Wrote notebooks/{name}.ipynb")
