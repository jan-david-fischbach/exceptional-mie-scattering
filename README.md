# Exceptional Mie Scattering by Dielectric Spheres

Manuscript, figures and code for the article *Exceptional Mie Scattering by Dielectric Spheres*.

## Contents

- `article.md`: the manuscript, written in [MyST Markdown](https://mystmd.org)
- `myst.yml`: project configuration (authors, PDF and website export)
- `miep.bib`: bibliography
- `appendix.mjs`: MyST plugin that letters the appendices on the website and keeps appendix references linked in the PDF
- `figures/`: figures used in the manuscript
- `notebooks/`: Python scripts (jupytext percent format) that reproduce the figures
  - `mie.py`: Mie coefficients, pole search and EP locations
  - `01_analytical.py`: EP3 locations and radial field profiles (`EP_locations.pdf`, `Radial_Profiles.pdf`)
  - `02_numerics.py`: resonances around an EP3 (`main_fig.pdf`)
  - `03_riemann_surface.py`: Blender rendering of the Riemann surface used in `fig1_revD`

## Reproducing the figures

The Python environment is managed with [uv](https://docs.astral.sh/uv/).

```bash
uv sync
uv run notebooks/01_analytical.py
uv run notebooks/02_numerics.py
```

The scripts can also be opened as notebooks with jupytext.

## Building the manuscript

```bash
uv run myst build --pdf    # PDF (requires a LaTeX installation)
uv run myst start          # local preview of the website
```

With [mise](https://mise.jdx.dev), `mise run pdf` installs the required TeX packages and builds the PDF.

The website is built and deployed to GitHub Pages on every push to `main`.
