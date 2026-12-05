# Source Code and Simulation Results: Exceptional Mie Scattering by Dielectric Spheres

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24855983.svg)](https://doi.org/10.5281/zenodo.24855983)

Code accompanying the article *Exceptional Mie Scattering by Dielectric Spheres*, archived on Zenodo at [doi:10.5281/zenodo.24855983](https://doi.org/10.5281/zenodo.24855983). The notebooks are published at https://tfp-photonics.github.io/exceptional-mie-scattering/.

## Contents

- `notebooks/`: Python scripts (jupytext percent format) that reproduce the figures
  - `mie.py`: Mie coefficients, pole search and EP locations
  - `01_analytical.py`: EP3 locations and radial field profiles (`EP_locations.pdf`, `Radial_Profiles.pdf`)
  - `02_numerics.py`: resonances around an EP3 (`main_fig.pdf`)
  - `03_riemann_surface.py`: Blender rendering of the Riemann surface used in `fig1_revD`
- `figures/`: the figures of the article
- `scripts/prepare_notebooks.py`: converts the scripts to `.ipynb` files for the website
- `index.md`, `mie.md`, `myst.yml`: the [MyST](https://mystmd.org) website

## Running the notebooks

The Python environment is managed with [uv](https://docs.astral.sh/uv/). The figures use the SciencePlots `science` style, which requires a LaTeX installation.

```bash
uv sync
cd notebooks
uv run 01_analytical.py
uv run 02_numerics.py
```

The scripts can also be opened as notebooks with jupytext.

## Website

The website is built and deployed to GitHub Pages on every push to `main`, executing the first two notebooks. To preview it locally:

```bash
uv run python scripts/prepare_notebooks.py
uv run myst start --execute
```

With [mise](https://mise.jdx.dev), `mise run site` does both.
