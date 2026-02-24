How to regenerate the project figures locally
================================================

Files
-----
- generate_figures_8512.py: generates the four PDF figures used in the notes.
- requirements_8512.txt: minimal Python dependencies.

Setup (recommended)
-------------------
python -m venv .venv
source .venv/bin/activate
pip install -r requirements_8512.txt

Run
---
python generate_figures_8512.py --out_dir .

This writes:
  btk_conductance.pdf
  btk_fano.pdf
  majorana_conductance.pdf
  majorana_fano.pdf

Optional: change parameters, e.g.
python generate_figures_8512.py --Z 0 0.5 1 2 5 --Gamma 0.15 --epsM 0 0.05 0.10 0.20
