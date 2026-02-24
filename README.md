# 8.512 Transport Project (Code Only)

This repository contains the code used to generate the figure outputs for the 8.512 final project on Andreev scattering, shot noise, and Majorana transport signatures.

## Contents

- `generate_figures_8512.py`
  - Generates Section B figures:
    - `btk_conductance.pdf`
    - `btk_fano.pdf`
    - `majorana_conductance.pdf`
    - `majorana_fano.pdf`
- `generate_figures_8512_sectionC.py`
  - Generates Section C figures:
    - `kitaev_splitting_vs_L.pdf`
    - `kitaev_conductance_compare.pdf`
    - `kitaev_fano_compare.pdf`
- `requirements_8512.txt`
  - Pinned Python dependencies for reproducibility.
- `run_all.sh`
  - One-command script to generate all seven PDFs.
- `sectionC_expected_params.txt`
  - Reference values expected from default Section C run.

## Reproducible setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements_8512.txt
```

## Generate all figures

```bash
./run_all.sh
```

By default this writes all PDFs to `./figures_out`.

## Generate scripts individually

```bash
python generate_figures_8512.py --out_dir figures_out
python generate_figures_8512_sectionC.py --out_dir figures_out
```

## Reference Section C defaults

Default Section C parameters:
- `t = 1.0`
- `Delta = 1.0`
- `mu = 1.8`
- `gamma = 0.15`
- `Vmax = 1.0`
- `nE = 700`
- `fit_Emax = 0.15`
- `fit_weight_E = 0.05`

Expected fitted values from defaults are recorded in `sectionC_expected_params.txt`.
