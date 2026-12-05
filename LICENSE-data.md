# Licence for data and figures

The derived data and figures in this repository are licensed under the Creative Commons Attribution 4.0 International licence (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/

This covers:

- `results/`: tables, summaries and figures, and the per-shot cache bundle published with the paper (`results/cache/`, packed by `scripts/make_cache_bundle.sh`);
- `splits/`: the split manifests;
- `app/data/`: the data files of the web app;
- `docs/data_inventory.json` and `docs/data_inventory.md`.

The code (everything else, including `src/`, `scripts/`, `tests/` and `app/streamlit_app.py`) is under the MIT licence in `LICENSE`.

## Source data

These files are derived from Google Quantum AI, *Data for "Quantum error correction below the surface code threshold"*, Zenodo, version 1.0.0, https://doi.org/10.5281/zenodo.13273331, licensed under CC BY 4.0. The dataset accompanies Google Quantum AI and Collaborators, "Quantum error correction below the surface code threshold", *Nature* 638, 920-926 (2025), https://doi.org/10.1038/s41586-024-08449-y. `docs/archive_README.txt` is a copy of the dataset's README, reproduced under the same licence. Google Quantum AI does not endorse this work.

## How to attribute

Cite this repository (`CITATION.cff`) and the source dataset above.
