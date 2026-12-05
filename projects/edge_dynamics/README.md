# Dynamic vine copulas for tracking changes in dependence type

This project accompanies the study by Houman Safaai and Alessandro Marin Vargas. DVC-switch follows changes in the copula family or activity of each edge of a fixed vine. DVC-smooth fits parameter trajectories across windows. This is the edge-dynamics study. The companion study on changes in conditional modulation has its own [versioned project](https://github.com/KempnerInstitute/DVC/tree/vine-modulation-study-v7/projects/vine_modulation).

## Run a worked example

From a clone of this repository with NumPy, SciPy, PyTorch, Matplotlib, pandas, PyYAML, h5py and scikit-learn installed:

```sh
python projects/edge_dynamics/prepare_source.py . prepared-edge-study
cd prepared-edge-study
export PYTHONPATH="$PWD/src:$PWD"
python example.py
python -m pytest -q drafts/projects/order_revision/tests/test_dvc_numerical_fixes.py drafts/projects/order_revision/tests/test_dvc_gam_benchmark.py tests/test_allen_vbn_unit_rows.py
```

The example identifies the middle three of six windows as dependent and evaluates new observations. The preparer reconstructs the exact study sources from the public base commit and checks the hash of each file. Use the prepared directory for reproducing the published model choices. The library in this tag also includes the corrected Allen unit reader, Gaussian pair fit, Frank parameter map and finite-difference gradient used in the smooth edge fit.

## Replay a benchmark

From the prepared directory, `python -m drafts.projects.order_revision.run_dvc_gam --stage data --shard 0 --prefix benchmark --root work` creates the first family-switch dataset. Change the stage to `native` to fit the dynamic vines on those data. To fit the shared-regime alternatives, use `python drafts/v2/scripts/sa4_rs_vine.py --task 0 --prefix benchmark --root work` and `python drafts/v2/scripts/sa5_cp_vine.py --task 0 --prefix benchmark --root work`. GAM requires R and gamCopula 0.0-8.

For the six-agent scenario (datasets 120–159), extract the separate synthetic data archive `s4-agent-inputs.zip` directly into `work/` and skip the data stage. The original generator also used a global random stream. The manifest [agent_inputs.json](agent_inputs.json) records checksums for all 40 datasets. [Numerical verification](code_check.json) gives the regression results and the precision of independent refits. The article’s ancillary materials contain the individual simulation, mouse and sleep scores used in the figures.

The code is distributed under the repository's [MIT license](../../LICENSE).
