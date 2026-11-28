# CA1 state changes

The primary study asks whether allowing one conditional interaction to change improves out-of-sample prediction when single-cell and pairwise dependence can already vary. The [protocol](PROTOCOL.md) covers the binary recording, the reward-switch recordings, the held-out units, and the decision rules. The [alignment record](source_alignment.md), [continuous controls](continuous_checks.md), and [shape challenge](shape_experiment.md) identify the subsequent analyses.

Use the DVC source from this checkout. The study imports the native conditional edge trajectories, switching C-vines, and fixed-margin binary tables from src/dvc_package/modulation. The analysis ran with Python 3.10.13, NumPy 2.2.6, SciPy 1.15.3, and h5py 3.13.0. The archive reader also uses fsspec, and the public download tools use requests. Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1 per worker.

## Reproduce the analyses

The commands below run from this directory with the repository's src in PYTHONPATH. STUDY is a writable study directory. MATRIX is data_mouse_hippocampus.mat from [Lynn's public data](https://github.com/ChrisWLynn/Minimal_computation). Its SHA-256 is 909bc6dde01529b84c99d4959f93a2dbff1c6f3968aec6b8aa91707e4cbaa949. Output datasets and simulations are separate from the repository.

~~~bash
export PYTHONPATH="$(git rev-parse --show-toplevel)/src:$PWD"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$STUDY/output/reward" "$STUDY/summary"
python -m pytest -q test_binary.py test_reward.py
python binary.py "$MATRIX" "$STUDY/output/binary_real.json" real
for k in 0 1 2 3; do
  python binary.py "$MATRIX" "$STUDY/output/binary_sim_$k.json" simulate --shard "$k" --shards 4 --workers 4
  python binary_profile.py "$MATRIX" "$STUDY/output/profile_$k.json" --shard "$k" --shards 4 --workers 4
done
python binary_information.py "$MATRIX" "$STUDY/output/binary_information.json"
~~~

The continuous acquisition uses the authors' original session files for aligned fluorescence, position and reward timing. The DANDI release supplies the cohort inventory and NWB position fingerprints. The input extractor reads only cell activity, position, speed and lap identity into the predictor files. Use roughly 40 GB of temporary space for the two releases and their downloads. [Figshare recordings](https://doi.org/10.25452/figshare.plus.27098065), [DANDI release](https://doi.org/10.48324/dandi.001361/0.250406.0045)

~~~bash
python fetch_reward.py "$STUDY/data"
for day in 5 6; do
  python fetch_original.py "$day" "$STUDY/original"
  python reward_inputs.py "$day" "$STUDY/original/day$day.pickle" "$STUDY/data" "$STUDY/aligned"
done
for f in "$STUDY"/aligned/*.npz; do
  name=$(basename "$f" .npz)
  python reward_fit.py "$f" "$STUDY/output/reward/$name.json"
done
python reward_labels.py "$STUDY/original" "$STUDY/data" "$STUDY/output/reward" verification/reward_forecast_lock.json "$STUDY/output/reward_labels.json"
python continuous_controls.py fields "$STUDY/aligned" "$STUDY/output/field_baseline.json"
for k in 0 1 2 3; do
  python continuous_controls.py sim "$STUDY/aligned" "$STUDY/output/continuous_controls_$k.json" --shard "$k" --shards 4 --workers 4
done
python moment_comparator.py "$STUDY/aligned" "$STUDY/output" "$STUDY/output/moment.json"
for k in 0 1 2 3 4 5; do
  python shape_test.py "$STUDY/output/shape_$k.json" --shard "$k" --shards 6 --workers 4
done
python summarize.py "$STUDY/output" "$STUDY/summary"
python summarize_followups.py "$STUDY/output" "$STUDY/summary/followups.json"
python verify.py "$STUDY" "$MATRIX" "$STUDY/summary/verification.json"
~~~

The original 22 forecast hashes were committed before reward labels were opened. Changing a platform or estimator can change the serialized scores and invalidate those hashes. The verification command independently refits representative raw outcomes and compares with a numerical tolerance. The paper repository holds the study report, figure and compact numeric outputs in projects/vine_modulation_20261109/verification/ca1_state_shift.

## Bounded modulation on a specified edge

The [bounded-feature study](PERCENTILE_FEATURES.md) compares two ways to estimate the same conditional vine pair. Its expanded candidates include `rank_linear` and `rank_quadratic`, standardized polynomials of the conditioning percentile. The original normal-score features remain available. Each method selects its feature and boundary on validation data. To reproduce the paired simulation and its known-margin population diagnostic, use the same environment and thread settings as above.

~~~bash
mkdir -p "$STUDY/rank_shapes/parts" "$STUDY/rank_shapes/summary"
python rank_shape_study.py "$STUDY/rank_shapes/parts/trials_0.json" --workers 4
python summarize_rank_shapes.py "$STUDY/rank_shapes/parts" "$STUDY/rank_shapes/summary"
python rank_shape_projection.py "$STUDY/rank_shapes/summary/population.json"
~~~

For distributed runs, pass `--shards N --shard I` to the study and give each part a unique `trials_I.json` name. The summarizer checks the complete set of 1,440 dataset keys. Figure source and compact summaries are under `verification/bounded_modulation` in the companion manuscript repository.
