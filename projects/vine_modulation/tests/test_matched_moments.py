"""Independent checks on the continuous moment comparators and their archived inputs."""

import csv
from pathlib import Path
import sys

import numpy as np
import pytest

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "state_shift"))
import fig3_moment
import matched_forecast
from summarize_matched import read_parts


def test_exact_segmentation_with_and_without_jump_penalty():
    x = np.tile(np.array([-1.0, 1.0])[None, :, None], (6, 1, 1))
    slopes = np.array([0.0, 0.0, 0.0, 0.7, 0.7, 0.7])
    y = x[:, :, 0] * slopes[:, None]
    choices, losses = fig3_moment.segments(x, y)
    estimate = fig3_moment.best_path(choices, losses, 0.05)
    np.testing.assert_allclose(estimate[:, 0], slopes, atol=1.0e-7)
    pooled = fig3_moment.best_path(choices, losses, 100.0)
    np.testing.assert_allclose(pooled[:, 0], 0.35, atol=1.0e-7)


def test_matched_conditions_use_same_draws_and_postchange_observations():
    for law in matched_forecast.LAWS:
        persistent, cut, seed = matched_forecast.generate(100, law, "persistent", 7)
        reversing, other_cut, other_seed = matched_forecast.generate(
            100, law, "reversal", 7
        )
        assert (cut, seed) == (other_cut, other_seed)
        for stable_role, changing_role in zip(persistent, reversing):
            for a, b in zip(stable_role, changing_role):
                np.testing.assert_array_equal(a[:, :2], b[:, :2])
            np.testing.assert_array_equal(stable_role[cut:], changing_role[cut:])


def test_replays_archived_timing_dataset_and_example_path():
    evidence = PROJECT / "figures" / "evidence"
    fig3_moment.initialize(PROJECT / "state_shift" / "timing_replay_anchors.json")
    result = fig3_moment.fit_one(("abrupt", 0.6, 100, 980000))
    assert result["status"] == "fit"
    assert max(result["oracle_error"], result["window_error"]) <= 1.0e-5
    with (
        evidence / "figures" / "known_edge_examples_with_moments.tsv"
    ).open() as handle:
        expected = [
            float(r["moment"])
            for r in csv.DictReader(handle, delimiter="\t")
            if r["design"] == "abrupt"
        ]
    np.testing.assert_allclose(result["slope"], expected, atol=1.0e-6, rtol=0)


@pytest.mark.parametrize("law,rep", [("gaussian", 33), ("clayton_mixture", 7)])
def test_replays_four_scores_from_archived_forecast(law, rep):
    evidence = PROJECT / "figures" / "evidence" / "matched_forecast_trials.csv"
    with evidence.open() as handle:
        expect = next(
            r
            for r in csv.DictReader(handle)
            if r["n"] == "100"
            and r["law"] == law
            and int(r["rep"]) == rep
            and r["case"] == "reversal"
        )
    result = matched_forecast.fit_one((100, law, "reversal", rep))
    assert result["true_cut"] == int(expect["true_cut"])
    for method in ("vine", "moment"):
        fitted = result[method]
        assert fitted["boundary"] == int(expect[method + "_boundary"])
        for metric in ("changing_brier", "persistent_brier", "conditional_log"):
            assert fitted[metric] == pytest.approx(
                float(expect[method + "_" + metric]), abs=2.0e-7, rel=0
            )


def test_missing_or_duplicated_replicates_are_rejected(tmp_path):
    (tmp_path / "a.json").write_text('[{"rep":0}]')
    with pytest.raises(ValueError, match="Incomplete"):
        read_parts(tmp_path, "*.json", ("rep",), {(0,), (1,)})
    (tmp_path / "b.json").write_text('[{"rep":0}]')
    with pytest.raises(ValueError, match="Repeated"):
        read_parts(tmp_path, "*.json", ("rep",), {(0,)})
