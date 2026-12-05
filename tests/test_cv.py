"""Purged, embargoed blocked k-fold and the default-unless-better tuner."""

import numpy as np
import pandas as pd
import pytest

from quantcore.analysis.cv import (
    WalkForwardTuner,
    blocked_kfold,
    contiguous_segments,
    cross_validate,
    default_unless_better,
)

CASES = [(n, k, e) for n in (10, 63, 252, 315, 1260, 1261) for k in (2, 3, 5) for e in (0, 1, 5, 21)]


@pytest.mark.parametrize("n,k,embargo", CASES)
def test_no_training_index_in_or_near_its_validation_block(n, k, embargo):
    for fold in blocked_kfold(n, k, embargo):
        lo, hi = fold.validation.min(), fold.validation.max()
        assert len(fold.validation) == hi - lo + 1                      # contiguous block
        gap = np.minimum(np.abs(fold.train - lo), np.abs(fold.train - hi))
        inside = (fold.train >= lo) & (fold.train <= hi)
        assert not inside.any()
        assert (gap > embargo).all()                                    # nothing within the embargo


@pytest.mark.parametrize("n,k,embargo", CASES)
def test_no_fold_sees_data_after_the_window_end(n, k, embargo):
    for fold in blocked_kfold(n, k, embargo):
        assert fold.train.size == 0 or (fold.train.min() >= 0 and fold.train.max() < n)
        assert fold.validation.min() >= 0 and fold.validation.max() < n


@pytest.mark.parametrize("n,k,embargo", CASES)
def test_validation_blocks_partition_the_window_in_time_order(n, k, embargo):
    folds = blocked_kfold(n, k, embargo)
    allv = np.concatenate([f.validation for f in folds])
    assert np.array_equal(allv, np.arange(n))                           # ordered, each day exactly once
    sizes = [len(f.validation) for f in folds]
    assert max(sizes) - min(sizes) <= 1
    for f in folds:                                                     # training = everything else, minus embargo
        expected = n - len(f.validation) - min(embargo, f.validation.min()) - min(embargo, n - 1 - f.validation.max())
        assert len(f.train) == expected
        assert len(f.train_segments) <= 2


def test_five_one_year_folds_of_a_five_year_window():
    folds = blocked_kfold(1260, 5, embargo=21)
    assert [len(f.validation) for f in folds] == [252] * 5
    assert [len(f.train) for f in folds] == [1008 - 21, 1008 - 42, 1008 - 42, 1008 - 42, 1008 - 21]
    assert [len(f.train_segments) for f in folds] == [1, 2, 2, 2, 1]


def test_contiguous_segments():
    segs = contiguous_segments(np.array([0, 1, 2, 7, 8, 10]))
    assert [s.tolist() for s in segs] == [[0, 1, 2], [7, 8], [10]]
    assert contiguous_segments(np.array([], dtype=int)) == []


def test_bad_arguments():
    with pytest.raises(ValueError):
        blocked_kfold(4, 5)
    with pytest.raises(ValueError):
        blocked_kfold(10, 1)
    with pytest.raises(ValueError):
        blocked_kfold(10, 2, embargo=-1)


def test_default_kept_when_the_best_is_not_clearly_better():
    # best beats default on average, but the fold differences are noisy: margin < one standard error
    c = default_unless_better({"a": [1.0, 0.0, 1.0, 0.0, 1.0], "default": [0.5] * 5,
                               "b": [0.9, 0.1, 0.9, 0.1, 0.9]}, "default")
    assert c.best == "a" and c.chosen == "default" and not c.overruled
    assert c.margin == pytest.approx(0.1)
    assert c.se > c.margin


def test_default_overruled_when_consistently_better():
    c = default_unless_better({"default": [0.1, 0.2, 0.0, 0.1, 0.2], "x": [0.6, 0.8, 0.5, 0.7, 0.75]}, "default")
    assert c.chosen == "x" and c.overruled and c.margin > c.se


def test_ties_and_non_finite_scores():
    c = default_unless_better({"x": [1.0, 1.0], "default": [1.0, 1.0]}, "default")
    assert c.best == "default" and c.chosen == "default"
    c = default_unless_better({"default": [np.nan, 0.0, 0.0], "x": [-1.0, np.inf, -1.0]}, "default")
    assert c.scores[0, 0] == 0.0 and c.scores[1, 1] == 0.0               # non-finite -> 0
    assert c.chosen == "default"
    with pytest.raises(ValueError):
        default_unless_better({"x": [1.0, 2.0]}, "default")
    with pytest.raises(ValueError):
        default_unless_better({"default": [1.0, 2.0], "x": [1.0]}, "default")


def test_tuple_candidates_work():
    grid = [(e, x, s) for e in (1.5, 2.0) for x in (0.0, 0.5) for s in (3, 4)]
    scores = {g: [0.0, 0.1, 0.0, 0.1, 0.0] for g in grid}
    scores[(1.5, 0.0, 3)] = [2.0, 2.1, 2.0, 2.2, 2.0]
    c = default_unless_better(scores, (2.0, 0.5, 4))
    assert c.chosen == (1.5, 0.0, 3)
    assert c.table().shape == (5, len(grid))


def test_cross_validate_scores_on_training_only():
    """The score function sees only purged training positions inside the window."""
    n, embargo, seen = 315, 21, []

    def score(cand, fold):
        assert fold.train.max() < n
        assert not np.intersect1d(fold.train, fold.validation).size
        seen.append((cand, fold.index))
        return float(cand)

    c = cross_validate(n, [0, 1, 2], 1, score, k=5, embargo=embargo)
    assert len(seen) == 15 and c.chosen == 2       # constant per-fold scores: SE 0, any margin wins


def test_tuner_log_and_counts():
    tuner = WalkForwardTuner(candidates=[10, 25, 50, 100], default=50, k=5, embargo=21)
    rng = np.random.default_rng(0)
    for month in pd.date_range("2020-01-01", periods=6, freq="MS"):
        tuner.tune(month, 1260, lambda c, f: float(c == 10) + 0.01 * rng.standard_normal())
    log = tuner.log()
    assert len(log) == 6 and (log["chosen"] == 10).all() and log["overruled"].all()
    assert tuner.choice_counts().to_dict() == {"10": 6, "25": 0, "50": 0, "100": 0}
    with pytest.raises(ValueError):
        WalkForwardTuner(candidates=[1, 2], default=3)
