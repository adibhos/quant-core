"""Cross-validation inside a walk-forward window: purged, embargoed, blocked k-fold, and a tuner.

A walk-forward backtest refits a strategy on a trailing window and trades the next period. When a
strategy has a hyperparameter, choosing it on the same window that the model is fitted on, by
cross-validation, keeps every traded month out of sample with no separate development period.
Financial time series need two precautions that plain k-fold ignores (López de Prado 2018, ch. 7):

* **Blocked folds.** Each validation fold is one contiguous block of sessions; days are never
  shuffled, so serial dependence cannot carry information from a validation day to a neighbouring
  training day.
* **Purge and embargo.** Training sessions within ``embargo`` sessions of the validation block, on
  either side, are dropped. Features built on trailing windows (moving averages, z-scores, EW
  statistics) or labels built on forward windows would otherwise overlap the validation block.

Folds only ever index ``range(n)``: the window itself. Nothing after the window end can enter.

Choosing among candidates uses a **default-unless-clearly-better** rule: keep the default setting
unless the candidate with the best mean CV score beats it by more than one standard error of the
paired fold differences (candidate minus default, sd / sqrt(k)). With few folds and noisy scores the
"best" candidate is often best by luck; the rule makes the default the null hypothesis.

:class:`WalkForwardTuner` runs the selection at each refit date and keeps a log of every choice,
so a study can report how often each setting was chosen and how often the default was overruled.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    """One fold: positions (0..n-1) of the training and validation sessions within the window."""

    index: int
    train: np.ndarray
    validation: np.ndarray

    @property
    def train_segments(self) -> list[np.ndarray]:
        """The training sessions as contiguous runs (at most two for an interior validation block)."""
        return contiguous_segments(self.train)


def contiguous_segments(idx: np.ndarray) -> list[np.ndarray]:
    """Split sorted integer positions into runs of consecutive values."""
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) != 1) + 1
    return [seg for seg in np.split(idx, breaks)]


def blocked_kfold(n: int, k: int = 5, embargo: int = 0) -> list[Fold]:
    """k contiguous validation blocks covering ``range(n)``; training = the rest minus the embargo zone.

    Block sizes differ by at most one session (``numpy.array_split``). A training session is dropped
    if it lies within ``embargo`` sessions of the validation block on either side.
    """
    if k < 2:
        raise ValueError("k must be at least 2")
    if n < k:
        raise ValueError(f"cannot cut {n} sessions into {k} folds")
    if embargo < 0:
        raise ValueError("embargo must be >= 0")
    positions = np.arange(n, dtype=np.int64)
    folds = []
    for i, block in enumerate(np.array_split(positions, k)):
        lo, hi = int(block[0]) - embargo, int(block[-1]) + embargo
        train = positions[(positions < lo) | (positions > hi)]
        folds.append(Fold(i, train, block.copy()))
    return folds


@dataclass(frozen=True)
class Choice:
    """Outcome of :func:`default_unless_better` for one window."""

    chosen: Hashable
    default: Hashable
    best: Hashable                   # the candidate with the highest mean score (may not be chosen)
    candidates: tuple                # in the order given
    scores: np.ndarray               # (folds, candidates), non-finite already replaced by 0
    margin: float                    # mean(best) - mean(default)
    se: float                        # standard error of the paired fold differences best - default
    overruled: bool                  # True if the default was replaced

    @property
    def mean_scores(self) -> dict:
        return dict(zip(self.candidates, self.scores.mean(axis=0).tolist(), strict=True))

    def table(self) -> pd.DataFrame:
        """Fold-by-candidate scores with readable column labels."""
        return pd.DataFrame(self.scores, columns=[str(c) for c in self.candidates])


def default_unless_better(scores: Mapping[Hashable, Sequence[float]], default: Hashable) -> Choice:
    """Keep ``default`` unless the best-mean candidate beats it by more than one paired standard error.

    ``scores[c]`` holds one score per fold for candidate ``c`` (higher is better); all candidates
    must have the same number of folds. Candidates may be any hashable (tuples included). Non-finite
    fold scores count as 0 (e.g. a Sharpe ratio on a fold with no trades). Ties for best go to the
    default, then to the first candidate listed.
    """
    keys = tuple(scores)
    if default not in keys:
        raise ValueError("the default must be one of the candidates")
    lengths = {len(v) for v in scores.values()}
    if len(lengths) != 1:
        raise ValueError("every candidate needs the same number of fold scores")
    if lengths.pop() < 2:
        raise ValueError("need at least two folds of scores")
    table = np.column_stack([np.asarray(scores[c], dtype=float) for c in keys])
    table = np.where(np.isfinite(table), table, 0.0)
    means = table.mean(axis=0)
    d = keys.index(default)
    b = d if means[d] >= means.max() else int(np.argmax(means))
    diff = table[:, b] - table[:, d]
    margin = float(diff.mean())
    se = float(diff.std(ddof=1) / np.sqrt(len(diff)))
    overruled = bool(b != d and margin > se)
    return Choice(keys[b] if overruled else default, default, keys[b], keys, table, margin, se, overruled)


def cross_validate(n: int, candidates: Sequence[Hashable], default: Hashable,
                   score: Callable[[Hashable, Fold], float], k: int = 5, embargo: int = 0) -> Choice:
    """Score every candidate on every purged blocked fold of a window of ``n`` sessions, then choose.

    ``score(candidate, fold)`` must fit on ``fold.train`` only and return the validation score on
    ``fold.validation``. Positions are relative to the window start.
    """
    folds = blocked_kfold(n, k, embargo)
    table = {c: [score(c, f) for f in folds] for c in candidates}
    return default_unless_better(table, default)


@dataclass
class WalkForwardTuner:
    """Per-window hyperparameter choice for a walk-forward strategy, with a log of every decision.

    Call :meth:`tune` at each refit date with the window length and a scoring function; it returns the
    chosen candidate. :meth:`log` gives one row per refit for the study's report.
    """

    candidates: Sequence[Hashable]
    default: Hashable
    k: int = 5
    embargo: int = 0
    history: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.default not in self.candidates:
            raise ValueError("the default must be one of the candidates")

    def tune(self, as_of: pd.Timestamp, n: int, score: Callable[[Hashable, Fold], float]) -> Hashable:
        choice = cross_validate(n, self.candidates, self.default, score, self.k, self.embargo)
        means = choice.mean_scores
        self.history.append({"as_of": pd.Timestamp(as_of), "chosen": choice.chosen, "best": choice.best,
                             "overruled": choice.overruled, "margin": choice.margin, "se": choice.se,
                             "default_score": means[self.default], "best_score": means[choice.best],
                             **{f"score[{c}]": means[c] for c in self.candidates}})
        return choice.chosen

    def log(self) -> pd.DataFrame:
        return pd.DataFrame(self.history)

    def choice_counts(self) -> pd.Series:
        """How many windows chose each candidate (zero for never-chosen ones)."""
        chosen = [h["chosen"] for h in self.history]
        return pd.Series([chosen.count(c) for c in self.candidates], index=[str(c) for c in self.candidates])
