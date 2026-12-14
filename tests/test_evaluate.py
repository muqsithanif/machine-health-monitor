import numpy as np
import pandas as pd
import pytest

from mhm.evaluate import (
    ALREADY_IN_ALARM,
    DETECTED,
    MISSED,
    NO_FAULT,
    evaluate,
    leaderboard,
    sustained_runs,
    threshold_from_healthy,
)
from mhm.simulate import HOURS_PER_SAMPLE


def truth_frame(n, onset=None, transients=()):
    faulty = np.zeros(n, dtype=bool)
    if onset is not None:
        faulty[onset:] = True
    is_transient = np.zeros(n, dtype=bool)
    is_transient[list(transients)] = True
    return pd.DataFrame({"faulty": faulty, "is_transient": is_transient})


def scores_high(n, *spans):
    scores = np.zeros(n)
    for a, b in spans:
        scores[a:b] = 10.0
    return scores


def run(scores, onset=None, **kw):
    transients = kw.pop("transients", ())
    return evaluate("d", "m", scores, truth_frame(len(scores), onset, transients), threshold=5.0, **kw)


def test_a_run_needs_enough_consecutive_flags():
    flags = np.zeros(50, dtype=bool)
    flags[[10, 11, 12, 14, 15, 16]] = True      # gap at 13
    flags[20:30] = True
    assert sustained_runs(flags, 6) == [(20, 29)]


def test_a_run_may_reach_the_end():
    assert sustained_runs(np.array([0, 1, 1, 1], dtype=bool), 3) == [(1, 3)]


def test_delay_runs_from_onset_to_the_sample_that_raises_the_alarm():
    # Flags start 30 samples after onset; the sixth one raises the alarm.
    ev = run(scores_high(200, (130, 200)), onset=100)
    assert ev.outcome == DETECTED
    assert ev.delay_hours == pytest.approx(35 * HOURS_PER_SAMPLE)


def test_an_alarm_before_the_fault_is_a_false_alarm_not_a_warning():
    # The defect this guards: the old evaluator credited this alarm with 60
    # samples of lead time.
    ev = run(scores_high(200, (40, 50), (130, 200)), onset=100)
    assert ev.false_alarms == 1
    assert ev.delay_hours == pytest.approx(35 * HOURS_PER_SAMPLE)


def test_an_alarm_already_active_at_onset_is_not_a_detection():
    ev = run(scores_high(200, (90, 200)), onset=100)
    assert ev.outcome == ALREADY_IN_ALARM
    assert ev.delay_hours is None
    assert ev.false_alarms == 1


def test_a_detector_that_never_fires_misses_the_fault():
    ev = run(np.zeros(200), onset=100)
    assert ev.outcome == MISSED
    assert ev.delay_hours is None
    assert ev.recall == 0.0


def test_an_alarm_on_a_healthy_machine_is_not_a_detection():
    ev = run(scores_high(200, (90, 110)))
    assert ev.outcome == NO_FAULT
    assert ev.false_alarms == 1
    assert ev.precision is None and ev.recall is None


def test_one_long_alarm_is_one_false_alarm():
    assert run(scores_high(200, (20, 80)), onset=100).false_alarms == 1


def test_warmup_and_commissioning_are_not_scored():
    scores = scores_high(200, (60, 70), (120, 200))
    scores[:50] = np.nan
    ev = run(scores, onset=100, commissioning=75)
    assert ev.false_alarms == 0
    assert ev.healthy_weeks == pytest.approx(25 * HOURS_PER_SAMPLE / (24 * 7))


def test_transients_flagged_are_counted_separately():
    assert run(scores_high(200, (40, 50)), onset=150, transients=[42, 43]).flagged_transients == 2


def test_threshold_comes_from_the_baseline_not_the_whole_run():
    scores = np.concatenate([np.random.default_rng(0).normal(1, 0.1, 300), np.full(700, 99.0)])
    assert threshold_from_healthy(scores, healthy_fraction=0.3) < 3.0


def test_threshold_ignores_nan_warmup():
    scores = np.concatenate([np.full(20, np.nan), np.full(280, 2.0), np.full(700, 99.0)])
    assert threshold_from_healthy(scores, 0.3) == pytest.approx(2.0)


def test_threshold_needs_something_to_work_with():
    with pytest.raises(ValueError):
        threshold_from_healthy(np.full(100, np.nan), 0.3)


def test_leaderboard_keeps_every_fault_and_excludes_healthy_machines():
    row = leaderboard([
        run(scores_high(200, (100, 200)), onset=100),
        run(np.zeros(200), onset=100),
        run(scores_high(200, (90, 200)), onset=100),
        run(scores_high(200, (50, 60))),
    ]).iloc[0]
    assert (row["faults"], row["detected"], row["missed"], row["in_alarm_before_fault"]) == (3, 1, 1, 1)
    assert row["mean_recall"] == pytest.approx(round((1 + 0 + 1) / 3, 3))


def test_leaderboard_without_faults_reports_none():
    row = leaderboard([run(np.zeros(120))]).iloc[0]
    assert row["mean_precision"] is None and row["median_delay_h"] is None
