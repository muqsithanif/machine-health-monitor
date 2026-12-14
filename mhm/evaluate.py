"""Score detectors by how long a developing fault goes unnoticed.

Accuracy is not used. In a run that is healthy for 60 % of its length, a
detector that never fires is right 60 % of the time and finds nothing.

The simulated sensors carry no trace of a fault before its onset, so an alarm
raised earlier cannot be a warning. It is a false alarm. The measure is
therefore the detection delay: the time from fault onset to the alarm.

Everything is scored after the commissioning window, because the alarm
threshold was taken from that window.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mhm.simulate import HOURS_PER_SAMPLE

DETECTED = "detected"
MISSED = "missed"
ALREADY_IN_ALARM = "in alarm before fault"
NO_FAULT = "no fault"


@dataclass(frozen=True)
class Evaluation:
    detector: str
    machine: str
    threshold: float
    outcome: str
    delay_hours: float | None          # onset to alarm; None unless detected
    precision: float | None            # None on a machine without a fault
    recall: float | None
    false_alarms: int                  # sustained alarms on a healthy machine
    healthy_weeks: float
    flagged_transients: int

    @property
    def has_fault(self) -> bool:
        return self.outcome != NO_FAULT

    def as_row(self) -> dict:
        def r(value, digits):
            return None if value is None else round(value, digits)

        return {
            "detector": self.detector,
            "machine": self.machine,
            "outcome": self.outcome,
            "delay_h": r(self.delay_hours, 1),
            "precision": r(self.precision, 3),
            "recall": r(self.recall, 3),
            "false_alarms": self.false_alarms,
            "healthy_weeks": r(self.healthy_weeks, 2),
            "flagged_transients": self.flagged_transients,
        }


def threshold_from_healthy(scores: np.ndarray, healthy_fraction: float, quantile: float = 0.995) -> float:
    """Set the alarm level from the commissioning period alone.

    Choosing it from the whole run, including the failure, would be tuning on
    the answer.
    """
    cut = max(10, int(len(scores) * healthy_fraction))
    window = scores[:cut]
    window = window[~np.isnan(window)]
    if window.size == 0:
        raise ValueError("no scored samples in the baseline window")
    return float(np.quantile(window, quantile))


def sustained_runs(flags: np.ndarray, consecutive: int) -> list[tuple[int, int]]:
    """(first, last) index of every run of at least `consecutive` flags.

    A single sample over the line is noise; several in a row are an alarm.
    """
    edges = np.diff(np.concatenate(([0], np.asarray(flags).astype(int), [0])))
    starts, ends = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1) - 1
    return [(int(a), int(b)) for a, b in zip(starts, ends) if b - a + 1 >= consecutive]


def evaluate(
    detector_name: str,
    machine: str,
    scores: np.ndarray,
    truth: pd.DataFrame,
    threshold: float,
    consecutive: int = 6,
    commissioning: int = 0,
) -> Evaluation:
    """`commissioning` is the number of leading samples used to fit the detector."""
    faulty = truth["faulty"].to_numpy()
    transient = truth["is_transient"].to_numpy()
    n = len(faulty)
    onset = int(np.argmax(faulty)) if faulty.any() else n

    # NaN means the rolling windows had not filled yet. Such rows are neither
    # flagged nor counted as healthy.
    scored = ~np.isnan(scores)
    scored[:commissioning] = False
    flags = np.zeros(n, dtype=bool)
    flags[scored] = scores[scored] >= threshold

    runs = sustained_runs(flags, consecutive)
    false_alarms = sum(1 for start, _ in runs if start < onset)

    outcome, delay, precision, recall = NO_FAULT, None, None, None
    if faulty.any():
        after = [start for start, _ in runs if start >= onset]
        if any(start < onset <= end for start, end in runs):
            outcome = ALREADY_IN_ALARM
        elif after:
            # The alarm is raised by the last of the required samples, not the first.
            outcome = DETECTED
            delay = (after[0] + consecutive - 1 - onset) * HOURS_PER_SAMPLE
        else:
            outcome = MISSED
        tp = int((flags & faulty).sum())
        fp = int((flags & ~faulty).sum())
        fn = int((~flags & faulty & scored).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0

    return Evaluation(
        detector=detector_name,
        machine=machine,
        threshold=threshold,
        outcome=outcome,
        delay_hours=delay,
        precision=precision,
        recall=recall,
        false_alarms=false_alarms,
        healthy_weeks=int(scored[:onset].sum()) * HOURS_PER_SAMPLE / (24 * 7),
        flagged_transients=int((flags & transient & ~faulty).sum()),
    )


def summarise(evaluations: list[Evaluation]) -> pd.DataFrame:
    return pd.DataFrame([e.as_row() for e in evaluations])


def _median(values) -> float | None:
    values = [v for v in values if v is not None]
    return round(float(np.median(values)), 1) if values else None


def leaderboard(evaluations: list[Evaluation]) -> pd.DataFrame:
    """One row per detector, over every machine and replicate."""
    rows = []
    for name in dict.fromkeys(e.detector for e in evaluations):
        subset = [e for e in evaluations if e.detector == name]
        faults = [e for e in subset if e.has_fault]
        weeks = sum(e.healthy_weeks for e in subset)
        rows.append({
            "detector": name,
            "faults": len(faults),
            "detected": sum(e.outcome == DETECTED for e in faults),
            "in_alarm_before_fault": sum(e.outcome == ALREADY_IN_ALARM for e in faults),
            "missed": sum(e.outcome == MISSED for e in faults),
            "median_delay_h": _median(e.delay_hours for e in faults),
            "mean_precision": round(float(np.mean([e.precision for e in faults])), 3) if faults else None,
            "mean_recall": round(float(np.mean([e.recall for e in faults])), 3) if faults else None,
            "false_alarms_per_week": round(sum(e.false_alarms for e in subset) / weeks, 2) if weeks else None,
            "transients_flagged": sum(e.flagged_transients for e in subset),
        })
    return pd.DataFrame(rows)


def by_machine(evaluations: list[Evaluation]) -> pd.DataFrame:
    """Detections and median delay for each kind of fault."""
    rows = []
    for det, machine in dict.fromkeys((e.detector, e.machine) for e in evaluations):
        g = [e for e in evaluations if (e.detector, e.machine) == (det, machine)]
        delays = [e.delay_hours for e in g if e.delay_hours is not None]
        rows.append({
            "machine": machine,
            "detector": det,
            "runs": len(g),
            "detected": sum(e.outcome == DETECTED for e in g),
            "in_alarm_before_fault": sum(e.outcome == ALREADY_IN_ALARM for e in g),
            "missed": sum(e.outcome == MISSED for e in g),
            "median_delay_h": _median(delays),
            "min_delay_h": round(min(delays), 1) if delays else None,
            "max_delay_h": round(max(delays), 1) if delays else None,
        })
    return pd.DataFrame(rows).sort_values(["machine", "detector"]).reset_index(drop=True)
