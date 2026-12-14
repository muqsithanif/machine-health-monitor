# Machine Health Monitor

Detects mechanical faults from sensor data while they are still developing, and compares three detectors by how long a fault goes unnoticed.

![Bearing wear on pump-01](results/pump_01.png)

*Kurtosis, in the middle panel, starts climbing at the moment the fault begins while vibration energy in the top panel is still flat. Both are computed because of that gap.*

---

## Why detection delay, and not accuracy

A machine that runs healthy for 60 % of a recording and then degrades makes accuracy misleading. A detector that never fires is correct on every healthy sample and finds nothing.

The useful question is how much of the degradation passes before the alarm. The study measures the **detection delay**: the time from the onset of the fault to the moment the alarm is raised. An alarm is raised by the sixth flagged sample in a row, which is one hour of data.

In this simulation the sensors carry no trace of a fault before its onset. An alarm raised earlier is therefore a false alarm, never an early warning.

### Correction

Earlier versions of this repository reported **lead time**, and stated that the EWMA chart warned about nine days before fault onset. That result was wrong. The evaluator accepted the first sustained alarm anywhere in the recording, so false alarms on a healthy machine were counted as early warnings. The evaluator has been rewritten, and every figure below was recomputed on 30 simulated fleets instead of one.

---

## What the study measures

A fleet has five simulated machines, recorded for thirty days at ten-minute intervals. Four develop a fault after eighteen days; one stays healthy as a control. The fleet is simulated 30 times with different random seeds, which gives 120 faults and 30 healthy recordings.

Each detector is fitted on the first 35 % of a run, which stands in for the commissioning period after installation. The alarm threshold is drawn from that window alone and never from the part of the run containing the failure. Choosing the threshold with knowledge of the failure would be tuning on the answer, and it is the most common way this kind of study flatters itself.

### The faults

Three modes, each following how the physical failure actually behaves.

**Bearing wear.** Kurtosis climbs first and vibration energy follows later with a knee. Early damage produces sharp isolated impacts, which change the shape of the signal well before they change its total energy.

**Imbalance.** Vibration energy grows with the square of severity while kurtosis barely moves, because the vibration stays smooth and repetitive rather than becoming impulsive.

**Progressive overheating.** Temperature drifts upward and motor current rises with it, because a bearing that is tightening demands more torque.

Each run also carries a handful of isolated spikes that are **not** faults: a load step, a passing forklift, a sensor glitch. They are there deliberately. A detector that flags them is producing false alarms, and a study that leaves them out flatters every method by the same amount and therefore compares nothing.

The data is simulated rather than taken from a public run-to-failure dataset, and that is a considered choice. Detection delay can only be measured against a known fault onset, and in real datasets the moment a fault began is usually disputed.

---

## The three detectors

**Rolling z-score** compares each feature with its mean and spread during commissioning, and reports how many standard deviations away the worst feature sits. It is the simplest thing that could work.

**EWMA control chart** keeps a running average that weights recent readings more heavily than old ones, and raises an alarm when that average drifts away from where it sat during commissioning. It was designed in the 1950s for exactly one purpose: finding a small persistent shift buried in noisy data, while ignoring one-off disturbances.

**Isolation Forest** is a machine-learning method that scores how easy a sample is to separate from the rest of the data. It looks for points that are individually unusual.

---

## Results

| Detector | Faults detected | Median delay after onset | Precision | Recall | False alarms per week | Transients flagged |
|---|---:|---:|---:|---:|---:|---:|
| **EWMA control chart** | **120 of 120** | 55 h | 0.99 | 0.73 | 0.76 | **10** |
| Rolling z-score | 118 of 120 | **11 h** | 0.97 | 0.70 | 0.73 | 284 |
| Isolation Forest | 88 of 120 | 124 h | 0.82 | 0.08 | 0.49 | 139 |

Everything is scored after the commissioning period. A false alarm is one sustained alarm on a machine that is still healthy, however long it lasts. The z-score missed one fault and was already in alarm at the onset of another, which is not counted as a detection. Precision and recall are per sample and are averaged over the machines that develop a fault.

No detector is best on every fault. The median delay depends on the fault type:

| Fault | EWMA control chart | Rolling z-score | Isolation Forest |
|---|---:|---:|---:|
| Bearing wear | 55 h | **4 h** | 92 h (25 of 30 detected) |
| Bearing wear, mild | 58 h | **7 h** | 129 h (21 of 30) |
| Imbalance | **35 h** | 125 h (29 of 30) | 96 h (21 of 30) |
| Overheating | **32 h** | 151 h (29 of 30) | 144 h (21 of 30) |

Delays are taken over the detected faults only, so the Isolation Forest figures leave out the faults it never found.

**Bearing wear favours the z-score.** Kurtosis rises first in this fault, and the z-score watches every feature. The EWMA chart watches only the mean vibration level, which rises later.

**Imbalance and overheating favour the EWMA chart.** Both develop as a slow shift without impulsive peaks. The chart accumulates a small persistent shift, while the z-score has to wait until a single reading is far from the baseline.

**Isolation Forest is the weakest here.** It looks for individually unusual samples, and a slow drift produces few of them. Its recall of 0.08 shows that it flags only a small part of the degradation.

A practical monitor would run the EWMA chart and the z-score together. Their combined false alarm rate has not been measured.

All runs are in `results/runs.csv`, with summaries in `results/per_machine.csv` and `results/leaderboard.csv`. The figures show the first fleet.

---

## The features, and why there are three of them

Vibration analysts have used RMS, kurtosis and crest factor on rotating machinery for decades. They are kept together here because each one is blind to something the others catch.

**RMS** measures total vibration energy, and misses a sharp brief impact because a single spike barely moves an average over the whole window.

**Kurtosis** measures how impulsive the signal is, so it catches those impacts. It has an awkward property that matters in practice: late in a failure it falls back toward normal, once the damage is widespread enough that the signal looks like broad noise again. A monitor watching kurtosis alone can report that a badly worn bearing has recovered.

**Crest factor** is peak divided by RMS, and shares that weakness for the same reason.

### Correcting for load, and one attempt that failed

A machine vibrates more when it is working harder. Without correcting for that, every busy shift looks like a developing fault.

The obvious correction is to divide vibration by load, and it is wrong here. The relationship between them is affine rather than proportional, meaning there is a standing level of vibration even at low load. Dividing by a small load number amplifies that standing level instead of cancelling it, and the error is worst exactly when the machine is idling.

Regressing the load out with a trailing least-squares fit is the correct operation. It brings healthy-machine variation down to the sensor noise floor, and a test encodes the reasoning so that a later reader does not simplify it back into a ratio.

The corrected feature did not improve the EWMA chart. With the load residual as its input instead of the rolling mean, the chart detected 115 faults instead of 120, the median delay rose from 55 to 89 hours, and it flagged 147 transients instead of 10. The rolling mean smooths short disturbances away, and the residual keeps them. The rolling mean is therefore the default.

---

## Transfer to another process

The three detectors were also run on a simulated batch reactor from [reactor-plc-trainer](https://github.com/muqsithanif/reactor-plc-trainer), where heat-exchanger fouling develops over hundreds of batches. The ranking of false alarms changed. On reactors that stayed healthy, the EWMA chart flagged a median of 8.9 % of batches and Isolation Forest 0.3 %.

Two things differ from this study. The commissioning period there is only 80 batches, and the scores of neighbouring batches are strongly correlated, so the alarm limit rests on few independent observations. A longer commissioning period reduced the false alarms of the EWMA chart. An earlier version of this section blamed the regular servicing of the reactor, but a test without that pattern did not support it. Details are in [that project's experiments folder](https://github.com/muqsithanif/reactor-plc-trainer/blob/main/experiments/README.md).

---

## Running it

```bash
python -m venv .venv
.venv/Scripts/activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

python scripts/run_study.py --replicates 30
```

Writes the plots, `runs.csv`, `per_machine.csv` and `leaderboard.csv` into `results/`.

---

## Tests

```bash
pytest -q
```

The 42 tests include these rules:

- **An alarm before the fault is a false alarm.** It is never credited as a warning.
- **A detector already in alarm at the onset has not detected the fault.**
- **A single sample over the threshold is not an alarm; six in a row are.**
- **The delay runs to the sample that raises the alarm**, not to the first flagged sample.
- **Warm-up and commissioning samples are not scored.** Filling the warm-up with zeros would record it as healthy time.
- **The threshold cannot see the failure**, and features cannot see the future.
- **Missed faults stay in the denominator.**

---

## Limits

**The data is simulated.** Degradation curves are modelled on published fault behaviour rather than measured from instrumented machines. A ranking computed on real run-to-failure data would differ in magnitude, and the differences between fault types follow from the curves chosen here.

**One fault at a time.** Real machines fail in combination, and a second fault developing during the first is outside what this covers.

**Detection without diagnosis.** The system reports that something has changed. It does not identify which component to replace. Separating bearing wear from imbalance needs spectral analysis at a sampling rate far above the ten-minute interval used here.

---

Built by [Muqsit Muhammad Hanif](https://github.com/muqsithanif) · muqsithanif29@gmail.com
