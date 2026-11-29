# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty ($20, program/v1 harness). A deterministic, standard-library-only
Python program that classifies an irregularly sampled vibration series and
estimates when its baseline changed.

## Input / output

`main.py` reads one JSON line per case from `$MAKEFUN_INPUT_DIR`
(default `/input`) — `{"timestamps": [...], "values": [...]}` with
timestamps strictly increasing elapsed days in `[0, 3650]` and values
finite positive amplitudes — and writes one JSON line per case to
`$MAKEFUN_OUTPUT_DIR` (default `/output`) with the same stem:
`{"label": <one of the five labels>, "onset_time": <number or null>}`.

Labels: `sustained_rise`, `step_stable`, `spike_recovery`, `no_change`,
`insufficient_data`.

## Method

1. **Clean.** Sort by time, merge duplicate timestamps by median value,
   drop non-finite readings.
2. **Separate active readings from the low inactive floor.** Floor readings
   sit orders of magnitude below the active baseline, so the largest gap in
   the sorted log-values (when it exceeds 3x) marks the floor/active
   boundary. Whether the lower group really is floor is decided by its time
   structure: floor readings are interleaved with active readings, sit in
   blocks surrounded by active readings, or are a short tail at the end,
   while a genuine step is one clean time split with a long active group on
   both sides. Glitches (isolated wild readings) are kept as active
   readings and neutralised by robust statistics instead.
3. **Insufficient-data rules A and B.** Fewer than 15 active readings, or an
   active span under 14 days, is `insufficient_data` whatever the shape.
4. **Detect a change.** Bin the active log-values in time (about 16–24
   bins, each bin's level the 75th percentile of its log-values, which
   tracks the upper operating level and ignores the low operating level,
   floor leakage and glitches). The baseline is the 25th percentile of the
   bin levels, except when the series starts much lower than the next few
   bins. A change exists when a split of the bin sequence shifts the median
   level by at least ~14% with a t-like significance against the robust
   spread of successive bin differences, or when a bin towers at least ~35%
   above the baseline with a sustained elevation behind it. Small drifts,
   daily or weekly cycles and recurring operating levels do not count. A
   return to an earlier high regime after a dip is no change.
5. **Onset.** The onset is where the level first departs from the baseline,
   so the threshold is anchored on the baseline: baseline plus half the rise
   to the level just after the departure, capped at +20% and floored at +13%
   in log space. The search runs from the earliest departing bin to the
   split that proves the change, and takes the first active reading above
   the threshold that stays above it. The onset is the midpoint between that
   reading and the previous active reading.
6. **Confirmation.** A change counts only with at least 6 active readings
   strictly before onset spanning at least 10 days and at least 7 at or
   after onset spanning at least 14 days; otherwise it is
   `insufficient_data` — except a brief decaying tail, which is a temporary
   effect and stays `no_change`. Rule C is checked explicitly too: a clear
   upward departure confined to the last 2–5 active readings, less than 7
   days from the midpoint between the last pre-departure reading and the
   first elevated tail reading, is `insufficient_data`.
7. **Shape.** From the binned levels: a `spike_recovery` peaks well above
   the pre level and then returns at least halfway toward it, with the
   elevation spanning at least 2.5 days and 4 readings and the recovery
   sustained to the end; a `sustained_rise` keeps climbing — its end level
   is well above its mid-post level or its fitted slope over the last half
   of the post-onset span keeps rising; anything else with a persistent
   elevation is a `step_stable` plateau. A detected shift that leaves no
   persistent elevation is a temporary effect, also `no_change`.

Fully deterministic: no randomness, no clock, no network; every run on the
same input writes the same bytes.

## How to run

```sh
MAKEFUN_INPUT_DIR=/path/to/input MAKEFUN_OUTPUT_DIR=/path/to/output python3 main.py
```

Or pass a single input/output pair directly:

```sh
python3 main.py case.in case.out
```

Requires Python 3.13 (standard library only, no dependencies).

## Local verification

On the kit's 8 public dev examples the entry reproduces all 8 expected
labels exactly; onset times match exactly on dev-1 and dev-4 and fall
within 1.2 days of the reference on the remaining change cases (the
checker allows ±4 days).

## Licence

MIT — see `LICENSE`.
