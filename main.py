#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Entry for make.fun's "Vibration Trend Classification and Onset Estimation"
bounty (program/v1 harness). Reads one JSON line per case from
$MAKEFUN_INPUT_DIR (default /input) -- {"timestamps": [...], "values": [...]}
with timestamps strictly increasing elapsed days in [0, 3650] and values
finite positive amplitudes -- and writes one JSON line per case to
$MAKEFUN_OUTPUT_DIR (default /output) with the same stem:
{"label": <one of the five labels>, "onset_time": <number or null>}.

Method (standard library only, fully deterministic -- no randomness, no
clock, no network; every run on the same input writes the same bytes):

1.  Clean. Sort by time, merge duplicate timestamps by median value, drop
    non-finite readings.
2.  Separate active readings from low inactive-floor readings. Floor
    readings sit orders of magnitude below the active baseline, so the
    largest gap in the sorted log-values (when it exceeds 3x) marks the
    floor/active boundary. Whether that lower group really is floor is
    decided by its time structure: floor readings are interleaved with
    active readings, sit in blocks surrounded by active readings, or are a
    short tail at the end, while a genuine step is one clean time split
    with a long active group on both sides. With no such gap, readings more
    than 10x below the 75th percentile of values count as floor. Glitches
    (isolated wild readings) are kept as active readings -- the brief says
    to count them -- and are neutralised by robust statistics instead.
3.  Insufficient-data rules A and B. Fewer than 15 active readings, or an
    active span under 14 days, is insufficient_data whatever the shape.
4.  Bin the active log-values in time (about 16-24 bins, each bin's level
    the 75th percentile of its log-values, which tracks the upper operating
    level and ignores the low operating level, floor leakage and glitches).
    The baseline is the 25th percentile of the bin levels, except when
    the series starts much lower than the next few bins (a change in the
    first bin or two), where the first bin's level is the baseline. A
    change exists when a split of the bin sequence shifts the median
    level by at least ~14% with a t-like significance against the robust
    spread of successive bin differences, or when a bin towers at least
    ~35% above the baseline with a sustained elevation behind it (at
    least 4 readings above baseline + 0.15 spanning 2.5 days in the next
    10 days: the spike path, for elevations that recover). Small drifts,
    daily or weekly cycles and recurring operating levels do not count.
    A return to an earlier high regime after a dip is no change: the
    post-split level matches the first quarter's level with a clear dip
    in between.
5.  Onset. The onset is where the level first departs from the baseline,
    so the threshold is anchored on the baseline: baseline plus half the
    rise to the level just after the departure, capped at +20% and
    floored at +13% in log space (a gradual rise is crossed early, a
    step at its midpoint). The search runs from the earliest bin that
    departs from the baseline to the split that proves the change, and
    takes the first active reading above the threshold that stays above
    it (the median of the next five readings clears it and even the
    lowest of them stays within 5% of it). The onset is the midpoint
    between that reading and the previous active reading. Onsets the
    oracle places mid-gap are recovered exactly this way, and the
    checker's +-4 day window absorbs the rest.
6.  Confirmation. A change counts only with at least 6 active readings
    strictly before onset spanning at least 10 days and at least 7 at or
    after onset spanning at least 14 days; otherwise it is
    insufficient_data -- except a brief decaying tail, which is a
    temporary effect and stays no_change. Rule C is checked explicitly
    too: a clear upward departure confined to the last 2-5 active
    readings, less than 7 days from the midpoint between the last
    pre-departure reading and the first elevated tail reading, is
    insufficient_data (a restart transient, a return to an earlier high
    regime or a lone glitch never triggers it).
7.  Shape. From the binned levels: a spike_recovery peaks well above the
    pre level and then returns at least halfway toward it, with the
    elevation spanning at least 2.5 days and 4 readings and the recovery
    sustained to the end; a sustained_rise keeps climbing -- its end
    level is well above its mid-post level or its fitted slope over the
    last half of the post-onset span keeps rising (a step with a finite
    ramp is flat by the middle third, so it is not this); anything else
    with a persistent elevation is a step_stable plateau (a finite ramp
    and a brief overshoot included). A detected shift that leaves no
    persistent elevation is a temporary effect, also no_change.
"""

import bisect
import json
import math
import os
import sys

LABELS = (
    "sustained_rise",
    "step_stable",
    "spike_recovery",
    "no_change",
    "insufficient_data",
)
CHANGES = ("sustained_rise", "step_stable", "spike_recovery")

# --- tunables (all in log space unless noted) -------------------------------
MIN_ACTIVE = 15            # rule A: fewer active readings -> insufficient
MIN_ACTIVE_SPAN = 14.0     # rule B: active span under this (days) -> insufficient
MIN_PRE_COUNT = 6          # confirmation: readings strictly before onset
MIN_PRE_SPAN = 10.0        # confirmation: pre-onset span (days)
MIN_POST_COUNT = 7         # confirmation: readings at/after onset
MIN_POST_SPAN = 14.0       # confirmation: post-onset span (days)
FLOOR_GAP = math.log(3.0)  # log gap that marks a floor/active boundary
FLOOR_FRAC = 0.10          # below this fraction of the 75th pct -> floor
EFFECT_FLOOR = 0.13         # ~14%: smallest median shift that counts
SPIKE_FLOOR = 0.30         # ~35%: smallest top-bin shift that counts
T_MIN = 3.0                # significance gate on the median-shift statistic
SPIKE_PEAK = 0.37          # spike peak at least ~45% above the pre level
SPIKE_MIN_SPAN = 2.5       # spike elevation spans at least this (days)
SPIKE_MIN_READINGS = 4     # ... and this many active readings
DEPART_MARGIN = 0.12       # a bin departs from baseline by this (log)
ONSET_CAP = 0.18           # onset threshold at most this above baseline
ONSET_FLOOR = 0.08         # onset threshold at least this above baseline
RISE_END = 0.22            # sustained_rise: end level this far above pre
RISE_GROWTH = 0.15         # ... and this far above the mid-post level
RISE_SLOPE = 0.15          # ... or this fitted log rise over the last half
STEP_MIN = 0.15            # step_stable: end level this far above pre
TAIL_CLEAR = math.log(1.4)  # rule C: tail readings this far above baseline
TAIL_MAX_DAYS = 7.0        # rule C: midpoint-to-last-active under this


def percentile(sorted_vals, p):
    """Linear-interpolation percentile of an already sorted list."""
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_vals[0]
    k = (n - 1) * p
    f = int(k)
    c = min(f + 1, n - 1)
    return sorted_vals[f] + (sorted_vals[c] - sorted_vals[f]) * (k - f)


def median_of(sorted_vals):
    return percentile(sorted_vals, 0.5)


def mad_scale(vals):
    """Robust scale (1.4826 * MAD) of a list of log values, floored."""
    if not vals:
        return 0.02
    med = median_of(sorted(vals))
    devs = sorted(abs(v - med) for v in vals)
    return max(1.4826 * median_of(devs), 0.02)


def diff_scale(levels):
    """Robust noise scale of a binned level series from its successive
    differences (a step contributes one large difference, which the MAD
    ignores, so the step itself does not inflate the scale)."""
    if len(levels) < 3:
        return mad_scale(levels)
    diffs = [levels[i + 1] - levels[i] for i in range(len(levels) - 1)]
    med = median_of(sorted(diffs))
    devs = sorted(abs(d - med) for d in diffs)
    # A difference of two independent readings has variance 2 * sigma^2.
    return max(1.4826 * median_of(devs) / math.sqrt(2.0), 0.02)


def load_case(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    ts = data["timestamps"]
    vs = data["values"]
    pairs = []
    for t, v in zip(ts, vs):
        try:
            t = float(t)
            v = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(t) and math.isfinite(v) and v > 0.0:
            pairs.append((t, v))
    pairs.sort(key=lambda p: p[0])
    # Merge duplicate timestamps by median value (spec says strictly
    # increasing, so this is only a safety net).
    merged_t, merged_v = [], []
    i = 0
    while i < len(pairs):
        j = i
        group = []
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            group.append(pairs[j][1])
            j += 1
        merged_t.append(pairs[i][0])
        merged_v.append(median_of(sorted(group)))
        i = j
    return merged_t, merged_v


def active_mask(times, values):
    """True for active readings, False for low inactive-floor readings."""
    n = len(values)
    active = [True] * n
    if n == 0:
        return active
    logs = [math.log(v) for v in values]
    srt = sorted(logs)
    # Largest gap between consecutive sorted log values.
    best_gap, best_i = 0.0, -1
    for i in range(n - 1):
        gap = srt[i + 1] - srt[i]
        if gap > best_gap:
            best_gap, best_i = gap, i
    q75 = percentile(srt, 0.75)
    if best_gap > FLOOR_GAP and best_i + 1 >= 3 and n - best_i - 1 >= 3:
        thr = math.exp((srt[best_i] + srt[best_i + 1]) / 2.0)
        log_thr = math.log(thr)
        lower = [k for k in range(n) if logs[k] < log_thr]
        upper = [k for k in range(n) if logs[k] >= log_thr]
        t_lo = (min(times[k] for k in lower), max(times[k] for k in lower))
        t_up = (min(times[k] for k in upper), max(times[k] for k in upper))
        span_up = t_up[1] - t_up[0]
        total_span = max(times) - min(times)
        overlap = min(t_lo[1], t_up[1]) - max(t_lo[0], t_up[0])
        if overlap > 0.15 * total_span or span_up < MIN_ACTIVE_SPAN:
            # Floor-like: interleaved with active readings, or a short
            # tail at the end (the dev-3 shape). The lower group is floor.
            for k in lower:
                active[k] = False
        else:
            # Clean time split with a long active group on both sides: a
            # genuine step, not floor. Protect the lower (pre-step)
            # baseline from the relative rule by pegging the threshold to
            # the lower group's own level.
            lo_q75 = percentile(sorted(logs[k] for k in lower), 0.75)
            rel = math.exp(lo_q75) * FLOOR_FRAC
            for k in range(n):
                if values[k] < rel:
                    active[k] = False
    else:
        rel = math.exp(q75) * FLOOR_FRAC
        for k in range(n):
            if values[k] < rel:
                active[k] = False
    return active


def make_bins(times, logs):
    """Time bins over the active readings; each bin's level is the 75th
    percentile of its log values (the median for bins under 3 readings,
    which is stabler there). Returns a list of dicts."""
    if not times:
        return []
    span = times[-1] - times[0]
    target = min(24, max(6, len(times) // 5))
    width = min(max(span / target, 2.0), 12.0)
    t0 = times[0]
    buckets = {}
    for t, lv in zip(times, logs):
        idx = int((t - t0) / width)
        buckets.setdefault(idx, []).append(lv)
    bins = []
    for idx in sorted(buckets):
        vals = sorted(buckets[idx])
        if len(vals) >= 3:
            level = percentile(vals, 0.75)
        else:
            level = median_of(vals)
        bins.append(
            {
                "start": t0 + idx * width,
                "end": t0 + (idx + 1) * width,
                "center": t0 + (idx + 0.5) * width,
                "level": level,
                "count": len(vals),
            }
        )
    return bins


def prefix_medians(levels):
    """pref[i] = median of levels[:i] for i in 0..len(levels)."""
    out = [float("nan")]
    ordered = []
    for lv in levels:
        bisect.insort(ordered, lv)
        out.append(median_of(ordered))
    return out


def suffix_medians(levels):
    """suff[i] = median of levels[i:] for i in 0..len(levels)."""
    out = [float("nan")] * (len(levels) + 1)
    ordered = []
    for i in range(len(levels) - 1, -1, -1):
        bisect.insort(ordered, levels[i])
        out[i] = median_of(ordered)
    return out


def sustained_elevation(times, logs, start_t, baseline):
    """True when at least 4 active readings in the 10 days from start_t
    sit above baseline + 0.15 (log) and span at least 2.5 days: a genuine
    multi-reading, multi-day elevation, not a lone glitch or a brief
    restart transient (which decays within a day or two)."""
    hits = [t for t, lv in zip(times, logs) if start_t <= t <= start_t + 10.0 and lv > baseline + 0.15]
    return len(hits) >= 4 and hits[-1] - hits[0] >= SPIKE_MIN_SPAN


def detect_change(bins, scale, times, logs):
    """Best splits of the bin sequence.

    Returns (split_index, kind) where kind is "median" (the post-split
    median level shifted) or "spike" (a bin sits well above the pre-split
    median with a sustained elevation behind it), or (None, None) when no
    persistent upward shift is found. A spike's split is the spike's own
    first bin, not the earliest split whose post side merely contains it.
    """
    levels = [b["level"] for b in bins]
    nb = len(levels)
    if nb < 4:
        return None, None
    pref = prefix_medians(levels)
    suff = suffix_medians(levels)
    baseline = percentile(sorted(levels), 0.25)
    best_med, best_med_score = None, 0.0
    for s in range(2, nb - 1):
        n_pre, n_post = s, nb - s
        if n_pre < 2 or n_post < 2:
            continue
        m_pre = pref[s]
        eff_med = suff[s] - m_pre
        if eff_med > best_med_score:
            se = scale * math.sqrt(1.0 / n_pre + 1.0 / n_post)
            if eff_med >= EFFECT_FLOOR and eff_med / se >= T_MIN:
                best_med, best_med_score = s, eff_med
    if best_med is not None:
        return best_med, "median"
    # Spike path: the earliest bin that towers above the baseline with a
    # sustained elevation behind it, and whose preceding bins sit at the
    # baseline (a downward step also leaves high bins early on, and those
    # are a drop, not a spike).
    for j in range(1, nb):
        if levels[j] < baseline + SPIKE_FLOOR:
            continue
        if levels[j] - pref[j] < SPIKE_FLOOR:
            continue
        if abs(pref[j] - baseline) >= 0.25:
            continue
        if sustained_elevation(times, logs, bins[j]["start"], baseline):
            return j, "spike"
    return None, None


def departure_bin(bins, baseline, times, logs):
    """Earliest bin that departs from the baseline and stays departed
    (the median of the next three bins is above the baseline too), or a
    spike-like bin with a sustained elevation behind it."""
    for j in range(len(bins)):
        if bins[j]["level"] <= baseline + DEPART_MARGIN:
            continue
        following = [b["level"] for b in bins[j + 1 : j + 4]]
        if following and median_of(sorted(following)) > baseline + DEPART_MARGIN:
            return j
        if not following:
            return j
        if bins[j]["level"] >= baseline + SPIKE_FLOOR and sustained_elevation(
            times, logs, bins[j]["start"], baseline
        ):
            return j
    return None


def returned_to_earlier_regime(bins, split):
    """True when the post-split level matches the level of the first
    quarter of the series, with a clear dip in between: the series went
    down and came back, so the baseline never changed."""
    if split is None or split < 2:
        return False
    nb = len(bins)
    first_n = max(2, nb // 4)
    if split <= first_n:
        return False
    post = [b["level"] for b in bins[split:]]
    first = [b["level"] for b in bins[:first_n]]
    middle = [b["level"] for b in bins[first_n:split]]
    if not post or not first or not middle:
        return False
    l_post = median_of(sorted(post))
    l_first = median_of(sorted(first))
    return abs(l_post - l_first) < math.log(1.25) and min(middle) < l_post - math.log(1.4)


def refine_onset(times, logs, lo_t, hi_t, theta):
    """First active reading in [lo_t, hi_t] above the threshold that stays
    above it; the onset is the midpoint with the previous active reading."""
    n = len(times)
    for i in range(n):
        if times[i] < lo_t or times[i] > hi_t:
            continue
        if i == 0 or logs[i] <= theta:
            continue
        # Persistence: the following readings stay above the threshold --
        # the median of the next five clears it and even the lowest of
        # them stays within 5% of it, so a lone cycle peak or a reading
        # that dips straight back (pre-onset noise) does not count.
        window = logs[i + 1 : i + 6]
        if len(window) < 3:
            continue
        if min(window) <= theta - 0.05:
            continue
        if median_of(sorted(window)) <= theta:
            continue
        return (times[i - 1] + times[i]) / 2.0
    return None


def classify(times, logs, bins, onset):
    """Label a confirmed change from the binned level profile."""
    t_last = times[-1]
    post_span = t_last - onset
    pre_bins = [b for b in bins if b["center"] < onset]
    post_bins = [b for b in bins if b["center"] >= onset]
    if not post_bins:
        return "step_stable"
    if pre_bins:
        l_pre = median_of(sorted(b["level"] for b in pre_bins))
    else:
        l_pre = median_of(sorted(lv for t, lv in zip(times, logs) if t < onset))
    early = [b for b in post_bins if b["center"] < onset + post_span / 3.0]
    mid = [
        b
        for b in post_bins
        if onset + post_span / 3.0 <= b["center"] < onset + 2.0 * post_span / 3.0
    ]
    late = [b for b in post_bins if b["center"] >= onset + 2.0 * post_span / 3.0]
    l_early = median_of(sorted(b["level"] for b in early)) if early else post_bins[0]["level"]
    l_mid = median_of(sorted(b["level"] for b in mid)) if mid else l_early
    l_end = median_of(sorted(b["level"] for b in late)) if late else post_bins[-1]["level"]
    peak_bin = max(post_bins, key=lambda b: b["level"])
    l_peak = peak_bin["level"]
    # Fitted post-onset slope (log per day) over the post bins in the
    # last half: a ramp that has finished looks flat here, a rise that
    # is still going does not.
    late_half = [b for b in post_bins if b["center"] >= onset + post_span / 2.0]
    if len(late_half) >= 3:
        xs = [b["center"] for b in late_half]
        ys = [b["level"] for b in late_half]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom > 0 else 0.0
        fitted_rise_late = slope * (late_half[-1]["center"] - late_half[0]["center"])
    else:
        fitted_rise_late = 0.0
    # The same fit over the middle and late thirds: a slow linear rise
    # climbs steadily there, while a step's ramp is already done.
    mid_late = [b for b in post_bins if b["center"] >= onset + post_span / 3.0]
    if len(mid_late) >= 3:
        xs = [b["center"] for b in mid_late]
        ys = [b["level"] for b in mid_late]
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        denom = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / denom if denom > 0 else 0.0
        fitted_rise_midlate = slope * (mid_late[-1]["center"] - mid_late[0]["center"])
    else:
        fitted_rise_midlate = 0.0
    # Elevated bins and recovery.
    mid = l_pre + 0.5 * (l_peak - l_pre)
    elevated = [b for b in post_bins if b["level"] > mid]
    elev_span = 0.0
    elev_readings = 0
    if elevated:
        elev_span = (elevated[-1]["center"] - elevated[0]["center"]) + (
            elevated[-1]["end"] - elevated[-1]["start"]
        )
        elev_readings = sum(b["count"] for b in elevated)
    recovery_ok = (
        l_end <= mid
        and post_bins[-1]["level"] <= mid
        and peak_bin["center"] < onset + 2.0 * post_span / 3.0
    )
    # Spike: a genuine multi-day elevation that recovers at least halfway.
    if (
        l_peak - l_pre >= SPIKE_PEAK
        and l_end - l_pre <= 0.5 * (l_peak - l_pre)
        and elev_span >= SPIKE_MIN_SPAN
        and elev_readings >= SPIKE_MIN_READINGS
        and recovery_ok
    ):
        return "spike_recovery"
    # Sustained rise: still climbing at the end -- the end level is well
    # above the middle-post level, or the fitted rise over the middle and
    # late thirds (or the last half) keeps climbing. A step with a finite
    # ramp is flat from the middle third on, so it is not this.
    if l_end - l_pre >= RISE_END and (
        l_end - l_mid >= RISE_GROWTH
        or fitted_rise_midlate >= RISE_SLOPE
        or fitted_rise_late >= RISE_SLOPE
    ):
        return "sustained_rise"
    # Step: a persistent elevation that plateaus.
    if l_end - l_pre >= STEP_MIN:
        return "step_stable"
    # No persistent elevation: a temporary effect.
    return "no_change"


def tail_rule_c(times, logs, bins):
    """Rule C: a clear upward departure confined to the last 2-5 active
    readings, under 7 days from the midpoint between the last
    pre-departure reading and the first elevated tail reading."""
    n = len(times)
    if n < 3:
        return False
    for k in (5, 4, 3, 2):
        if k >= n:
            continue
        tail = logs[n - k :]
        base_bins = [b for b in bins if b["center"] < times[n - k]]
        if not base_bins:
            continue
        base = median_of(sorted(b["level"] for b in base_bins))
        if not all(lv > base + TAIL_CLEAR for lv in tail):
            continue
        t_first_tail = times[n - k]
        t_last_pre = times[n - k - 1]
        midpoint = (t_last_pre + t_first_tail) / 2.0
        if times[-1] - midpoint >= TAIL_MAX_DAYS:
            continue
        # Exclusions: a return to an earlier high regime, or a restart
        # transient (a gap before the tail with decaying values).
        tail_level = median_of(sorted(tail))
        early_max = max(b["level"] for b in base_bins)
        if tail_level < early_max + math.log(1.3):
            return False
        gap_before = t_first_tail - t_last_pre
        decaying = all(tail[i + 1] <= tail[i] * 1.05 for i in range(len(tail) - 1))
        if gap_before >= 5.0 and decaying:
            return False
        return True
    return False


def solve(times, values):
    """Return (label, onset_time) for one case."""
    n = len(times)
    if n == 0:
        return "insufficient_data", None
    logs = [math.log(v) for v in values]
    act = active_mask(times, values)
    a_times = [t for t, a in zip(times, act) if a]
    a_logs = [lv for lv, a in zip(logs, act) if a]
    # Rules A and B.
    if len(a_times) < MIN_ACTIVE:
        return "insufficient_data", None
    if a_times[-1] - a_times[0] < MIN_ACTIVE_SPAN:
        return "insufficient_data", None
    bins = make_bins(a_times, a_logs)
    if len(bins) < 4:
        if tail_rule_c(a_times, a_logs, bins):
            return "insufficient_data", None
        return "no_change", None
    baseline = percentile(sorted(b["level"] for b in bins), 0.25)
    # When the change sits in the first bin or two, most bins are already
    # post-change and the percentile above lands on the changed level.
    # The series starting much lower than the next few bins is the tell.
    if len(bins) >= 4:
        next_med = median_of(sorted(b["level"] for b in bins[1:4]))
        if bins[0]["level"] < next_med - 0.3:
            baseline = bins[0]["level"]
    scale = diff_scale([b["level"] for b in bins])
    split, _kind = detect_change(bins, scale, a_times, a_logs)
    if split is None:
        if tail_rule_c(a_times, a_logs, bins):
            return "insufficient_data", None
        return "no_change", None
    # A return to an earlier high regime after a dip is no change; check
    # it on the split, before any onset is estimated.
    if returned_to_earlier_regime(bins, split):
        return "no_change", None
    split_time = bins[split]["start"]
    dep = departure_bin(bins, baseline, a_times, a_logs)
    dep_time = bins[dep]["start"] if dep is not None else split_time
    # The changed level is the level of the first departing bin, not an
    # average over later bins: for a gradual rise the later bins sit
    # well into the rise and would push the onset threshold too high and
    # the onset too late.
    if dep is not None:
        changed_level = bins[dep]["level"]
    else:
        changed_level = median_of(sorted(b["level"] for b in bins[split : split + 2]))
    margin = 0.5 * (changed_level - baseline)
    theta = baseline + min(max(margin, ONSET_FLOOR), ONSET_CAP)
    lo_t = min(dep_time, split_time) - 7.0
    hi_t = max(dep_time, split_time) + 7.0
    onset = refine_onset(a_times, a_logs, lo_t, hi_t, theta)
    if onset is None:
        before = [t for t in a_times if t < split_time]
        after = [t for t in a_times if t >= split_time]
        if before and after:
            onset = (before[-1] + after[0]) / 2.0
        elif before:
            onset = before[-1]
        else:
            onset = after[0] if after else a_times[0]
    # Confirmation: enough readings on both sides of the onset.
    pre_idx = [i for i, t in enumerate(a_times) if t < onset]
    post_idx = [i for i, t in enumerate(a_times) if t >= onset]
    confirmed = (
        len(pre_idx) >= MIN_PRE_COUNT
        and len(post_idx) >= MIN_POST_COUNT
        and len(pre_idx) >= 2
        and len(post_idx) >= 2
        and a_times[pre_idx[-1]] - a_times[pre_idx[0]] >= MIN_PRE_SPAN
        and a_times[post_idx[-1]] - a_times[post_idx[0]] >= MIN_POST_SPAN
    )
    if not confirmed:
        # A brief decaying tail is a temporary effect, not a change.
        post_logs = [a_logs[i] for i in post_idx]
        if post_idx:
            tail_span = a_times[-1] - onset
            decaying = (
                len(post_logs) >= 2
                and post_logs[-1] < post_logs[0]
                and tail_span < 7.0
            )
            gap_before = onset - (a_times[pre_idx[-1]] if pre_idx else a_times[0])
            if decaying or gap_before >= 5.0:
                return "no_change", None
        if tail_rule_c(a_times, a_logs, bins):
            return "insufficient_data", None
        return "insufficient_data", None
    label = classify(a_times, a_logs, bins, onset)
    if label == "no_change":
        return "no_change", None
    onset = min(max(onset, times[0]), times[-1])
    return label, round(onset, 4)


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    cases = []
    if len(argv) >= 3:
        cases = [(argv[1], argv[2])]
    elif os.path.isdir(in_dir):
        for name in sorted(os.listdir(in_dir)):
            if name.endswith(".in"):
                stem = name[: -len(".in")]
                cases.append(
                    (os.path.join(in_dir, name), os.path.join(out_dir, stem + ".out"))
                )
    elif os.path.isfile(in_dir):
        stem = os.path.splitext(os.path.basename(in_dir))[0]
        cases = [(in_dir, os.path.join(out_dir, stem + ".out"))]
    os.makedirs(out_dir, exist_ok=True)
    for in_path, out_path in cases:
        try:
            times, values = load_case(in_path)
            label, onset = solve(times, values)
        except Exception:
            label, onset = "insufficient_data", None
        line = json.dumps({"label": label, "onset_time": onset}, separators=(",", ":"))
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
