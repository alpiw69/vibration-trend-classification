"""Vibration trend + onset classifier core (v2). Stdlib only, deterministic.

classify(ts, vs) -> (label, onset)
  label in {"flat","step","rise","spike","insufficient"}.
  onset: time the change started, or None for flat/insufficient.

v2 design (fixes the v1 failure on the kit's real dev examples, 2/8):
  log10 space -> floor/active split FIRST (a floor population is
  interleaved with, or bracketed by, active readings; a pre-step or
  post-step population is temporally separated, so count the low/high
  switches in time order) -> rules A/B on active readings only -> raw
  spike scan (all candidates, dominant one, >=2 days, must return to
  baseline) -> binned two-split (long spikes the raw scan missed) ->
  single split (step/rise, shifts down to ~0.08 dex gated by MAD
  noise) -> confirmation (pre/post counts and spans) + recurring-level
  check (a return to an earlier regime is no_change) -> onset from raw
  points (first-run midpoint for steps/spikes, ramp extrapolation for
  rises).
"""
import math

LABELS = ("flat", "step", "rise", "spike", "insufficient")

MIN_ACTIVE = 15        # rule A: need >= 15 active readings
MIN_SPAN = 14.0        # rule B: active span must be >= 14 days
MIN_SHIFT = 0.08       # dex, smallest level change worth calling
T_MIN = 4.0            # split significance (t-like score)
OUTER_AGREE = 0.12     # dex, spike outer levels must agree within this
MIN_SEG = 2            # bins, minimum segment either side of a split
FLOOR_GAP = 0.15       # dex, min gap that can separate floor from active
FLOOR_LEVEL = -1.0     # log10; a separated early block below this is floor
SPIKE_MIN_DUR = 2.0    # days, shortest spike worth calling
RISE_MAX_DUR = 3.0     # days; a transition <= this is a step, else a rise


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _mad_sigma(xs):
    """Robust sigma from the MAD of successive diffs. (MAD of the
    values themselves is useless here: a step/rise makes the values
    bimodal and inflates it past the real noise.)"""
    if len(xs) < 3:
        return 0.02
    d = [xs[i + 1] - xs[i] for i in range(len(xs) - 1)]
    med = _median(d)
    mad = _median([abs(x - med) for x in d])
    s = 1.4826 * mad / math.sqrt(2.0)
    return s if s > 1e-6 else 0.02


# ---------------------------------------------------------------- floor


def _floor_cands(xs, ys):
    """Value gaps >= FLOOR_GAP whose low side is a real low population
    (>=2 points, well below the overall median) and whose high side is
    substantial. Returns [(gap, split_index)] on sorted values."""
    n = len(ys)
    if n < 4:
        return [], []
    order = sorted(range(n), key=lambda i: ys[i])
    s = [ys[i] for i in order]
    med_all = _median(ys)
    cands = []
    for i in range(n - 1):
        g = s[i + 1] - s[i]
        if g < FLOOR_GAP:
            continue
        lo = [ys[j] for j in range(n) if ys[j] <= s[i]]
        hi = [ys[j] for j in range(n) if ys[j] > s[i]]
        # guard: the low side must really be a low population of >=2
        # points, and the high side must be substantial (else this is
        # a spike/glitch, not a floor).
        if len(lo) < 2 or len(hi) < 3 or _median(lo) > med_all - 0.15:
            continue
        cands.append((g, i))
    return cands, s


def _switches(xs, ys, cut):
    """Low/high switches in time order at the given cut, ignoring the
    first 2 days (a restart transient can add a spurious switch)."""
    t0 = min(xs)
    prev = None
    switches = 0
    for x, y in sorted(zip(xs, ys)):
        if x < t0 + 2.0:
            continue
        is_low = y < cut
        if prev is not None and is_low != prev:
            switches += 1
        prev = is_low
    return switches


def _floor_split(xs, ys):
    """Separate low inactive (floor) readings from active ones.

    A floor population is interleaved with, or bracketed by, active
    readings (it comes and goes while the sensor is live); a pre-step
    or post-step population is temporally separated (one switch only).
    So: for each value gap >= FLOOR_GAP, count the low/high switches
    in time order (ignoring the first 2 days, where a restart transient
    can add a spurious switch). >= 2 switches -> floor, drop the low
    side (largest gap first; a lone glitch cannot consume the pass).
    If no gap switches, fall back ONCE to the lowest boundary: an
    early block that is very low in absolute terms is floor; a late
    block is an end departure and is never dropped as floor.
    Single pass only: a second pass would mistake a genuine down-spike
    (also a contiguous low block) for floor.
    Returns (active_xs, active_ys).
    """
    cands, s = _floor_cands(xs, ys)
    if not cands:
        return xs, ys
    for g, i in sorted(cands, reverse=True):
        cut = 0.5 * (s[i] + s[i + 1])
        if _switches(xs, ys, cut) >= 2:
            return [x for x, y in zip(xs, ys) if y >= cut], \
                   [y for y in ys if y >= cut]
    # Separated blocks: use the lowest boundary.
    g, i = min(cands, key=lambda c: c[1])
    cut = 0.5 * (s[i] + s[i + 1])
    low = [(x, y) for x, y in zip(xs, ys) if y < cut]
    high = [(x, y) for x, y in zip(xs, ys) if y >= cut]
    if not low or not high:
        return xs, ys
    lt = sorted(x for x, _ in low)
    ht = sorted(x for x, _ in high)
    early = lt[len(lt) // 2] < ht[len(ht) // 2]
    if early and _median([y for _, y in low]) < FLOOR_LEVEL:
        return [x for x, _ in high], [y for _, y in high]
    return xs, ys


# ---------------------------------------------------------------- binning


def _bin_series(xs, ys):
    """Median bins; width ~6x median dt, clamped to span/48 .. span/6.
    Returns (centers, medians, counts)."""
    n = len(xs)
    if n < 12:
        return [], [], []
    span = xs[-1] - xs[0]
    if span <= 0:
        return [], [], []
    dts = sorted(xs[i + 1] - xs[i] for i in range(n - 1))
    med_dt = dts[len(dts) // 2] if dts else span / n
    width = 6.0 * med_dt
    width = min(max(width, span / 48.0), span / 6.0)
    nb = max(1, int(span / width) + 1)
    if nb < 6:
        return [], [], []
    bins = [[] for _ in range(nb)]
    for x, y in zip(xs, ys):
        k = int((x - xs[0]) / width)
        if k >= nb:
            k = nb - 1
        bins[k].append(y)
    centers, meds, counts = [], [], []
    for k, b in enumerate(bins):
        if len(b) >= 2:
            centers.append(xs[0] + (k + 0.5) * width)
            meds.append(_median(b))
            counts.append(len(b))
    if len(meds) < 6:
        return [], [], []
    return centers, meds, counts


def _medfilt3(v):
    out = []
    for i in range(len(v)):
        a = v[i - 1] if i > 0 else v[i]
        b = v[i]
        c = v[i + 1] if i < len(v) - 1 else v[i]
        out.append(_median([a, b, c]))
    return out


def _best_split(centers, vals, sig):
    """Best single split: (t-stat, diff, k). None if not significant."""
    m = len(vals)
    if m < 2 * MIN_SEG:
        return None
    best = None
    for k in range(MIN_SEG, m - MIN_SEG + 1):
        left = vals[:k]
        right = vals[k:]
        diff = _mean(right) - _mean(left)
        if abs(diff) < max(MIN_SHIFT, 3.5 * sig):
            continue
        se = sig * math.sqrt(1.0 / len(left) + 1.0 / len(right))
        if se <= 0:
            continue
        t = abs(diff) / se
        if best is None or t > best[0]:
            best = (t, diff, k)
    if best is None or best[0] < T_MIN:
        return None
    return best


def _best_two_split(centers, vals, sig):
    """Best (low, high, low) split: (score, diff, a, b). The middle
    segment must differ from EACH outer segment (not just from their
    pooled mean, which an edge step contaminates) in the same
    direction, and the two outer levels must agree."""
    m = len(vals)
    if m < 3 * MIN_SEG:
        return None
    thr = max(MIN_SHIFT, 3.5 * sig)
    best = None
    for a in range(MIN_SEG, m - 2 * MIN_SEG + 1):
        for b in range(a + MIN_SEG, m - MIN_SEG + 1):
            outer = vals[:a] + vals[b:]
            mid = vals[a:b]
            diff = _mean(mid) - _mean(outer)
            if abs(diff) < thr:
                continue
            d1 = _mean(mid) - _mean(vals[:a])
            d2 = _mean(mid) - _mean(vals[b:])
            if abs(d1) < thr or abs(d2) < thr or (d1 > 0) != (d2 > 0):
                continue
            if abs(_mean(vals[:a]) - _mean(vals[b:])) > \
                    max(OUTER_AGREE, 0.5 * abs(diff)):
                continue
            se = sig * math.sqrt(1.0 / len(outer) + 1.0 / len(mid))
            if se <= 0:
                continue
            sc = abs(diff) / se
            if best is None or sc > best[0]:
                best = (sc, diff, a, b)
    if best is None or best[0] < T_MIN:
        return None
    return best


# ---------------------------------------------------------------- onset


def _run_median3(ys):
    """3-point running median of the raw series (time order). A 5-point
    window spreads a sharp step over ~5 points and inflates its
    measured transition duration; a 3-point window still blocks an
    isolated noise point (it takes 2 of 3 to flip) without that."""
    out = []
    n = len(ys)
    for i in range(n):
        w = ys[max(0, i - 1):min(n, i + 2)]
        out.append(_median(w))
    return out


def _first_run_onset(xs, ys, lo_lvl, hi_lvl, approx_t, sig, sustained=True):
    """Onset from raw points: midpoint between the last point at the
    old level and the EARLIEST run of 3 consecutive points at the new
    level near approx_t (for a step every later triple also qualifies,
    so the earliest one is the onset, not the closest to approx_t).
    With sustained=True the run must stay at the new level (a transient
    bump does not count). The tolerance is 3 sigma of the raw noise or
    a quarter of the level change, whichever is larger, so a slow
    baseline drift cannot trigger the onset early; it is capped at
    half the change, so a noisy small change still has a reachable
    run threshold."""
    tol = min(max(3.0 * sig, 0.25 * abs(hi_lvl - lo_lvl), 0.02),
              0.5 * abs(hi_lvl - lo_lvl))
    up = hi_lvl >= lo_lvl
    n = len(xs)
    for i in range(n - 2):
        if xs[i] < approx_t - 15.0:
            continue
        if xs[i] > approx_t + 15.0:
            break
        ok = True
        for j in range(3):
            d = ys[i + j] - lo_lvl
            if (d > 0) != up or abs(d) <= tol:
                ok = False
                break
        if not ok:
            continue
        if sustained:
            avail = min(8, n - i)
            cnt = 0
            for j in range(avail):
                d = ys[i + j] - lo_lvl
                if (d > 0) == up and abs(d) > tol:
                    cnt += 1
            if cnt < min(6, avail):
                continue
        # last baseline point: the immediate predecessor, unless it is
        # an outlier (walk back at most 3 points past outliers; a
        # drifting baseline must not pull the bracket far back).
        j = i - 1
        steps = 0
        while j >= 0 and abs(ys[j] - lo_lvl) > tol and steps < 3:
            j -= 1
            steps += 1
        last_base = xs[j] if j >= 0 else xs[i]
        return 0.5 * (last_base + xs[i])
    return approx_t


def _ramp_onset(xs, ys, centers, vals, lo_lvl, hi_lvl, approx_t):
    """Onset for a gradual rise: fit a line to the ramp points and
    extrapolate back to the baseline level. The fit is Theil-Sen
    (median pairwise slope), which a few noisy points at the ramp's
    foot cannot pull shallow the way least squares can. Fits the
    BINNED medians first (much less noisy than raw points); falls back
    to raw points if too few bins sit on the ramp. None if degenerate
    or wildly far from approx_t."""
    total = hi_lvl - lo_lvl
    if abs(total) < 0.05:
        return None
    lo_b = lo_lvl + 0.1 * total
    hi_b = lo_lvl + 0.9 * total
    lo_e, hi_e = (lo_b, hi_b) if total > 0 else (hi_b, lo_b)
    for series in ((centers, vals), (xs, ys)):
        pts = [(x, y) for x, y in zip(series[0], series[1])
               if lo_e <= y <= hi_e]
        if len(pts) < 4:
            continue
        slopes = []
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dx = pts[j][0] - pts[i][0]
                if dx > 0:
                    slopes.append((pts[j][1] - pts[i][1]) / dx)
        if not slopes:
            continue
        slope = _median(slopes)
        if (slope > 0) != (total > 0) or abs(slope) < 1e-6:
            continue
        inter = _median([y - slope * x for x, y in pts])
        t = (lo_lvl - inter) / slope
        if abs(t - approx_t) > 25.0:
            continue
        return t
    return None


def _trans_dur(xs, ys, lo_lvl, hi_lvl, approx_t):
    """20%-80% transition duration from RAW points near approx_t:
    (days, points). Measured on a 3-point running median (not the raw
    points), so isolated noise points cannot trigger an early crossing
    or break the below-level run: a step's median flips within ~2
    points of the step (short duration), a rise's median climbs
    gradually (long duration). None if not found."""
    total = hi_lvl - lo_lvl
    if abs(total) < 0.05:
        return (0.0, 0)
    l20 = lo_lvl + 0.2 * total
    l80 = lo_lvl + 0.8 * total
    up = total > 0

    def beyond(y, lvl):
        return (y - lvl) * (1 if up else -1) >= 0

    def below(y, lvl):
        return (y - lvl) * (1 if up else -1) <= 0

    med = _run_median3(ys)
    n = len(xs)
    i80 = None
    for i in range(n):
        if xs[i] < approx_t - 25.0:
            continue
        if xs[i] > approx_t + 25.0:
            break
        if beyond(med[i], l80):
            i80 = i
            break
    if i80 is None:
        return None
    j = None
    for k in range(i80 - 1, -1, -1):
        if below(med[k], l20):
            j = k
            break
    if j is None:
        return None
    return (xs[i80] - xs[j], i80 - j)


def _confirm(xs, onset):
    """Confirmation per the brief: >=6 readings strictly before onset
    spanning >=10 days, and >=7 at/after onset spanning >=14 days.
    Returns (pre_ok, post_ok) with 1 day of slack for onset error."""
    pre = [t for t in xs if t < onset]
    post = [t for t in xs if t >= onset]
    pre_ok = len(pre) >= 6 and (len(pre) < 2 or pre[-1] - pre[0] >= 9.0)
    post_ok = len(post) >= 6 and (len(post) < 2 or post[-1] - post[0] >= 13.0)
    return pre_ok, post_ok


def _recurring_level(xs, ys, post_lvl, onset, diff, sig):
    """True if the post-change level was already visited as a sustained
    run (>=4 consecutive points, spanning >=2 days) ending at least 3
    points before the change: a return to an earlier regime."""
    tol = min(0.4 * abs(diff), max(0.05, 2.0 * sig))
    n = len(xs)
    # index of the first point at/after the onset
    k0 = next((i for i, t in enumerate(xs) if t >= onset), n)
    run = 0
    run_start = 0
    for i in range(k0):
        if abs(ys[i] - post_lvl) <= tol:
            if run == 0:
                run_start = i
            run += 1
            if run >= 4 and i + 3 < k0 and xs[i] - xs[run_start] >= 2.0:
                return True
        else:
            run = 0
    return False


# ---------------------------------------------------------------- spike


def _raw_spike(xs, ys, sig):
    """Dominant spike-like run on raw active points: >=3 consecutive
    points beyond max(0.10, 3*sigma) from baseline, lasting >=2 days,
    with >=3 points on each side and the local levels before/after
    agreeing (elevation AND recovery). The baseline is taken as the
    median of the first quarter and of the last quarter of the series
    (the global median sits between the levels when a step is present
    and is useless as a baseline); the best candidate over both wins.
    Returns (i, j, level) or None."""
    thr = max(0.10, 3.0 * sig)
    n = len(xs)
    if n < 12:
        return None
    k = max(3, n // 4)
    bases = [_median(ys[:k]), _median(ys[-k:])]
    best = None
    for base in bases:
        i = 0
        while i < n:
            d = ys[i] - base
            if abs(d) <= thr:
                i += 1
                continue
            sgn = 1 if d > 0 else -1
            j = i
            while j + 1 < n and (ys[j + 1] - base) * sgn > thr:
                j += 1
            if j - i + 1 >= 3 and i >= 3 and n - 1 - j >= 3:
                if xs[j] - xs[i] >= SPIKE_MIN_DUR:
                    lvl = _median(ys[i:j + 1])
                    pre = ys[max(0, i - 10):i]
                    post = ys[j + 1:j + 11]
                    if abs(lvl - base) > thr and pre and post and \
                            abs(_median(pre) - _median(post)) <= \
                            max(OUTER_AGREE, 0.5 * abs(lvl - base)) and \
                            abs(lvl - _median(pre)) > \
                            max(0.08, 2.0 * sig) and \
                            abs(lvl - _median(post)) > \
                            max(0.08, 2.0 * sig):
                        score = abs(lvl - base) * math.sqrt(j - i + 1)
                        if best is None or score > best[0]:
                            best = (score, i, j, lvl, base)
            i = j + 1
    return None if best is None else best[1:]


def _single_change(xs, ys, centers, vals, rsig):
    """One binned split -> (label, onset) or None. Decides step vs rise
    (post-slope + transition duration), picks the onset estimator
    (ramp extrapolation for rises, first-run midpoint for steps), then
    applies the recurring-level check and the confirmation rules.
    rsig is the RAW-point noise (the binned sigma is computed here);
    the onset code works on raw points and needs the raw noise."""
    bsig = _mad_sigma(vals)
    sp = _best_split(centers, vals, bsig)
    if sp is None:
        return None
    _t, diff, k = sp
    lo_lvl = _mean(vals[:k])
    hi_lvl = _mean(vals[k:])
    approx_t = centers[k] if k < len(centers) else centers[-1]
    # post-slope: does the level keep moving in the change direction
    # after the transition? (a rise keeps climbing; a step plateaus)
    post = vals[k + 1:]
    rising = False
    if len(post) >= 4:
        first2 = _mean(post[:2])
        last2 = _mean(post[-2:])
        if (last2 - first2) * (1 if diff > 0 else -1) > \
                max(0.06, 0.25 * abs(diff), 2.0 * bsig):
            rising = True
    # Intermediate bins near the split: a step jumps from the old level
    # to the new one in a single bin boundary (0-1 bins strictly
    # between the 20% and 80% levels), while a rise climbs through
    # several. A raw-point transition duration is a second, independent
    # rise signal (a step flips in ~2 points, a rise takes many); its
    # day threshold is 7, not 5, because a drifting pre-step baseline
    # can stretch a step's measured duration to ~5 days.
    l20 = lo_lvl + 0.2 * (hi_lvl - lo_lvl)
    l80 = lo_lvl + 0.8 * (hi_lvl - lo_lvl)
    if hi_lvl > lo_lvl:
        n_mid = sum(1 for c, v in zip(centers, vals)
                    if abs(c - approx_t) <= 15.0 and l20 < v < l80)
    else:
        n_mid = sum(1 for c, v in zip(centers, vals)
                    if abs(c - approx_t) <= 15.0 and l80 < v < l20)
    dur = _trans_dur(xs, ys, lo_lvl, hi_lvl, approx_t)
    dur_long = dur is not None and dur[0] > 7.0 and dur[1] > 5
    if rising or n_mid >= 3 or dur_long:
        onset = _ramp_onset(xs, ys, centers, vals, lo_lvl, hi_lvl, approx_t)
        if onset is None:
            onset = _first_run_onset(xs, ys, lo_lvl, hi_lvl, approx_t,
                                     rsig, sustained=True)
        label = "rise"
    else:
        onset = _first_run_onset(xs, ys, lo_lvl, hi_lvl, approx_t, rsig,
                                 sustained=True)
        label = "step"
    if _recurring_level(xs, ys, hi_lvl, onset, diff, rsig):
        return ("flat", None)
    pre_ok, post_ok = _confirm(xs, onset)
    if not pre_ok:
        return ("flat", None)          # too early: transient, ignore
    if not post_ok:
        return ("insufficient", None)  # tail departure: rule C
    return (label, onset)


# ---------------------------------------------------------------- main


def classify(ts, vs):
    """classify(ts, vs) -> (label, onset). See module docstring."""
    pts = sorted((float(t), float(v)) for t, v in zip(ts, vs))
    xs = [p[0] for p in pts]
    ys = [math.log10(max(p[1], 1e-12)) for p in pts]
    if len(xs) < 4:
        return ("insufficient", None)

    # 1. Floor / active split FIRST; analyse active readings only.
    axs, ays = _floor_split(xs, ys)

    # 2. Rules A and B on active readings.
    if len(axs) < MIN_ACTIVE or axs[-1] - axs[0] < MIN_SPAN:
        return ("insufficient", None)

    sig = _mad_sigma(ays)

    # 3. Raw spike scan (dominant candidate).
    sp = _raw_spike(axs, ays, sig)
    if sp is not None:
        i, j, lvl, _sp_base = sp
        onset = 0.5 * (axs[i - 1] + axs[i]) if i > 0 else axs[i]
        pre_ok, post_ok = _confirm(axs, onset)
        if pre_ok and post_ok:
            # A later sustained change after the recovery wins.
            if len(axs) - j - 1 >= 12:
                sub = _bin_series(axs[j + 1:], ays[j + 1:])
                later = _single_change(axs[j + 1:], ays[j + 1:],
                                       sub[0], sub[1],
                                       _mad_sigma(ays[j + 1:]))
                if later is not None and later[0] in ("step", "rise"):
                    return later
            return ("spike", onset)
        if not pre_ok:
            pass  # start transient: ignore, fall through
        else:
            return ("insufficient", None)

    # 4. Binned analysis.
    centers, vals, _counts = _bin_series(axs, ays)
    if not centers:
        return ("flat", None)
    fvals = _medfilt3(vals)
    bsig = _mad_sigma(fvals)
    if bsig <= 0:
        bsig = sig
    if bsig <= 0:
        return ("flat", None)

    two = _best_two_split(centers, fvals, bsig)
    if two is not None:
        _sc, diff, a, b = two
        lo_lvl = _mean(fvals[:a] + fvals[b:])
        hi_lvl = _mean(fvals[a:b])
        approx_t = centers[a]
        onset = _first_run_onset(axs, ays, lo_lvl, hi_lvl, approx_t, sig,
                                 sustained=False)
        pre_ok, post_ok = _confirm(axs, onset)
        if pre_ok and post_ok:
            return ("spike", onset)
        if not pre_ok:
            pass
        else:
            return ("insufficient", None)

    one = _single_change(axs, ays, centers, fvals, sig)
    if one is not None:
        return one

    # 5. Rule C: a clear upward departure only at the very end, with
    # 2-5 elevated readings and <7 days to the last reading.
    base0 = _median(ays[:max(1, len(ays) * 7 // 10)])
    thr = max(MIN_SHIFT, 3.0 * sig)
    tail = [(x, y) for x, y in zip(axs, ays) if x > axs[-1] - 7.0]
    if 2 <= len(tail) <= 5 and \
            _median([y for _, y in tail]) - base0 > thr:
        # restart transient (follows a floor stretch / long gap)?
        first_tail = tail[0][0]
        idx = axs.index(first_tail)
        gap_before = first_tail - (axs[idx - 1] if idx > 0 else axs[0])
        if gap_before <= 5.0 and not _recurring_level(
                axs, ays, _median([y for _, y in tail]), first_tail,
                _median([y for _, y in tail]) - base0, sig):
            return ("insufficient", None)

    return ("flat", None)


# ---------------------------------------------------------------- I/O wrapper
# Reads each <id>.in from $MAKEFUN_INPUT_DIR (default /input) and writes
# the matching <id>.out to $MAKEFUN_OUTPUT_DIR (default /output): one
# JSON line, keys "label" and "onset_time" only. Core labels map to the
# RULES labels: flat->no_change, step->step_stable, rise->sustained_rise,
# spike->spike_recovery, insufficient->insufficient_data. A change onset
# is clamped into the input time range; otherwise onset_time is null.
import json
import os

_LABEL_MAP = {
    "flat": "no_change",
    "step": "step_stable",
    "rise": "sustained_rise",
    "spike": "spike_recovery",
    "insufficient": "insufficient_data",
}


def _solve_one(ts, vs):
    label, onset = classify(ts, vs)
    if label in ("step", "rise", "spike") and onset is not None:
        t0 = min(ts)
        t1 = max(ts)
        onset = min(max(float(onset), float(t0)), float(t1))
    else:
        onset = None
    return {"label": _LABEL_MAP[label], "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as f:
            data = json.loads(f.read())
        result = _solve_one(data["timestamps"], data["values"])
        with open(os.path.join(out_dir, name[:-3] + ".out"), "w",
                  encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
