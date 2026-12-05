# Vibration Trend Classification and Onset Estimation

Entry for https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08
($20, winner takes all).

`main.py` reads one irregularly sampled vibration series and reports its
underlying trend plus the start of any lasting or temporary change.

## Input / output

- Reads a UTF-8 JSON line from `$MAKEFUN_INPUT_DIR/<id>.in`
  (default `/input`): `{"timestamps": [...], "values": [...]}` —
  equal-length arrays, times strictly increasing elapsed days in
  `[0, 3650]`, values finite positive amplitudes.
- Writes a UTF-8 JSON line to `$MAKEFUN_OUTPUT_DIR/<id>.out`
  (default `/output`) with the same stem:
  `{"label": "<label>", "onset_time": <number|null>}`.
- `onset_time` is a finite number inside the input time range for a
  change, otherwise `null`.

## Labels

- `sustained_rise` — baseline keeps rising through the end.
- `step_stable` — baseline moves to a persistent higher plateau.
- `spike_recovery` — a genuine multi-reading elevation that peaks
  and then recovers toward the earlier baseline.
- `no_change` — baseline stays essentially unchanged.
- `insufficient_data` — fewer than 15 active readings, active span
  under 14 days, or a clear upward departure only at the very end
  with too little tail data to confirm (rules A/B/C in the kit).

## Method

Python 3.13, standard library only, deterministic, ~1 ms per case.

1. Sort by time, drop non-finite / non-positive values, work in
   log10 space (multiplicative level changes become additive shifts).
2. Separate low inactive (sensor-floor) readings from active readings
   and analyse the active readings only.
3. Median-bin the log series onto a regular grid, 3-point median
   filter, robust MAD noise estimate.
4. A raw-spike test for short excursions, a two-split scan for spikes
   (outer levels must agree), and a single-split CUSUM-style scan for
   steps vs rises (20–80% transition width decides step vs rise).
5. Onset by walking back from the detected change to the last
   baseline bin; insufficient-data rules apply when the data cannot
   support a call.

## Layout

- `main.py` — the whole entry (single file, stdlib only).
- `README.md` — this file.
- `LICENSE` — MIT.
