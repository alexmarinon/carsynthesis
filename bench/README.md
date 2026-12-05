# Benchmarks

Synthetic recordings with exact ground truth (`carsynth/testing/synth_engine.py`), pushed through an mp3
round trip, score the two hard parts of the pipeline.

```bash
cd bench
python eval_tracker.py proto.baseline:track --plot
python eval_loops.py proto.baseline:build_loop --save
python eval_loops.py proto.loops_x:build_loop --tracks proto.tracker_x:track
```

## RPM tracker contract

```python
def track(y: np.ndarray, sr: int, hints: dict) -> dict
```

- `y` mono float32, `sr` 48000.
- `hints`: `cylinders`, `layout` (e.g. `i4`, `v8_cross`), `idle_rpm` (nominal, +-10 %), `redline_rpm`, `kind`
  (`idle|rev|sweep|hold|cold_start|limiter`), `position` (`exhaust|engine_bay|interior`).
- returns `times` (s, hop <= 20 ms), `rpm` (crankshaft RPM, NaN when the engine is not running), `confidence` (0..1).

Scoring: a running frame is a gross error when the estimate is missing or more than 4 % off the truth
(+-40 ms tolerance). `ratio_errors` counts gross frames sitting on a wrong engine order (x0.5, x2, x1.5 ...).

## Loop builder contract

```python
def build_loop(clips: list[dict], target_rpm: float, load: str, hints: dict, cfg: dict) -> dict | None
```

- `clips[i]`: `y`, `sr`, `times`, `rpm` (frame track, NaN where unknown), `kind`.
- `load`: `on` = material where RPM is rising (throttle open), `off` = RPM falling (throttle closed), `any`.
- `cfg`: `min_s`, `max_s` loop duration bounds.
- returns `audio` (mono float32, wraps seamlessly from the last sample to the first), `sr`, `n_cycles`
  (whole 720 degree engine cycles in the loop), `meta`; or `None` when no usable material exists.
- `len(audio) == round(n_cycles * 120 / target_rpm * sr)`.

Scoring against a steady-state render of the same engine at the target RPM and the source's mean throttle:
`timbre_rms_db` (1/6-octave long-term spectrum, gain-normalised), `level_db`, `hnr_db` vs `ref_hnr_db`
(cycle-harmonic to inter-harmonic energy: too high = buzzy single-cycle loop, too low = phasey smear),
`roughness` (slow amplitude modulation), `rpm_err_pct`, and seam click/flux ratios (about 1 or below = inaudible seam).
A perfect answer scores timbre < 0.7 dB, HNR gap < 0.5 dB, level < 0.2 dB.

Tiers: `rich` = idle + 2 rev clips + slow sweep + holds; `poor` = idle + 2 rev clips only (the common upload).
