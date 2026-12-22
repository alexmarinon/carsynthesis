# Benchmarks

The two hard parts of the pipeline, the RPM tracker and the loop builder, are scored against ground truth.
The numbers below are for carsynth 0.7.0 (tracker version 16). Versions 0.8 and 0.9 add options and generators the benchmark does not use.

## The sets

| set | what it is | what it can tell |
|---|---|---|
| dev | 28 simulated recordings and 57 loop jobs (`carsynth/testing/synth_engine.py`), through an mp3 round trip | exact truth; the code was developed against it |
| held-out | 32 recordings and 70 loop jobs from engines, resonances and seeds not used in development (`heldout.py`) | exact truth and not tuned on, but the same simulator |
| real | 29 constant-RPM loops of one four-cylinder car, engine-bay and exhaust microphones (`fetch_real.sh`; the audio is fetched on demand and never committed) | real timbre with exact RPM. Steady clips are the original audio. Revs, sweeps and holds are replayed from the loop bank along a known RPM curve the way a game engine would, so their transitions are synthetic |
| real car | `real_car.py` makes a car folder from the real set and runs `pipeline.build` on it like any upload | warnings and grades against the truth, end to end |

No set contains a real free-rev recording with independently measured RPM. That is the main gap: on real
audio, moving RPM is only tested on replayed material.

## Running

```bash
cd bench
python eval_tracker.py carsynth.rpm:track                       # add --set heldout, --plot, --only <substring>
python eval_idle.py carsynth.rpm:track                          # idles above the stated idle, without rpm_hint
python eval_loops.py carsynth.loops:build_loop                  # add --set heldout, --tracks carsynth.rpm:track, --save
./fetch_real.sh
python eval_real.py tracker carsynth.rpm:track                  # add --hint --anchors 5
python eval_real.py loops carsynth.loops:build_loop             # add --tracks carsynth.rpm:track
python real_car.py --tier rich                                  # or --tier poor; add --anchors 5
python eval_guide.py carsynth.rpm:track                         # guide mode against the truth; add --set heldout
python eval_match.py                                            # recordings from three microphones; add --set heldout
```

Results go to `bench/_results/` (not tracked). `--tracks truth` (the default) gives the builder the true RPM,
`--tracks carsynth.rpm:track` the tracker's.

## RPM tracker

```python
def track(y: np.ndarray, sr: int, hints: dict) -> dict
```

- `y` mono float, `sr` 48000.
- `hints`: `cylinders`, `layout`, `idle_rpm` (nominal, within 10 %), `redline_rpm`, `kind`
  (`idle|rev|sweep|hold|cold_start|limiter|driving`), `position`; optional `rpm_min`, `rpm_max`,
  `anchors` (`[[time_s, rpm], ...]`, clip time), `cycle_revs`.
- returns `times` (s), `rpm` (crankshaft RPM, NaN where the engine is not running), `confidence` (0..1, how
  clearly the sound repeats; it does not say whether the engine order is right), `info` (`warnings`,
  `alternatives`, `anchors_used`, `anchors_unused`, `anchors_missed`, `assumed_factor`, `rare_order`,
  `level_cut`).

A running frame is a gross error when the estimate is missing or more than 4 % off the truth (40 ms of
tolerance in time). A false alarm is an RPM reported while the engine is not running.

| set | clips | gross error, mean | clips over 2 % | worst clip | fine error, median | false alarms |
|---|---|---|---|---|---|---|
| dev | 28 | 5.6 % | 4 | 65 % | 0.03 % | 0.0 % |
| held-out | 32 | 6.6 % | 5 | 69 % | 0.02 % | 0.0 % |
| real, labels only | 39 | 52.5 % | 25 | 100 % | 0.24 % | n/a |
| real, `rpm_hint` on steady clips and 5 anchors on moving ones | 39 | 6.0 % | 9 | 67 % | 0.27 % | n/a |

What goes wrong:

- **Simulated.** Every clip over 2 % is a quick blip or sweep of an engine whose loudest harmonic changes
  with RPM (boxer, cross-plane V8, odd-firing V6, V12): dev `boxer4_rev_exhaust` 30 %, `v8_cross_rev_exhaust` 38 %, `v8_cross_sweep_exhaust` 22 %, `v8_cross_rev_interior` 65 %; held-out
  `v8_cross_c_rev_exhaust` 37 %, `v8_cross_c_sweep_interior` 56 %, `v6_odd_rev_exhaust` 11 %, `v12_b_rev_exhaust` 33 %, `boxer4_b_rev_exhaust` 69 %. Idle, hold, limiter and cold-start clips and all in-line engines are within 2 %.
- **Real, steady clips.** With labels only, 16 of the
  29 original loops are read at a whole-number ratio of the truth (mean gross error
  55 %): the repeat period is found, but a steady clip does not show
  how many firings it spans. With the `rpm_hint` a user reading the tachometer would give (0.8 to 1.25 times
  the truth), 0 of 29 are off
  (0.19 %).
- **Real, replayed revs, sweeps and holds.** 45 % gross error with labels
  only, 23 % with five anchors per clip. On this car the loudest harmonic
  hands over several times in one rev, and anchors pin the track only near themselves.

So on real recordings the tracker is reliable for idles and steady clips whose RPM is stated, and not for
revs and sweeps without a look at the overlay. The pipeline is built around that: every tracker warning puts
the clip in doubt and holds its loops at grade B until the overlay has been checked (`checked: true`).

### Doubts against the truth

A track counts as wrong when over 2 % of its frames are gross errors, and as flagged when the tracker
doubts it: any of its warnings, an anchor it could not use, an anchor the track does not pass.

| set | wrong, flagged | wrong, not flagged | right, flagged | right, not flagged |
|---|---|---|---|---|
| dev | 3 | 1 | 6 | 18 |
| held-out | 3 | 2 | 5 | 22 |
| real, labels only | 25 | 0 | 14 | 0 |
| real, `rpm_hint` on steady clips and 5 anchors on moving ones | 9 | 0 | 2 | 28 |

"Wrong, not flagged" is the case that matters: a loop from such a clip can reach grade A at a wrong RPM.
"Right, flagged" is the price: loops held at B until someone has looked. The pipeline adds doubts of its
own that are not counted here (an idle away from the stated idle, RPM above the redline, a track outside its
`rpm_hint`).

What the label of a clip settles, and what it cannot:

- An `idle` clip is read near the stated idle, so a cold or fast idle given without `rpm_hint` is read low.
  `eval_idle.py` renders the 10 dev engines idling at 1.5 to 2 times their stated idle at three microphone
  positions: 120 of 120 clips are read at a wrong ratio (mostly half speed), 109 of them with a warning
  and 11 without one (boxer4, v10). The warning, that the scale "rests on the label
  'idle'", comes when the reading without the label would be another idle speed (0.5 to 2.5 times the
  stated one). It cannot come where the loudest repeat at idle is not the firing rate: both readings then
  agree on the halved RPM, which lies inside the window the pipeline accepts for an idle. The same warning
  also shows on some warm idles (in a reviewer's runs: most idles of a 180-degree twin, and the in-line three
  and the boxer four at the interior microphone); the two cases cannot be told apart from the sound.
  `rpm_hint` on the clip settles it, and the pipeline holds an idle in doubt when its file name or notes call
  it cold, fast or high and it has no `rpm_hint`.
- The loudest repeat of an idle can be a high harmonic of the firing rate. Two readings 1.2 to 1.5 times
  apart can then both lie near the stated idle, and the stated idle alone decides. Both idle recordings of
  the real car are like that (16 repeats per engine cycle against 12). In a reviewer's runs they were read
  right with the stated idle from 2 % too low to 13 % too high, and 1.33 times too fast with it 21 % too high.
  The tie is reported either way ("Two readings of this idle are about equally likely"), which holds the
  idle loop at B, and an `rpm_hint` on the clip settles it.
- An anchor or `rpm_hint` that is 10 to 25 % off pulls a clip to a ratio such as 5:4. Two checks catch it:
  the track does not pass the anchor, or most of the clip is read at a count of repeats per engine cycle
  that is no multiple of the cylinder count and that the engine rarely produces.
- A wrong cylinder count is not reliably detected. A V6 described as a four is read at 0.75 times the truth
  in some clips and 1.5 times in others; an in-line four described as a six is read 1.33 times too high in
  every clip, consistently, and nothing in the sound says so.

### A guide in place of the tracker's reading

With `guide: true` a clip's anchors are its RPM curve: near an anchor the reading nearest the curve is taken,
between anchors the one that keeps the RPM continuous, and the period follower supplies the exact value.
`eval_guide.py` gives every rev and sweep of a set its true RPM as guide, at a spacing, and counts the running
frames that are tracked over 4 % off the truth.

| set | clips | | no guide | a point every 0.1 s | 0.2 s | 0.3 s | 0.5 s | 1 s |
|---|---|---|---|---|---|---|---|---|
| dev | 17 | tracked wrong, mean (worst clip) | 7.2 % (49 %) | 0.1 % (0 %) | 0.1 % (0 %) | 0.8 % (2 %) | 0.9 % (6 %) | 2.0 % (9 %) |
| | | tracked at all | 98 % | 100 % | 97 % | 95 % | 90 % | 81 % |
| held-out | 16 | tracked wrong, mean (worst clip) | 9.2 % (67 %) | 0.1 % (2 %) | 0.1 % (2 %) | 0.4 % (2 %) | 0.3 % (2 %) | 0.6 % (7 %) |
| | | tracked at all | 96 % | 100 % | 98 % | 94 % | 91 % | 81 % |

"Tracked at all" counts the frames in which the engine itself was followed plus those, near an anchor and
between followed frames, that took the RPM of the curve. With sparse points fewer frames are tracked because
a reading far from the curve is dropped.
The figures hold for a guide that is right. One that is a whole ratio off is followed just the same, which is
why a guided clip is held at grade B until its overlay has been checked, and on real audio the guide has to
come from reading the spectrum. `cars/mustang_289` shows how that can go wrong: three careful readings of its
rev recording, from the same spectra, differed by factors of 1.33 and 2.67, because a fixed resonance near
120 Hz carries whichever harmonic passes through it. What settled it was following the firing line without a
break from an idle whose RPM was certain (its harmonics 6.7 Hz apart) up into the revs.

## Loop builder

```python
def build_loop(clips: list[dict], target_rpm: float, load: str, hints: dict, cfg: dict) -> dict | None
```

- `clips[i]`: `y`, `sr`, `times`, `rpm` (frame track, NaN where unknown), `kind`, `id`.
- `load`: `on` = material where RPM is rising or held, `off` = RPM falling, `any` = everything (idle).
- `cfg`: `min_s`, `max_s` loop duration bounds.
- returns `audio` (mono float32 that wraps seamlessly), `sr`, `n_cycles` (whole engine cycles), `meta`
  (`planner`, `source_seconds`, `distinct_cycles`, `other_direction`, `max_shift`, `sources`); or `None`
  when no material is within reach. `len(audio) == round(n_cycles * 120 / target_rpm * sr)`.

Each loop is compared with the truth at its RPM: a steady render of the same simulated engine, or the
original loop of the real car. `timbre` is the RMS difference of the 1/6-octave long-term spectra after
removing the overall level; `HNR gap` compares cycle-harmonic to inter-harmonic energy with the reference
(too high is a buzzy single-cycle loop, too low a phasey smear); `seam` is the spectral flux at the wrap
point relative to the rest of the loop (about 1 is inaudible). A perfect answer scores under 0.7 dB timbre.

| set | RPM track | built | timbre, mean | timbre, worst | level error | HNR gap | worst seam |
|---|---|---|---|---|---|---|---|
| dev | truth | 57 of 57 | 1.90 dB | 4.29 dB | 0.64 dB | 2.07 dB | 1.19 |
| dev | tracker | 54 of 57 | 2.21 dB | 6.29 dB | 0.91 dB | 3.19 dB | 1.21 |
| held-out | truth | 70 of 70 | 1.83 dB | 4.33 dB | 0.59 dB | 1.56 dB | 1.31 |
| held-out | tracker | 69 of 70 | 2.25 dB | 9.99 dB | 0.82 dB | 2.93 dB | 1.35 |
| real | truth | 52 of 52 | 1.76 dB | 3.70 dB | n/a | n/a | 1.24 |
| real | tracker, labels only | 52 of 52 | 3.87 dB | 10.91 dB | n/a | n/a | 1.18 |

For scale: cross-fading the nearest stretch of recording (`proto/baseline.py`) scores
8.8 dB mean timbre on dev with the true RPM. Every loop built has the exact length
and pitch (0.00 % RPM error) and no seam above 1.35. With the
true RPM the builder is within about 2 dB of the real car's own loops; the loss in the last row is the
tracker's, not the builder's.

### Recordings from different microphones

`output.match_recordings` brings the recordings of a position to one tone and level. `eval_match.py` records one
simulated engine through three microphones (random smooth EQs of up to 10 dB either way, gains of up to 12 dB) that
cover different RPM ranges and overlap in part. A recording then carries its microphone's EQ plus the correction; when
matching works that sum is the same for all three, so the score is how much it differs between them. The last two
columns match recordings made with one microphone, where every correction is a false one.

| set | sessions | tone, as recorded | matched | level, as recorded | matched | false tone | false level |
|---|---|---|---|---|---|---|---|
| dev | 6 | 3.1 dB | 0.7 dB | 5.7 dB | 1.6 dB | 0.6 dB | 1.6 dB |
| held-out | 6 | 3.1 dB | 0.7 dB | 5.7 dB | 1.6 dB | 0.6 dB | 1.6 dB |

The RPM tracks are the true ones and the microphones differ by an EQ only. Real recordings also differ in room,
compression and engine, which no EQ undoes. Recordings are compared only where the engine does the same (held, pulling
up, falling): comparing an idle with a pull through idle RPM taught the matching some 11 dB of throttle as if it were
microphone.

## End to end on the real car

`poor` is the common upload: an idle and two rev clips per microphone, with nothing stated about their RPM.
`rich` adds a sweep and every second original loop as a `hold`, and its idles and holds carry the `rpm_hint`
a user reading the tachometer would give. Loops are requested at the RPMs of the original loops that were
not given to the pipeline, and compared with them. `anchors` gives every moving clip five true
`[time, rpm]` points. No clip is marked `checked`.

| tier | clips over 2 % gross | grades A / B / C | loops compared | timbre, mean | timbre, worst |
|---|---|---|---|---|---|
| poor | 5 of 6 | 0 / 91 / 0 | 44 | 4.31 dB | 11.74 dB |
| poor, 5 anchors | 5 of 6 | 0 / 87 / 0 | 42 | 4.27 dB | 9.02 dB |
| rich | 8 of 20 | 9 / 44 / 0 | 26 | 4.00 dB | 9.14 dB |
| rich, 5 anchors | 8 of 20 | 10 / 43 / 0 | 26 | 2.65 dB | 4.91 dB |

The grades are the point of this table. Loops that draw on a mistracked rev are wrong in timbre by up to
12 dB, and every one of the compared loops was held at B: the clips
they come from carry warnings. In `poor` no loop reaches A: the idle of this car has two readings about equally
likely and stays in doubt until its RPM is stated. In `rich` the loops graded A are the idle loops and the
loops at the RPM of a `hold` clip, built from steady clips whose RPM is stated; they sit at RPMs whose original
loop was given to the pipeline, so they have no independent reference and are not in the timbre columns. The table therefore shows
that no doubtful loop reached A. It does not measure how good an A loop of a real car is; the nearest
figure for that is the `real / truth` row of the loop table. The cost of the rule is that correct loops from
flagged clips are also held at B until someone has looked at the overlay.

## What the thresholds rest on

- `rpm.SAL_FLOOR` (a frame is reported only where the followed period is salient) separates engines from
  broadband noise only. A mains hum scores a salience of 0.20 to 0.29, a real idle 0.1 to 0.2: no measure of
  periodicity tells them apart. `cold_start` and `idle` clips therefore use level instead (the engine runs
  where the sound stays within `FIRED_DB` = 6 dB of its idling level for 1 s); in
  other clips a steady tone in the background is tracked as an engine and has to be trimmed away.
- Grade limits live in `carsynth/quality.py`: seam 1.8 / 3.5, pitch
  0.25 / 0.8 %, under 0.35 s of recording within
  6 % of the target, source pitched by more than 10 %, fewer than
  8 different engine cycles, half or more from the other throttle state. They are
  engineering choices. What the benchmark shows for them: no loop built in any set comes near the seam or
  pitch limits, and on the real car no loop that draws on a flagged clip is graded A.
- The seam, pitch and coverage measures need no reference, so they are what the pipeline can grade on. They
  cannot see a wrong RPM track: a loop built at twice the true RPM is seamless and exactly "in tune" with
  its wrong label. Only the tracker's warnings and the overlay catch that.

## Throttle state

`on` loops are built from material where the RPM rises or is held, `off` loops from where it falls. Where the
line is drawn depends on the label of the clip:

- `idle` and `hold` clips sit at an RPM by their label. What their track does within 0.3 s is
  taken as jitter of the tracker: the whole clip is `on` material, except where a hold steps down from one
  level to the next, which feeds the `off` loops.
- Every other clip is split by the trend over 50 ms either side of a point, read
  after the crank phase has been corrected against the signal. A stretch where the track wobbles is then
  neither `on` nor `off` and is only used when nothing better is in reach.

The second rule looks like a weakness and is kept on purpose. A rule that smooths the jitter away in every
kind of clip scores slightly better on simulated engines and clearly worse on the real car with the
tracker's own RPM (4.70 dB mean, 17.7 dB worst, against
3.87 and 10.9). About half of what the tracker places
within 6 % of a target in those sessions is at the wrong RPM (0.5, 1.3, 2 or 4 times the truth), much of it
idle lead-ins and plateaus inside rev clips, and a wobbling track is what such a stretch looks like.
Smoothing made it steady material.

Three limits follow. A clip at constant RPM should be labelled `hold` wherever it was recorded; under
`driving` a steady cruise with a jittery track yields little material. A `hold` in which the throttle is
pumped faster than about 1.5 times a second is read as held throughout, so its falls land in `on` loops;
such a clip is a `rev`. And the builder trusts the track: a
slot of the cycle that is short of 8 good grains takes every grain within
0.02 of its best, which helps on average but lets in more of what the tracker got wrong.
On held-out with the tracker's RPM, `i3_b exhaust` at 2000 rpm `off` went from 0.9 to 3.6 dB that way: one of
its twelve grains comes from a stretch tracked at half its true RPM. The builder has no check of its own
against that yet (grains that disagree with the others of their slot could be dropped); the grade does,
through the tracker's warnings.

## Targets from holds

With `rpms: auto` every level a `hold` clip sits at for 1 s (within 3 %) becomes a
target, levels within 6 % of each other are merged by duration, and a grid RPM within
6 % of a held one gives way to it. A hold that settles slowly towards idle at its end can leave a
plateau of its own there and with it an extra target just above idle; trim the tail away.

## Tried and dropped

- **General pitch trackers.** librosa pYIN is wrong on about a third of frames of the dev set; neural f0
  models do not reach down to an idle (a four-cylinder at 800 rpm fires at 27 Hz).
- **Three tracker prototypes** (harmonic comb on a log-frequency axis, log-frequency Viterbi, period
  follower). The period follower with a per-clip decision on the engine order became `carsynth/rpm.py`.
- **Decoding in RPM space** (emission maximised over engine orders, hard RPM continuity): 9.1 to 9.4 % mean
  gross error on dev against 5.6 %, new failures on V10 and V12 clips, no gain on the real revs.
- **A gate on periodicity confidence** instead of salience dropped correct frames of real idle recordings.
- **One jitter-robust throttle rule for every kind of clip**: see "Throttle state".
- **Three loop-builder prototypes.** A granular builder (`proto/lb_granular.py`) is close on timbre
  (1.72 dB mean on held-out against 1.83) but twice as
  far off in level (1.18 dB against 0.59); a
  model-based resynthesis lost the texture between harmonics. `proto/baseline.py` and `proto/lb_granular.py`
  are kept for comparison.
