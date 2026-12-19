# carsynthesis

`carsynth` turns labelled recordings of one car into seamless constant-RPM loops per microphone
position, plus a QA report. The method is fixed and deterministic: the same recordings and `car.yaml`
give the same loops. Keep it that way.

## Setup (every new session)

```bash
pip install -e ".[dev]"
carsynth selftest
```

`ffmpeg` must be on PATH. `selftest` simulates an engine with known RPM and runs the whole pipeline;
do not process real recordings until it prints `SELFTEST PASSED`.

## When the user uploads recordings

1. **Create the car folder.** Copy the uploads unmodified into `cars/<slug>/raw/`, then

   ```bash
   carsynth new cars/<slug> --name "<Car>" --layout <layout> --idle <rpm> --redline <rpm>
   ```

   Layout, idle and redline anchor the RPM tracker. Take them from the user, otherwise look the engine up
   and tell the user which values were assumed. A wrong cylinder count scales every RPM by a fixed ratio.

2. **Label every clip in `car.yaml`** from the user's description, using only this vocabulary:

   | field | values |
   |---|---|
   | `position` | `exhaust`, `engine_bay`, `interior`, `intake`, `exterior` |
   | `kind` | `idle`, `rev` (free-rev blips), `sweep` (slow climb), `hold` (steady RPM), `cold_start`, `limiter`, `driving` |

   `carsynth new` guesses labels from file names and writes `TODO` where it cannot. If a description does not
   say where the microphone was or what the engine was doing, ask; never guess silently.

   A steady clip (`hold`, `driving`) cannot tell engine orders apart by itself. Ask the user what RPM it was
   at and set `rpm_hint: {min, max}` about 15 % either side. Without it the RPM rests on the cylinder count
   alone and may be out by a whole-number ratio. The range must span everything left in the clip after
   `trim`: when a hold starts or ends at idle, either start the range at idle or trim the idle away. A range
   that leaves part of the clip out can pull the whole track to a wrong ratio (the report then warns that
   the track leaves the stated `rpm_hint`).

   The labels carry assumptions: a `rev` or `sweep` is taken to start or end at idle, a `limiter` clip to
   reach the redline. When the description says otherwise (a pull from 3000, a soft limiter at 4500), set
   `rpm_hint`; a stated range overrides the assumption.

   `trim: [start_s, end_s]` and `anchors: [[time_s, rpm], ...]` are in seconds from the start of the file,
   the time axis the report shows.

3. **Check the tracking before building anything.**

   ```bash
   carsynth check cars/<slug>
   carsynth analyse cars/<slug>
   ```

   Open `cars/<slug>/out/report.html` (in a cloud session, screenshot it with Playwright and look). In every
   spectrogram the orange line must sit on a bright ridge for the whole clip; anchors show as rings on it.
   Confidence says how clearly the sound repeats, not whether the engine order is right, so a confident
   track can still be a whole-number ratio off. Act on every `WARNING`:

   - idle tracked at about 2x, 1.5x or 0.5x the stated idle: wrong engine order. Fix `layout` / `cylinders`,
     or pin the clip with `rpm_hint: {min, max}` or `anchors: [[time_s, rpm], ...]`.
   - "engine order is ambiguous" or "a steady clip cannot tell engine orders apart": the track may be a
     whole-number ratio off. Get the RPM from the user and set `rpm_hint`.
   - "the RPM scale of this clip rests on the label": the clip never showed the idle (or redline) its label
     promises, and without that label the tracker would read it at the stated ratio. Ask the user for the
     RPM range and set `rpm_hint`.
   - "the anchor ... was not used": the engine is not tracked at that time. Check the time (file time, not
     time after the trim) or move the anchor onto a tracked part.
   - "repeats more slowly than the tracker can follow": a big single or twin idling very low; the idle is
     read too high. Pin it with `rpm_hint`.
   - the line stays flat, or steps by 2x, while the harmonics in the spectrogram sweep through it: on real
     cars the loudest harmonic often sits on an exhaust resonance and hands over to the next harmonic as
     the revs change. Add `anchors` where the RPM is known (idle before and after a blip, the peak the user
     reports, the limiter) until the line follows one harmonic through the whole rev. Quick blips of
     boxer and cross-plane V8 engines are the hardest case; prefer their sweeps and holds.
   - talking, wind, a second car: cut it with `trim: [start_s, end_s]`, or set `use: false`. A steady tone
     in the background (mains hum, a fan, another engine idling) repeats just as an engine does and is
     tracked as one; trim it away. Only `idle` and `cold_start` clips drop the parts where the engine is not
     running (before it fires, after it is switched off) by themselves, by level.

   Re-run `analyse` until the tracks are right. Loops built on a wrong track are wrong in pitch and cannot be
   rescued later.

   Warnings about the engine order, a wrong idle, RPM above the redline, order changes, jumps or unused
   anchors put the RPM track itself in doubt, and every loop that draws on such a clip is held at grade B. Some of these warnings stay even when the track is right (on
   real cars the loudest harmonic changes during a rev). Once the overlay of a flagged clip has been looked
   at and the line follows one harmonic from start to end, set `checked: true` on that clip. Never set it
   without looking, and remove it again after any change to the clip's `trim`, `rpm_hint` or `anchors`.

4. **Build.**

   ```bash
   carsynth build cars/<slug> --zip
   ```

   Every loop is measured and graded: A = ship, B = listen first, C = do not ship. Read the reasons. The fix
   for a thin or missing RPM range is more source material (the report lists what to record), never hand
   editing a loop. With `rpms: auto` a loop is also built at every RPM a `hold` clip sits at. The log and
   the report list requested RPMs that were not built and recordings no loop draws on.

5. **Deliver** the zip in `cars/<slug>/out/` (named `<car.slug>_loops.zip` after the slug in `car.yaml`;
   it holds the loops, start samples, exports, `loops.json` and the report) and `report.html` to the user,
   and state plainly how many loops are A / B / C and which RPM ranges are missing.

6. **Commit** `cars/<slug>/car.yaml` and `cars/<slug>/raw/`. `work/` and `out/` are build products and stay
   untracked.

## Rules

- Change behaviour through `car.yaml`, not with one-off scripts. If the pipeline cannot do something the
  user needs, extend the package, add a test, and bump `carsynth.__version__`.
- Do not tune thresholds to make one car pass. Thresholds live in `carsynth/quality.py` and
  `carsynth/pipeline.py` and are validated on the benchmark (`bench/README.md`).
- `on` loops come from material where RPM is rising or held (throttle open), `off` loops from falling RPM
  (throttle closed). A recording made only of quick blips has very little `on` material per RPM; where one
  state is short the builder fills in from the other, and a loop made mostly that way is graded B.
- Each position's idle loop sits at the idle of that position's own recording when it differs from the
  car's (a cold idle against a warm one); `loops.json` has the exact RPM of every loop.
- Derived positions (`derive:` in `car.yaml`) are an approximation and are always graded B.

## Layout

| path | role |
|---|---|
| `carsynth/manifest.py` | `car.yaml` schema and validation |
| `carsynth/rpm.py` | RPM tracker |
| `carsynth/loops.py` | loop builder |
| `carsynth/position.py` | microphone-position EQ transfer |
| `carsynth/oneshots.py` | engine-start samples |
| `carsynth/quality.py` | loop measurements and grades |
| `carsynth/pipeline.py` | orchestration, levels, coverage, advice |
| `carsynth/report.py`, `report_template.html` | QA report and interactive preview |
| `carsynth/testing/synth_engine.py` | engine simulator with exact ground truth |
| `bench/` | benchmark harness for the tracker and loop builder (synthetic, held-out and real audio) |
| `proto/` | baseline and the alternative loop builder the benchmark compares against |

## Tests

```bash
python -m pytest -q
cd bench && python eval_tracker.py carsynth.rpm:track && python eval_loops.py carsynth.loops:build_loop --tracks carsynth.rpm:track
```
