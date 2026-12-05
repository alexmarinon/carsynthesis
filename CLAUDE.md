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
   alone and may be out by a whole-number ratio.

3. **Check the tracking before building anything.**

   ```bash
   carsynth check cars/<slug>
   carsynth analyse cars/<slug>
   ```

   Open `cars/<slug>/out/report.html` (in a cloud session, screenshot it with Playwright and look). In every
   spectrogram the orange line must sit on a bright ridge for the whole clip. Act on every `WARNING`:

   - idle tracked at about 2x, 1.5x or 0.5x the stated idle: wrong engine order. Fix `layout` / `cylinders`,
     or pin the clip with `rpm_hint: {min, max}` or `anchors: [[time_s, rpm], ...]`.
   - "engine order is ambiguous" or "a steady clip cannot tell engine orders apart": the track may be a
     whole-number ratio off. Get the RPM from the user and set `rpm_hint`.
   - the line stays flat, or steps by 2x, while the harmonics in the spectrogram sweep through it: on real
     cars the loudest harmonic often sits on an exhaust resonance and hands over to the next harmonic as
     the revs change. Add `anchors` where the RPM is known (idle before and after a blip, the peak the user
     reports, the limiter) until the line follows one harmonic through the whole rev. Quick blips of
     boxer and cross-plane V8 engines are the hardest case; prefer their sweeps and holds.
   - talking, wind, a second car: cut it with `trim: [start_s, end_s]`, or set `use: false`.

   Re-run `analyse` until the tracks are right. Loops built on a wrong track are wrong in pitch and cannot be
   rescued later.

   Warnings about the engine order, order changes or jumps put the RPM track itself in doubt, and every loop
   that draws on such a clip is held at grade B. Some of these warnings stay even when the track is right (on
   real cars the loudest harmonic changes during a rev). Once the overlay of a flagged clip has been looked
   at and the line follows one harmonic from start to end, set `checked: true` on that clip. Never set it
   without looking, and remove it again after any change to the clip's `trim`, `rpm_hint` or `anchors`.

4. **Build.**

   ```bash
   carsynth build cars/<slug> --zip
   ```

   Every loop is measured and graded: A = ship, B = listen first, C = do not ship. Read the reasons. The fix
   for a thin or missing RPM range is more source material (the report lists what to record), never hand
   editing a loop.

5. **Deliver** `cars/<slug>/out/<slug>_loops.zip` and `report.html` to the user, and state plainly how many
   loops are A / B / C and which RPM ranges are missing.

6. **Commit** `cars/<slug>/car.yaml` and `cars/<slug>/raw/`. `work/` and `out/` are build products and stay
   untracked.

## Rules

- Change behaviour through `car.yaml`, not with one-off scripts. If the pipeline cannot do something the
  user needs, extend the package, add a test, and bump `carsynth.__version__`.
- Do not tune thresholds to make one car pass. Thresholds live in `carsynth/quality.py` and
  `carsynth/pipeline.py` and are validated on the benchmark (`bench/README.md`).
- `on` loops come from material where RPM is rising or held (throttle open), `off` loops from falling RPM
  (throttle closed). A recording made only of quick blips has very little `on` material per RPM.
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
