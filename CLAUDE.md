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
   and tell the user which values were assumed. `idle_rpm` is the warm idle. A wrong cylinder count can put
   every clip at a wrong whole-number ratio, not always the same one from clip to clip, and it can do so
   without any warning (a four-cylinder described as a six reads 1.33x everywhere, consistently; described
   as an eight it happens to read right).

2. **Label every clip in `car.yaml`** from the user's description, using only this vocabulary:

   | field | values |
   |---|---|
   | `position` | `exhaust`, `engine_bay`, `interior`, `intake`, `exterior` |
   | `kind` | `idle`, `rev` (free-rev blips), `sweep` (slow climb), `hold` (steady RPM), `pull` (steady RPM under load, as on a dyno), `coast` (closed throttle, steady or slowly falling), `cold_start`, `limiter`, `driving`, `shut_off` (switched off from idle), `pops` (bangs to cut out) |

   `carsynth new` guesses labels from file names and writes `TODO` where a name says nothing or names two
   positions. Of two kinds in one name the one ranking higher in `cold_start`, `limiter`, `sweep`, `rev`,
   `idle` is written (idle then revs: `rev`; sweep into the limiter: `limiter`); only `hold` or `driving`
   next to another kind gives `TODO`. A guess is only a guess: check every label against the user's
   description. If a description does not say where the microphone was or what the engine was doing, ask;
   never guess silently.

   A `coast` is closed-throttle and a `pull` open-throttle material over its whole length, whatever its RPM does: a
   coast feeds `off` loops only (a steady clip with the foot off would otherwise count as `on`), and a pull is
   compared with other recordings pulling, not cruising. Like a hold both need their RPM.

   To combine two engines or two sets of recordings into one voice, give the clips of the second a `layer` and set
   its level in `output.layers`. Without layers the builder takes the best material for each loop, so steady loops
   push blips out and only one of the two is heard. `output.tone: smooth` then evens out what is left.
   Where recordings end below the redline, put a simulated engine beneath them (`carsynth simulate`, then its flac files as
   a layer, as in `cars/subaru_mesh`): level by RPM, rising towards the point where the recordings end, so that the tone has
   changed hands before; `match_recordings` led by the real files, the simulated clips in two or three `setup` groups by RPM.
   Check afterwards that the treble falls towards the top of the spectrum at every RPM, as in the recordings.
   `output.variety: 1.5` for spliced loops that repeat audibly.

   `idle` and `hold` mean the clip sits at an RPM. Their whole length is `on` material, whatever the track
   does from frame to frame, except where a hold steps down from one level to the next (that fall feeds
   `off` loops). So label a cruise at constant RPM `hold`, not `driving`, and label a clip in which the
   throttle is pumped `rev`, not `hold`.

   An `idle` clip is taken to idle near the stated idle. A cold or fast idle (from about 1.4x the stated
   idle) needs `rpm_hint: {min, max}` about 15 % either side of its own RPM: ask the user what it sat at
   whenever a description says cold, fast or high idle. Without the hint the tracker reads it at half speed.
   Often it then says that the scale "rests on the label 'idle'", but not always: engines whose loudest
   repeat is not the firing rate (boxers, V-twins, 180-degree twins, odd-fire V6, V10) give no warning, nor
   does any engine above about 2.5x the stated idle (read at a half or a third). An idle whose file name or
   `notes` say cold, fast, high, choke or warming up is therefore drafted with an `rpm_hint` to fill in, and
   is held in doubt until it has one; put the user's own words about a clip in its `notes`.
   A range wide enough to hold the stated idle as well (max 1.4 times min or more) settles nothing.

   A steady clip (`hold`, `driving`) cannot tell engine orders apart by itself. Ask the user what RPM it was
   at and set `rpm_hint: {min, max}` about 15 % either side. Without it the RPM rests on the cylinder count
   alone and may be out by a whole-number ratio. The range must span everything left in the clip after
   `trim`: when a hold starts or ends at idle, either start the range at idle or trim the idle away. A range
   that leaves part of the clip out can pull the whole track to a wrong ratio (the report then warns that
   the track leaves the stated `rpm_hint`).

   The labels carry assumptions: a `rev` or `sweep` is taken to start or end at idle, a `limiter` clip to
   reach the redline. When the description says otherwise (a pull from 3000, a soft limiter at 4500), set
   `rpm_hint`; a stated range overrides the assumption.

   `shut_off` and `pops` clips become samples and feed no loop. Begin a `shut_off` about 0.2 s before the key is turned, while the
   engine still idles. `pops: [time, ...]` lists single bangs by their first sharp swing, in file time: on a `pops` clip, or on a
   rev or coast that also feeds loops. Leave clipped ones out. Both get their level from the idle of the same recording.

   A recording that holds several things (the audio of a video: a cold start, then an idle, then revs) is
   listed once per part, each entry with its own `position`, `kind` and `trim`; the parts may not overlap.
   The report and every message then name the part (`raw/video.mp3 [18-25 s]`). A time such as 0:26 is
   written 26. Times a user gives for a video are rough: look at the spectrogram and move each `trim` to
   where the part really begins and ends (an engine firing, a camera cut, a step in RPM), and say so.

   `trim: [start_s, end_s]` and `anchors: [[time_s, rpm], ...]` are in seconds from the start of the file,
   the time axis the report and every warning use. An anchor must be right to within about 5 %: one that
   is 10-25 % off pulls the whole clip to a wrong ratio. A figure the user remembers roughly ("revved to
   about 6000") is not an anchor; idle before a blip, a tachometer reading or a limiter are.

   `guide: true` turns a clip's `anchors` into its RPM curve: a smooth line through them decides the engine
   order, and the tracker only refines the RPM around it. Near an anchor a frame takes the reading nearest
   the curve; between anchors the one that keeps the RPM continuous; and a frame near an anchor in which
   the engine could not be followed, lying between frames in which it could, takes the RPM of the curve
   itself (the log and the report say how much of a clip that is). Before the first anchor and after the
   last nothing is tracked, so a guide can cover just the part of a clip whose RPM is known. An `idle` or
   `hold` sits at its RPM by its label: there the curve counts wherever it is level, beyond its ends and
   between two anchors that agree. One anchor is enough for a steady clip; a hold that steps needs one on
   each level, and one wherever it starts or ends away from a level (or a `trim` that leaves that part out).

   A guide is for recordings the tracker cannot hold even with anchors (audio from videos, rooms and
   exhausts with a strong fixed resonance) whose RPM can be read off the spectrum instead: in a steady
   stretch the spacing of neighbouring harmonics is the engine-cycle frequency (RPM / 120 for a four-stroke;
   the second picture of the clip in the report shows them, see step 3),
   and through a rev the firing line (RPM x cylinders / 120 Hz) can be followed frame by frame once a steady
   stretch has shown which line it is. At an anchor the guide must be nearer the truth than half the step
   to the next engine order: within about 10 % for a four-cylinder, 6 % for an eight, 3 % for a twelve.
   Give a point every 0.1-0.2 s through quick blips and a few on slow or steady stretches; start from the
   draft that `analyse` writes (step 3). A guide that is
   off by one order or by a whole ratio is followed without complaint, and none of the tracker's own
   checks of the engine order apply to a guided clip, so it is held in doubt until it is `checked`, and
   what the guide rests on belongs in the clip's `notes`.

   `exact: true` skips the tracker: the RPM runs straight from anchor to anchor and counts as certain. It is for clips
   whose RPM is known at every moment (`carsynth simulate` writes them), never for one read off a spectrum or remembered.

3. **Check the tracking before building anything.**

   ```bash
   carsynth check cars/<slug>
   carsynth analyse cars/<slug>
   ```

   Open `cars/<slug>/out/report.html` (in a cloud session, screenshot it with Playwright and look). In every
   spectrogram the orange line must sit on one of the strongest ridges for the whole clip (ridges are dark
   on a light page, which is what a screenshot shows, and bright on a dark page); anchors show as rings
   on it.
   An idle, hold or driving clip has a second picture below the first, up to 300 Hz over a window of 0.6 s, in
   which the lines of the single engine cycle stand apart (the first one smears them into bands). They lie at
   multiples of RPM / 120 for a four-stroke. The orange ticks mark where the tracked RPM puts them, the long ones
   being the firing lines; pointing at the picture shows them at that time. Every line must have a tick: lines
   without one mean the RPM is too high (twice, when every other line has none). Ticks without a line mean it is too
   low when every other tick falls in a gap all the way up; single ones prove nothing, as the lines between two
   firing lines are faint on an engine that fires evenly into short, equal pipes. To read the RPM yourself, divide the
   distance of two clear lines by the number of steps between them and multiply by 120. Where the RPM moves, the upper
   lines blur first.

   Confidence says how clearly the sound repeats, not whether the engine order is right, so a confident
   track can still be a whole-number ratio off. Act on every `WARNING`:

   - "Tracked idle is ... but car.yaml says ...": either the recording idles there (a cold idle: set a
     narrow `rpm_hint: {min, max}` on the clip, and it gets an idle loop of its own at that RPM) or the
     engine order is wrong (fix `layout` / `cylinders`). This check cannot be relied on to catch a wrong
     cylinder count: the tracker pulls an idle clip towards the stated idle.
   - "engine order is ambiguous" or "a steady clip cannot tell engine orders apart": the track may be a
     whole-number ratio off. For a steady clip get the RPM from the user and set `rpm_hint`. For a rev or
     sweep a hint that spans idle to peak fits both readings and changes nothing: add `anchors`.
   - "Two readings of this idle are about equally likely": the loudest repeat of this idle is a high
     harmonic, and only the stated idle chose between two readings 1.2 to 1.5 times apart; a stated idle that
     is 10-20 % off picks the wrong one. Ask what the recording idled at (a tachometer reading) and set
     `rpm_hint` about 15 % either side.
   - "the RPM scale of this clip rests on the label": the clip never showed the idle (or redline) its label
     promises, and without that label the tracker would read it at the stated ratio. Ask the user for the
     RPM range and set `rpm_hint`. On an `idle` clip the tracker's own reading would also be an idle (0.5 to
     2.5 times the stated one): a cold or fast idle, a wrong cylinder count, or a warm idle whose loudest
     repeat is not the firing rate. Ask what the clip idled at and set `rpm_hint` around it, also when the
     answer is the stated idle.
   - "read at N repeats per engine cycle, which a K-cylinder engine rarely produces": an anchor or
     `rpm_hint` that is 10-25 % off has pulled the clip to a wrong ratio, or the cylinder count is wrong.
     Check the numbers with the user; drop an anchor that rests on a rough memory.
   - "The track passes ... rpm at the anchor": track and anchor disagree there. Check the anchor's time
     and RPM against the overlay; two anchors that cannot both be right show up this way.
   - "The track leaves the stated rpm_hint": either the hint leaves part of the clip out (widen it or trim)
     or the track is at a wrong ratio; if the hint is right, add `anchors`.
   - "the anchor ... was not used": the engine is not tracked at that time. Check the time (file time, not
     time after the trim) or move the anchor onto a tracked part.
   - "The RPM of this clip follows the anchors in car.yaml (guide: true)": always shown on a guided clip. Its
     loops stay at B until the overlay has been compared with the spectrogram and the clip is `checked`.
   - "sudden jumps": the line steps between harmonics somewhere. Find the step in the overlay and anchor
     either side of it.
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
     running (before it fires, after it is switched off) by themselves, by level. When that rule drops more
     than a second that repeats at idle RPM (for a `cold_start`: at the end of the clip) the log says so
     ("taken as engine not running"); if the engine was running there and only the level changed, that
     stretch is simply not used.
   - a `trim` on a `cold_start` clip that cuts the starter away also cuts it from the engine-start sample.

   For a rev, sweep, pull, coast, limiter or driving clip whose engine order is ambiguous, whose mean confidence is
   below 0.75 or whose track leaves the stated `rpm_hint`, `analyse` and `build` also draft the RPM curve in another
   way, from all lines of the spectrum at once. It is the dashed line in the report and stands in
   `work/<clip id>.guide.yaml` as anchors; an advice line names the file. No loop, grade or track uses it. It is a
   first guess and no more:

   1. Compare the dashed line with the spectrogram from start to end: it must follow the firing line. The usual faults
      are a stretch at half or twice the RPM (any engine at idle, V6 and V12 also in the revs) or at another ratio (a
      V8 at 3/8 or 5/8), a peak cut short, and an idle up to 10 % off.
   2. An `rpm_hint` bounds the draft and an anchor holds it 0.2 s either side, so neither cures a long wrong stretch.
      One that is off by the same ratio from end to end is put right by multiplying its points by that ratio.
   3. Copy its `anchors:` and `guide: true` into the clip, correct the points that are off, and say in `notes` what
      the curve rests on. Correct the copy: the file is written anew by every run, and goes once the clip has a guide.
   4. Rebuild, look at the orange line, which now follows the guide, and only then set `checked: true`.

   Never paste a draft without looking. A guide switches the tracker's own checks off. Where the tracker is wrong and
   sure of itself there is no draft, so the overlay of every rev has to be looked at all the same.

   Re-run `analyse` until the tracks are right. Loops built on a wrong track are wrong in pitch and cannot be
   rescued later.

   Warnings about the engine order (ambiguous, rare, resting on the label), a wrong idle, RPM above the
   redline, a track outside its `rpm_hint`, order changes, jumps, and anchors that were not used or that the
   track does not pass put the RPM track itself in doubt, and every loop that draws on such a clip is held
   at grade B. An idle recording in doubt also does not set the car's idle (the stated idle is used).
   Some of these warnings stay even when the track is right (on
   real cars the loudest harmonic changes during a rev). Once the overlay of a flagged clip has been looked
   at and the line follows one harmonic from start to end, set `checked: true` on that clip. Never set it
   without looking, and remove it again after any change to the clip's `trim`, `rpm_hint` or `anchors`.

4. **Build.**

   ```bash
   carsynth build cars/<slug> --zip
   ```

   Every loop is measured and graded: A = ship, B = listen first, C = do not ship. Read the reasons (the
   Notes column of the report's loop table, and `reasons` in `loops.json`). The fix for a thin or missing
   RPM range is more source material (the report lists what to record), never hand editing a loop. With
   `rpms: auto` a loop is also built at every RPM a `hold` clip sits at; a grid RPM within 6 % of a held RPM
   gives way to it, for every position (4000 becomes 4010). The log and the report list requested RPMs and
   positions that were not built and recordings no loop draws on.

   Recordings from different microphones, places or videos sound like different cars, and the ladder jumps in
   tone and level where it changes from one to the next. Set `output.match_recordings: true` for them: it
   learns an EQ and a level per recording where two recordings cover the same RPM with the engine doing the same
   (held, pulling up or falling; an idle is only compared with idling). Clips count
   as one recording when they come from one file. Where that is wrong, say so with `setup: <name>`: the same
   name for files recorded alike (one phone, one place), different names for the parts of a video before and
   after a cut. A cut shows as a break in the harmonic lines, or as the same thing (idle, closed throttle) at
   another level and tone before and after it; a jump in level or treble through which the lines run on is only
   the throttle opening. When some recordings only fill gaps (loops of
   another car, a dull phone), list the ones that set the tone: `match_recordings: [name, ...]`, file names or
   setups; otherwise every added file pulls the common tone its way. The log lists the RPMs each match rests on, and a note the groups of recordings that
   nothing links: each group is matched within itself. Leave the option off for files from one session.

   `level: smooth` (the default) fits one level curve through the loops, `equal` gives every loop the same
   level for a player that sets the volume itself; `volume` in `loops.json` is then what to play each loop at, and
   `natural_db` the recorded curve.

5. **Deliver** the zip in `cars/<slug>/out/` (named `<car.slug>_loops.zip` after the slug in `car.yaml`;
   it holds the loops, start, stop and pop samples, exports, `loops.json` and the report) and `report.html` to the user,
   and state plainly how many loops are A / B / C and which RPM ranges are missing.

6. **Commit** `cars/<slug>/car.yaml` and `cars/<slug>/raw/`. `work/` and `out/` are build products and stay
   untracked. Recordings that are not the user's own (audio taken from other people's videos) do not go
   into a public repository: commit `car.yaml` only, keep `raw/` out with a line in `.gitignore`, and tell
   the user that the recordings have to be uploaded again for a rebuild.

## A car the user has no recordings of

`carsynth simulate cars/<slug>` renders steady clips from `cars/<slug>/virtual.yaml` (see `carsynth/virtual.py` for the
fields, `cars/subaru_sti` for an example) and writes the `car.yaml`; build as usual. Look the engine up: firing order and
relative header lengths decide its character (a cross-plane V8 burbles only when one bank's pipes are 0.3 to 0.6 m longer). Say plainly to the user that the set is simulated and that an A means
technically sound, not true to the car; offer to replace or blend it (`layer`) once they have recordings. `raw/` is
rendered, so it is not committed. Turbo sounds are not part of a car: `carsynth turbo turbos/<slug>` makes them
from `turbo.yaml`.

A turbo diesel comes from `carsynth diesel cars/<slug>` and `diesel.yaml` (README, "A turbo diesel in stems"), as mixes and as stems that add up to them; it does not
pass through `build`. Look up firing order, idle, governed speed, displacement, compression and torque, and say which figures were found and which assumed.
When `diesel.py` changes, measure it against the ranges in `tests/test_diesel.py`. What makes a diesel sound real: every cylinder has a knock of its own that comes back each cycle with
some 75 microseconds of jitter (one knock played six times, a perfect copy and fresh noise all sound wrong), its treble strikes first and its body swells after it into the next firing, pump, needles and valves
tick over gaps that stay almost quiet (gears filling them sound like hiss), and the mechanics grow with the revs almost as fast as the combustion. A starter is louder than the idle but has less bass: gears that howl and hiss, slowed and swollen by every compression, not one steady tone.

Superchargers and straight-cut gears are accessories too (`carsynth supercharger superchargers/<slug>`, `carsynth gearbox gearboxes/<slug>`; README, "Superchargers
and straight-cut gears for any car", has the rules for playing them). For another gearbox look up its tooth counts and add them to `boxes`; say which were found and which
assumed. When `accessory.py` changes, measure the loops against the ranges in `tests/test_accessory.py`, which come from recordings of gears at a tooth rate of 300 to 750 Hz
(there are none for blowers yet): a whine whose harmonics stand clear of their own noise is heard as a siren or a synthesizer, and so is one in which
a single harmonic towers over the rest. A blow rings as noise that dies away sooner the higher it is; a few pitched partials make a chime.
The housing curves are what the recordings show at the listener less the harmonics of the source: do not count one hump in both.

When `virtual.py` changes, measure before listening is asked of anyone: energy that repeats every cycle against energy
that does not, likeness of neighbouring cycles, the third-octave shape and bands that stay loud or quiet at every RPM, beside the same figures of recorded exhausts
(`tests/test_virtual.py` holds the ranges). Too much repetition sounds like a chip, too little like wind.
Real cars are dark: at idle a turbo-back Subaru has only about a ten-thousandth of its energy above 1 kHz. Surplus treble is what the ear calls pixelated, and
it shows first where no hum covers it: start-up, idle, low revs. Real cycles also drift: neighbours are more alike than cycles
eight apart. A start cranks well below the idle in level and jumps by 8 dBA or more when it catches; the starter heaves (its
1 to 4 kHz swell by 7 to 11 dB with each compression), and treble comes with the first combustions, not with the cranking.
At idle the loudest 5 ms of a cycle stand 5 to 10 dB(A) over the median: more is a knock. Peaks above 2 kHz stand at most
about 8 dB over the usual one: more is a crackle. Try other engines too (1, 2, 6 and 12 cylinders, muffler 0 and 0.8).

## Rules

- Change behaviour through `car.yaml`, not with one-off scripts. If the pipeline cannot do something the
  user needs, extend the package, add a test, and bump `carsynth.__version__`.
- Do not tune thresholds to make one car pass. Thresholds live in `carsynth/quality.py` and
  `carsynth/pipeline.py` and are validated on the benchmark (`bench/README.md`).
- `on` loops come from material where RPM is rising or held (throttle open), `off` loops from falling RPM
  (throttle closed). A recording made only of quick blips has very little `on` material per RPM; where one
  state is short the builder fills in from the other, and a loop made mostly that way is graded B.
- Every idle recording gives its position an idle loop at the RPM it idles at (recordings within 6 % of
  each other share one). Beyond 0.7 to 1.45 times the stated idle a recording counts only when it states
  its RPM with a narrow `rpm_hint`; such a cold or fast idle gets its loop next to the one at the car's
  idle, so a position can have two idle loops. On- and off-throttle RPMs within 6 % of an idle loop give
  way to it. `loops.json` has the exact RPM of every loop.
- Derived positions (`derive:` in `car.yaml`) are an approximation and are always graded B.

## Layout

| path | role |
|---|---|
| `carsynth/manifest.py` | `car.yaml` schema and validation |
| `carsynth/rpm.py` | RPM tracker, draft of a guide |
| `carsynth/loops.py` | loop builder |
| `carsynth/position.py` | microphone-position EQ transfer |
| `carsynth/oneshots.py` | engine-start samples |
| `carsynth/virtual.py` | recordings of a simulated engine (`carsynth simulate`) |
| `carsynth/diesel.py` | simulated turbo diesel: loops as mixes and stems, start, stop and revs from a crank model (`carsynth diesel`) |
| `carsynth/preview.py`, `preview_template.html` | the page that plays a diesel pack (`out/preview.html`): stems as MP3, a synth on one turn counter, a simple car |
| `carsynth/turbo.py` | turbo spool loops, blow-off, flutter (`carsynth turbo`) |
| `carsynth/accessory.py` | supercharger and straight-cut gear loops, shifts (`carsynth supercharger`, `carsynth gearbox`) |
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
