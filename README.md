# carsynthesis

`carsynth` turns labelled recordings of one car (MP3, WAV, M4A, anything ffmpeg reads) into

- seamless **constant-RPM loops** for every microphone position, on-throttle and off-throttle,
- **engine-start samples**,
- a **QA report** (`report.html`) with an RPM overlay on every recording, a grade for every loop and an
  engine you can rev in the browser.

The method is fixed: the same recordings and the same `car.yaml` give the same loops, sample for sample.

## Using it with Claude

1. Open a Claude Code session on this repository.
2. Upload the recordings and say, for each one, **where the microphone was** and **what the engine was
   doing**. Add anything you know about RPM ("held at 3000", "idles at 900 warm, about 1300 cold",
   "revved to about 6000", "limiter cuts at 6800").
3. Name the car, or give the engine layout, idle and redline.

Claude follows the runbook in `CLAUDE.md`: it files the recordings under `cars/<slug>/raw/`, writes
`cars/<slug>/car.yaml`, checks the RPM tracking against the spectrogram, builds, and hands back
`<slug>_loops.zip` and `report.html` with a count of A / B / C loops and the RPM ranges that need more
material.

## Using it by hand

```bash
pip install -e ".[dev]"
carsynth selftest
```

```bash
carsynth new cars/my_car --name "My Car" --layout i4 --idle 850 --redline 7000 --from ~/recordings
```

```bash
carsynth check cars/my_car
carsynth analyse cars/my_car
carsynth build cars/my_car --zip
```

`ffmpeg` must be on `PATH`. `analyse` tracks RPM and writes the report without building loops; look at
it before `build`.

## What to record

A loop can only be as good as the material near its RPM. Think of the recordings as paint: every RPM you
want a loop at needs some paint of that colour, and a quick blip only leaves a thin streak at each RPM
on the way up.

| recording | `kind` | what it gives |
|---|---|---|
| 10 s of warm idle | `idle` | the idle loop; anchors the RPM scale for the whole car |
| slow rev, 10 s or more from idle to near redline (several add up) | `sweep` | on-throttle loops across the range |
| let the revs fall from high RPM with the throttle closed, a few times | part of `sweep` / `rev` | off-throttle loops |
| 3 s steady at a few RPMs | `hold` | the best loops; say what RPM each was held at |
| a few blips | `rev` | fills gaps; thin on its own |
| cold start | `cold_start` | engine-start sample |
| cold or fast idle | `idle` with `rpm_hint` | an idle loop at that RPM; say what RPM it sat at |
| bouncing off the limiter | `limiter` | top of the range |

Repeat for each microphone position (`exhaust`, `engine_bay`, `interior`, `intake`, `exterior`). A
position recorded only at idle can be filled across the range from another position (`derive:`), at
lower quality. Keep talking, wind and other cars out of the recordings, or say where they are so they
can be trimmed. A steady hum in the background (a fan, mains hum, another engine) is the worst
neighbour: it repeats just as an engine does.

## `car.yaml`

```yaml
car:
  name: Example GT
  slug: example_gt

engine:
  layout: i4            # i2 i3 i4 i5 i6 v6 vr6 boxer4 boxer6 v8_cross v8_flat v10 v12 w12 w16 v4 v2 single rotary2 rotary3
  cylinders: 4          # defaults from layout
  idle_rpm: 850
  redline_rpm: 7000
  strokes: 4

clips:
  - file: raw/exhaust_idle.mp3
    position: exhaust   # exhaust | engine_bay | interior | intake | exterior
    kind: idle          # idle | rev | sweep | hold | cold_start | limiter | driving
  - file: raw/exhaust_hold.mp3
    position: exhaust
    kind: hold
    rpm_hint: {min: 2800, max: 3200}      # pins the engine order when the clip cannot
  - file: raw/bay_revs.mp3
    position: engine_bay
    kind: rev
    trim: [2.0, 21.5]                     # seconds of the file to keep
    anchors: [[4.2, 3000]]                # known RPM at a known time of the file
    checked: true                         # the RPM overlay of this clip was compared with its spectrogram
  - file: raw/interior_idle.mp3
    position: interior
    kind: idle
  - file: raw/interior_cold_idle.mp3
    position: interior
    kind: idle
    rpm_hint: {min: 1150, max: 1450}      # an idle that is not the warm idle states its own RPM
    use: true

output:
  rpms: auto            # or a list, e.g. [1000, 2000, 3000]
  spacing: linear       # linear (every `step` rpm) | geometric (every `semitones`)
  step: 500
  loads: ["on", "off"]
  loop_seconds: [2.0, 4.0]
  sample_rate: 48000
  bit_depth: 24
  format: wav           # wav | flac
  level: smooth         # smooth | natural | equal
  export: [beamng]      # optional: beamng | sfz | source

derive:
  - position: interior
    from: exhaust
    method: match_eq    # match_eq needs an interior loop at an RPM the exhaust also has (a warm idle
                        # of each is enough); preset (to interior only) needs none
```

Everything about a car that changes the result lives in this file, so a build can always be repeated.

## What comes out

```
cars/<slug>/out/
  loops/<position>/<slug>_<position>_<idle|on|off>_<rpm>.wav
  oneshots/<position>/<slug>_<position>_start.wav
  loops.json            exact RPM, cycles, grade, gain and sources of every loop
  report.html
  export/<preset>/...   only when output.export is set
  <slug>_loops.zip      with --zip: loops, start samples, exports, loops.json and the report
```

`<slug>` is `car.slug` in `car.yaml`.

- Every loop holds a whole number of engine cycles at exactly its nominal RPM and loops from the last
  sample to the first. WAV loops also carry a `smpl` loop chunk and cue markers.
- All loops of a position start at the same point of the engine cycle, so neighbouring loops crossfade
  in a game engine without phasing.
- `on` loops come from material where RPM was rising or held, `off` loops from falling RPM. Where one
  of the two is short near an RPM the builder fills in from the other and says how much.
- With `rpms: auto`, loops sit on the `step` grid and at every RPM a `hold` recording sits at; a grid
  RPM within 6 % of a held one gives way to it (4000 becomes 4010), for every position.
- Grades: **A** ship, **B** listen first, **C** do not ship. Each grade lists its reasons (seam, pitch,
  too little recording near that RPM, source pitched too far, too few different engine cycles, mostly
  material of the other throttle state, low tracking confidence, derived, or drawn from a recording
  whose RPM track was flagged and has not been marked `checked`).

## How it works

1. **RPM tracking** (`carsynth/rpm.py`). An engine repeats itself every two crank revolutions. The
   tracker finds the repeat period of the sound over time, like a timing light that is tuned until the
   picture stands still, then decides once per clip how many of those repeats make one engine cycle,
   using the cylinder count, the stated idle and redline, the kind of clip, and how the period behaves
   when the loudest harmonic changes. Hearing a drummer without a metronome is the same problem: the
   pattern repeats whether they play quarter notes or eighths, and a tempo hint settles it. That hint is
   `idle_rpm` for most clips, `rpm_hint` or `anchors` when a clip stands alone.
2. **Loop building** (`carsynth/loops.py`). Each recording is re-read on a crank-angle grid instead of a
   time grid, which is the audio version of re-timing film so that a wheel turns at constant speed: the
   pitch becomes exactly the target RPM. Stretches near the target are lined up on the engine cycle and
   joined at the same point of the cycle, as a tape edit made on the beat. Steady material is kept in
   long runs; from sweeps and blips the builder rotates through the closest single cycles so no one
   cycle repeats audibly.
3. **Microphone positions** (`carsynth/position.py`). A position without material across the range is
   derived from another one by matching its long-term spectrum where both exist, a tone control learnt
   from the pair. It is an approximation and always graded B.
4. **Levels, phase, grading** (`carsynth/pipeline.py`, `carsynth/quality.py`). Level jumps between
   neighbouring loops are smoothed, loops are rotated to a common cycle phase, and every loop is
   measured for seam, pitch and source coverage.

## How well it works

Scores and their limits are in `bench/README.md`.

## Other software

- **Crankcase REV**, **AudioMotors**, **Krotos Igniter**: commercial granular engine synthesisers.
  They want smooth ramp recordings and replace loop sets with one interactive model; use them when a
  game needs the engine as a live instrument and the licence fits.
- **FMOD Studio**, **Audiokinetic Wwise**: where loop sets like these are normally played back (an RPM
  parameter crossfading loops, AutoPitch set to each loop's exact RPM, a load parameter between the
  `on` and `off` banks).
- **BeamNG.drive**, **sfizz** (SFZ sampler), **Source engine**: targets of the built-in exports.
- **Audacity**: trimming recordings and checking the spectrogram by eye.

Existing libraries were tried first. General pitch trackers (librosa pYIN, neural f0 models) are built
for voices and instruments: on the benchmark pYIN was wrong on about a third of frames, and the neural
models cannot go low enough for an idle (a four-cylinder at 800 rpm fires at 27 Hz). Music loop finders
(PyMusicLooper) look for beats, where an engine needs whole engine cycles. The method here follows
computed order tracking and pitch-synchronous engine synthesis (Jagla, Maillard and Martin, JASA 2012).
File names in other scripts become clip ids through `anyascii` (ISC licence; Unidecode is GPL, and the
standard library's NFKD folding leaves nothing of a name without Latin letters). `car.yaml` is read with
PyYAML and a loader that refuses a key written twice; ruamel.yaml and strictyaml do the same at the price
of a second YAML dialect.

## Development

```bash
python -m pytest -q
```

```bash
cd bench && python eval_tracker.py carsynth.rpm:track && python eval_loops.py carsynth.loops:build_loop --tracks carsynth.rpm:track
```

`bench/README.md` describes the benchmark and the current scores.
