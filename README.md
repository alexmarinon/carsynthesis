# carsynthesis

`carsynth` turns labelled recordings of one car (MP3, WAV, M4A, anything ffmpeg reads) into

- seamless **constant-RPM loops** for every microphone position, on-throttle and off-throttle,
- **engine-start, shut-off and pop samples**,
- a **QA report** (`report.html`) with an RPM overlay on every recording, a grade for every loop and an
  engine you can rev in the browser.

The method is fixed: the same recordings and the same `car.yaml` give the same loops, sample for sample.

## Using it with Claude

1. Open a Claude Code session on this repository.
2. Upload the recordings and say, for each one, **where the microphone was** and **what the engine was
   doing**. Add anything you know about RPM ("held at 3000", "idles at 900 warm, about 1300 cold",
   "revved to about 6000", "limiter cuts at 6800"). One recording can hold several things (the audio of
   a video with a cold start, an idle and some revs): give the time of each part, as in "0:10-0:15 cold
   start, 0:18-0:25 idle from the rear".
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
| 10 s of warm idle | `idle` | the idle loop; anchors the RPM scale for the whole car, so say what the tachometer showed |
| slow rev, 10 s or more from idle to near redline (several add up) | `sweep` | on-throttle loops across the range |
| let the revs fall from high RPM with the throttle closed, a few times | part of `sweep` / `rev` | off-throttle loops |
| 3 s steady at a few RPMs | `hold` | the best loops; say what RPM each was held at |
| holding an RPM under load (a dyno, a hill) | `pull` | on-throttle loops with the sound of an engine working |
| coasting in gear, foot off, 3 s at a few RPMs | `coast` | the best off-throttle loops; say what RPM |
| a few blips | `rev` | fills gaps; thin on its own |
| cold start | `cold_start` | engine-start sample |
| switching off from a warm idle | `shut_off` | engine-stop sample; begin while it still idles |
| pops and bangs of the exhaust | `pops` with their times | single pops to play on a lift-off |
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
    kind: idle          # idle | rev | sweep | hold | pull | coast | cold_start | limiter | driving | shut_off | pops
  - file: raw/exhaust_hold.mp3
    position: exhaust
    kind: hold
    rpm_hint: {min: 2800, max: 3200}      # pins the engine order when the clip cannot
  - file: raw/bay_revs.mp3
    position: engine_bay
    kind: rev
    trim: [2.0, 21.5]                     # seconds of the file to keep
    anchors: [[4.2, 3000]]                # known RPM at a known time of the file
    # guide: true                         # the anchors are the RPM curve itself; the tracker only refines it
    # exact: true                         # the RPM is known, straight from anchor to anchor; nothing is tracked
    # layer: second                       # a second voice, blended under the first (output.layers)
    # setup: phone at the kerb            # clips recorded alike; by default those of one file (match_recordings)
    # pops: [8.07, 11.49]                 # times of single bangs, cut out as samples; the clip still feeds its loops
    checked: true                         # the RPM overlay of this clip was compared with its spectrogram
  - file: raw/walkaround_video.mp3        # one recording, several parts: list it once per part,
    position: exhaust                     # each with its own trim; parts may not overlap
    kind: cold_start
    trim: [10, 17]
  - file: raw/walkaround_video.mp3
    position: exhaust
    kind: idle
    trim: [18, 25]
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
  tone: natural         # natural | smooth (bring loops whose tone stands out nearer to the rest of the ladder)
  layers: {second: -3}  # optional: level of each clip layer against the main voice, dB; or dB by RPM,
                        # e.g. {second: {1000: -9, 4000: 0}}: straight lines over ln(RPM), held flat outside
  match_recordings: true  # optional: bring recordings made with different microphones to one tone and level;
                          # or a list of the recordings whose tone the others are brought to
  variety: 1.5          # optional: seconds of different engine cycles a loop spliced from revs is to hold
  eq: {1000: 0, 3000: 4}  # optional: dB by Hz laid over every recording after matching, held flat outside
  export: [beamng]      # optional: beamng | sfz | source

derive:
  - position: interior
    from: exhaust
    method: match_eq    # match_eq needs an interior loop at an RPM the exhaust also has (a warm idle
                        # of each is enough); preset (to interior only) and yard (exhaust to exterior
                        # only: the reflections of an open yard, four metres to the side) need none
```

Everything about a car that changes the result lives in this file, so a build can always be repeated.

## What comes out

```
cars/<slug>/out/
  loops/<position>/<slug>_<position>_<idle|on|off>_<rpm>.wav
  oneshots/<position>/<slug>_<position>_<start|stop|pop1|pop2...>.wav
  loops.json            exact RPM, cycles, volume, grade and sources of every loop, and how to join the samples
  report.html
  export/<preset>/...   only when output.export is set
  <slug>_loops.zip      with --zip, or when an older one is there: loops, samples, exports, loops.json and the report
```

`<slug>` is `car.slug` in `car.yaml`.

- Every loop holds a whole number of engine cycles at exactly its nominal RPM and loops from the last
  sample to the first. WAV loops also carry a `smpl` loop chunk and cue markers.
- All loops of a position start at the same point of the engine cycle, and the phases of their first engine orders are
  brought to within 45 degrees of the loop below, so neighbouring loops crossfade in a game engine without phasing or a hole in
  the bass. For that the player must keep all loops at the same point of the cycle. Volumes for a crossfade at `x` (0 to 1):
  `(1 - x) ^ 0.75` and `x ^ 0.75`, also between `on` and `off`. The idle loop (`load: any`) is the lowest loop of both: it takes no
  part in the crossfade between them, only in that over the revs. Equal power (`^ 0.5`) makes the hum swell by about 2.5 dB between every two loops.
- `on` loops come from material where RPM was rising or held, `off` loops from falling RPM. Where one
  of the two is short near an RPM the builder fills in from the other and says how much.
- With `rpms: auto`, loops sit on the `step` grid and at every RPM a `hold` recording sits at; a grid
  RPM within 6 % of a held one gives way to it (4000 becomes 4010), for every position.
- `volume` in `loops.json` (0 to 1) is what to play each loop at, times the crossfade; the start sample has one too. It follows
  how the loudness of the car changed over revs and throttle in the recordings, by ear, with a little under half of the range: a
  real one can be 40 dB louder at the redline than at idle, which leaves nothing of the idle on a phone. Loops of equal power are
  not equally loud: the deep bass of an idle counts for little, and `volume` makes up for that. How wide the range is
  is a matter of taste: `volume ** 1.5` opens it (nearer to a real car heard from one spot), `volume ** 0.7` closes it (small speakers).
- `natural_db` in `loops.json` is the level each loop was recorded at, against the loudest one of its position:
  the measured curve behind `volume`. Both mean something only where the recordings share a
  level (one recording session, or `match_recordings`).
- Clips with a `layer` make loops of their own, which are blended under the loops of the clips without one: same RPM,
  same number of engine cycles, their first engine orders brought into phase so that none cancels. A layer idles where
  the main voice does. Where only one voice has a loop it stands alone, at the level the main voice had where both
  last sound. Simulated clips (`exact`) of a layer keep their level against each other when recordings are matched,
  and a layer that goes on above the main voice and has a loop for most of its own also sets the level of them all
  (`natural_db`), as revs recorded without load say little about how loud a driven car is. `cars/subaru_mesh` is an example: real
  recordings up to 4500 rpm, a simulated engine that fades in beneath them and carries on to the redline.
- `variety`: a rev passes an RPM in a fraction of a second, so its loops are spliced from few engine cycles, and a short
  pattern that comes round is heard as a machine. This takes in more cycles, from a little further away, and strings them so
  that each is followed by the one most like its real successor. A cycle that holds a pop is left out: once in a recording it
  is life, coming round it is a tick. The price is source material pitched further (more B grades). Over several recordings it
  needs `match_recordings`, or cycles of different tone are strung together.
- `tone: smooth` fits how every third-octave band moves over the RPM range and brings each loop most of the way to that
  fit, by a broad curve of at most 8 dB. For ladders built from several cars; one car recorded once does not need it.
- With `match_recordings: true` the recordings of a position are compared where two of them cover the same RPM
  with the engine doing the same (held, pulling up, falling), and each gets an EQ (at most 12 dB per band either way, plus a level) that brings it to their common tone.
  They meet in the middle, so a much duller or thinner recording also dulls or thins the others: name the good ones
  (`match_recordings: [exhaust_revs.mp3, exhaust_idle.mp3]`), and the rest is brought to their tone instead.
- Grades: **A** ship, **B** listen first, **C** do not ship. Each grade lists its reasons (seam, a level step at the loop point, pitch,
  too little recording near that RPM, source pitched too far, too few different engine cycles, mostly
  material of the other throttle state, low tracking confidence, derived, or drawn from a recording
  whose RPM track was flagged and has not been marked `checked`).

The start sample ends at idle: its fade lies where the engine comes down to the RPM of the idle loop, at the level of that
loop. An engine that catches is far louder than its idle, and that jump is what makes a start, so it is not compressed: all
loops of the car are turned down instead, alike and by up to 6 dB, as far as the peaks of the start need. What is over after
that lowers the start sample; `level_vs_idle_db` in `loops.json` then says by how much. Its `volume`
makes up for that.

Several idles are told apart: the start leads to the idle loop nearest the RPM at which it settles (`idle_loop_rpm`). When it
settles near none of them, the report says that the pitch will jump there.

Derived positions have a start, a stop and pops of their own, made from those of the position they come from; play the one of the
position in use. A simulated car has a start for each position, but no stop and no pops.

## Playing them

A game needs the crossfades above and a few small things around them. The preview in `report.html` does all of this, so its
script can be read as an example.

- **Start.** Play the sample at its `volume`. At `idle_from_s` into it (0.6 s before its end) start the idle loop and bring it in
  over `idle_in_s`; the sample fades out by itself. An idle loop that starts only when the sample has ended leaves a hole.
- **Stop.** Let the revs fall to idle, then start the stop sample at its `volume` and take the loops out over `idle_out_s`.
- **Idle.** A held RPM is the one thing a real idle never has. Let it hunt a little, and drive every loop with the one RPM that
  comes out; fade the hunting out by one and a half times the idle RPM. Every frame of `dt` seconds:

  ```
  x += -x / 0.6 * dt + sqrt(2 * dt / 0.6) * gauss()      # gauss(): normally distributed, mean 0, spread 1
  w += (x - w) * dt / 0.15
  rpm_heard = rpm * (1 + 0.012 * w)
  ```
- **Pops.** After a lift-off from high revs (above about 40 % of the redline) play one to three of them while the revs fall through the lower third of the range,
  never the same one twice running. Their level is made for the `volume` of the `off` loop then sounding, times 0.6 at low revs.
- **Limiter.** Cut the `on` loops for some 50 ms every 0.1 to 0.15 s, and play a pop into most of the gaps at about 1.2 times the
  `volume` of the `on` loop; under a sounding loop it would not be heard. The peaks of a pop reach full scale, so leave the master some room.

## A car without recordings

`carsynth simulate cars/<slug>` renders the recordings of an engine described in `cars/<slug>/virtual.yaml` (firing order,
header pipe lengths per cylinder, turbo, exhaust length, muffler, RPMs, seconds per clip) and writes a `car.yaml` for them; `carsynth build`
then makes loops from them like from any upload. `cars/subaru_sti/virtual.yaml` is an example: its unequal header pipes are
what makes it rumble. The engine's character comes from the header lengths alone, not from the layout name: for a cross-plane
V8 make the pipes of one bank 0.3 to 0.6 m longer than those of the other, or it sounds as even as a flat-plane one. A simulated car has exact RPM and a clean, even ladder, but it is a model, not the car: grades say
that a loop is technically sound, not that it sounds like the real one. Recordings of the car always beat it. A new
`simulate` overwrites `car.yaml`.

A real exhaust never makes the same sound twice, and an engine that does is heard as a synthesizer. So no two combustions
of the model are alike, the gas they push out is turbulent, and pipes, tailpipes, muffler skin, engine and air box are
heard in a yard and not in a void; the place adds little colour that stays put while the revs move, as a honk would, and the exhaust a few dB of its own. How much of the sound repeats was set by recordings of three real engines: under load
the part that comes back every cycle is about 10 dB above the rest below 150 Hz, level with it around 1 kHz and 7 dB
below it at 1.5 to 4 kHz, and neighbouring cycles are 0.8 alike (an exact copy is 1).

## A turbo diesel in stems

```bash
carsynth diesel cars/landcruiser
```

renders a turbo diesel from `cars/<slug>/diesel.yaml` (firing order, idle, governor, displacement, torque, pipe lengths; `cars/landcruiser` is
the straight six of a Toyota Land Cruiser 80). It writes the loops directly, without `carsynth build`, in two forms:

- **Mixes** (`mixes/<position>/`): the whole engine at `exterior`, `exhaust`, `engine_bay` and `interior`.
- **Stems**: `exhaust`, `combustion` (the clatter), `mechanical` (valves, injection pump, gears), `intake` and `fan`, once as heard outside
  (`stems_outside/`) and once through the bulkhead (`stems_cabin/`).

There is an `on` and an `off` loop per RPM, a warm and a cold idle, and one-shots: a cold and a warm start, a stop, three revs and three gear
changes. The one-shots come as mixes and stems too, with stems of their own for the `starter`, the `turbo` and the `driveline`. The turbo also has loops by
shaft speed (`turbo/`). `out/pack.json` lists everything.

**To listen**, open `out/preview.html` in a browser: one file, no network. It drives the pack by the rules below (throttle, brake and gears by key, touch or slider, or a
fixed RPM and load), switches between the positions, has mute, solo and a fader for every stem, a live spectrum, and a play button for every file. It shows the loops now sounding with weight and playback speed, the
numbers a player of your own should arrive at. Its sound is MP3, below the WAV files in quality. Its script can be read as an example: `Synth` keeps the loops in step, `drive` is the engine and the car.

**Playing stems.** Play each file at its `volume`. All stems of one loop have the same length and belong to the same turns of the crank:
start them together, give them the same playback speed (`rpm / loop rpm`), and they stay locked. Then

```
mix(position) = sum over the stems of  positions[position].gain[stem] * stem.volume * stem      # stems of the view positions[position].stems: outside or cabin
```

holds sample for sample, so any balance between two positions, or any of your own, is only a matter of gains. With 3D sound place them on
the car instead and leave the gains at 1: `exhaust` at the tailpipe, `combustion`, `mechanical`, `intake` and `turbo` under the bonnet, `fan`
behind the grille. Between two RPMs crossfade as with any other loops, all stems with the same weights; most of a diesel is noise, so weights to the power 0.6 keep
the level where 0.75 lets it sink by 1.5 dB half way. The idle loop is the bottom rung of both the `on` and the `off` ladder: add its two shares before the
power, or it plays up to 2.4 dB too loud.

**One-shots** join the loops as in "Playing them": starts and revs fade out by themselves; from `idle_from_s` on bring in the loop named by `idle_loop` over `idle_in_s`.
Revs and the stop begin at a warm idle: take the loops out over `idle_out_s`. `key_s`, `fires_s`, `pedal_s` (down, up, ..) and `cut_s`
say when what happens in them: to have the engine die the moment the key is turned, begin the stop sample at `cut_s` less 0.1 s and fade it in over `idle_out_s`, or it ticks. `rpm_20hz` is their RPM
every 0.05 s, for the needle, or to break off a rev and go on with the loops. The turbo is part of these samples: silence its loops
meanwhile and go on from `turbo_krpm_end`. A rev swells more than the loops do at the same RPM, as an event of its own.

**The turbo** is in none of the loop mixes, because it lags behind the engine. Let a shaft speed of its own chase the `turbo_krpm` that
`pack.json` gives for every loop (its `on` and `off` value, blended by throttle), with about 1 s on the way up and 2 s down; crossfade the
two `turbo` loops around it, playing each at `krpm / loop krpm`. Over a mix, play the view of that
position (`positions[position].stems`) at `volume * positions[position].gain.turbo`. It lies some 20 dB under a pulling engine and comes through once the foot is off. A diesel has no
throttle plate, so there is no blow-off, and none of the recorded ones flutters.

**What a diesel does differently.** The clatter stands out most at idle and at light load; without fuel it is gone, so the `off` loops just above the
idle are 1.5 to 3 dB quieter than the idle, and duller. Let the governor feed fuel there: about 0.1 of the `on` loop at idle, none from 1.25 times idle up. A governor holds the top speed, so there is
no limiter to stutter: at `governed_rpm` blend towards the `off` loop until the revs hold. When the foot comes off, all stems fall together, over 0.3 to 0.4 s,
and they come back together within 0.2 s; only the turbo lags. In the cabin too, load is the exhaust and the clatter: both lose 8 to 9 dB without fuel, the mechanics hardly any. The loops
hold their speed closely, so that neighbours stay in step; a governed diesel wanders by 0.3 to 0.5 % at any speed, so keep a third of the idle's hunting (`0.004 * w`) in the
RPM all the way up.

**What it was held against.** None of the recordings is of this engine. The sound was set by some 60 open recordings of other diesels, eight idling straight sixes among them:
octave spectra outside and at the tailpipe, how much of a third octave comes back every cycle (at idle about half at 500 Hz to 1 kHz, a fifth at 2 kHz, nothing above 3 kHz; more with the revs), how
deep the clatter swells and sinks between two firings (4 to 8 dB outside, 10 to 14 dB in the clatter alone), speed and level through start, flare and stop. `tests/test_diesel.py` holds the ranges.

## Turbo sounds for any car

`carsynth turbo turbos/<slug>` renders `turbo.yaml` into loops at a ladder of shaft speeds, a blow-off and a flutter
(compressor surge), all in `out/<slug>.zip`. They hold no engine sound and can be played over any car.

- Drive them with a spool value of their own (0 to 1, `spool` of each loop in `turbo.json`): let it chase
  throttle x revs with a lag of about 0.4 s up and 0.7 s down, crossfade the two loops around it and set the playback
  speed to `spool / loop spool`.
- All loops have the same level. The real one grows steeply: volume about `spool ** 2` (`natural_db`).
- Throttle shut above about half spool: play `blow_off` (vented valve) or `flutter` (no valve).
- A larger turbo: the same loops at a playback speed of 0.7 to 0.8 and a longer lag; a small one 1.2 to 1.3.

## Superchargers and straight-cut gears for any car

```bash
carsynth supercharger superchargers/muscle_v8      # rotors with lobes: growl and whine; superchargers/centrifugal: whistle and air
carsynth gearbox gearboxes/straight_cut
```

Each renders its yaml file into loops with the throttle open (`on`) and shut (`off`), from outside (`exterior`: for the exhaust, exterior
and engine-bay loops of a car) and from the cabin (`interior`), plus one-shots, all in `out/<slug>.zip`. They hold no engine sound.

Play them over any car: the two loops around the RPM, each at speed `rpm / loop rpm` and at its `volume`, crossfaded with `(1 - x) ^ 0.5` and
`x ^ 0.5`, between `on` and `off` too. They need no common point of the cycle as engine loops do: start each one anywhere. Below the lowest
loop play that one alone, slower, at `volume * clamp(1.3 * rpm / lowest_loop_rpm - 0.3, 0, 1)`; there is no idle loop.

The volumes sit under an engine pack from `carsynth build` played at its own, and fit `cars/mustang_mesh`. One factor for all loops of a pack
makes the accessory louder or quieter. Engine packs differ, most of all from outside. For the same balance use about 0.65 over the `exterior`
loops of `cars/subaru_mesh`, 0.8 over its `exhaust` loops, 0.7 over `cars/subaru_wrx`, and over `cars/subaru_sti` 1.7 (`exterior`) or 1.4
(`exhaust`, `interior`).

**Supercharger.** `rpm` is the engine's. Fade between `on` and `off` over about 0.1 s, the time the bypass valve takes. Throttle shut from
high revs: play one of `bypass1` to `3` at its `volume`, never the same one twice running. Another pulley: multiply the RPM by
`new ratio / ratio` (`ratio` in `supercharger.json`); a smaller pulley on the blower turns it faster and sounds higher.

**Gearbox.** One set of loops serves every gear of every gearbox, because a gear whines at the rate its teeth meet. `gearbox.json` has a
table per gearbox (`boxes`), with the factor `pitch` of every gear:

```
shaft_rpm = wheel_rpm * final ratio * gear ratio       # of YOUR car; the same as the engine's RPM once the clutch is closed
gear_rpm  = shaft_rpm * pitch[gear]                    # look the loops up with this
```

- Drive it from the wheels, not from the engine: a car that stands in gear, or pulls away on a slipping clutch, would otherwise whine as if it
  were moving. Fade between `on` and `off` over about 0.05 s.
- Boxes with an `input` pair (rear-wheel-drive cars with the engine in front) have a second whine that never changes with the gear: another
  voice at `shaft_rpm * input_pitch`, at 0.6 of the volume. A gear with `pitch: null` is direct drive: only the input pair turns, at 0.3.
- Changing gear: cut the whine while the shift lasts, 60 ms up and 130 ms down (the new gear strikes some 30 and 80 ms in). Start one of
  `shift_up1` to `3` (or `shift_down1` to `3`, never the same one twice running) as the cut begins, and come back at the new pitch at once. Do
  not glide. The `volume` of a shift is that of one at the redline with the throttle open; play it at
  `volume * sqrt(rpm / redline) * (0.6 + 0.4 * throttle)`, both as they were just before the shift.
- Neutral or clutch down: no whine. Idling in neutral with the clutch up: the `rattle` loop for the engine's cylinders (`load` is `neutral`;
  keep it out of the ladder) at speed `rpm / loop rpm`; fade it out between idle and 1.5 times idle.
- The final drive, if wanted, is a third voice that follows the road, in neutral too: `wheel_rpm * final ratio * final.pitch`, at 0.7 of the
  volume. It stays in the background; leave it out if sounds are scarce.
- Reverse: the `pitch` of first gear, whose teeth are nearly the same.
- Another gearbox: add its teeth to `boxes`, `[driven, driving]` for every gear, and render again; the loops stay the same.

The sounds are simulated. What they are made of was measured on recordings of real blowers and of gears that whine (reversing cars, old lorries):
how strong each harmonic is and how much of it the noise of the contact hides, how far every one swells and fades by itself, how much the pitch
wanders, what the throttle changes. Fixed resonances of the housing colour them, so the tone changes as the revs climb through them. No clean recording of a
racing gearbox was found, so the gears are those of road cars and lorries with a race box's teeth. Tooth counts of superchargers are not published;
those in the yaml files were chosen to put the whine where recordings have it.

## How it works

1. **RPM tracking** (`carsynth/rpm.py`). An engine repeats itself every two crank revolutions. The
   tracker finds the repeat period of the sound over time, like a timing light that is tuned until the
   picture stands still, then decides once per clip how many of those repeats make one engine cycle,
   using the cylinder count, the stated idle and redline, the kind of clip, and how the period behaves
   when the loudest harmonic changes. Hearing a drummer without a metronome is the same problem: the
   pattern repeats whether they play quarter notes or eighths, and a tempo hint settles it. That hint is
   `idle_rpm` for most clips, `rpm_hint` or `anchors` when a clip stands alone. Where the track of a moving
   clip is in doubt, a second method drafts the RPM curve for a person to correct: it scores every RPM by the
   lines the engine cycle would put into the spectrum and takes the best path through the clip. The draft is
   a dashed line in the report and a file, `work/<clip>.guide.yaml`; no loop is built from it.
2. **Loop building** (`carsynth/loops.py`). Each recording is re-read on a crank-angle grid instead of a
   time grid, which is the audio version of re-timing film so that a wheel turns at constant speed: the
   pitch becomes exactly the target RPM. Stretches near the target are lined up on the engine cycle and
   joined at the same point of the cycle, as a tape edit made on the beat. Steady material is kept in
   long runs; from sweeps and blips the builder rotates through the closest single cycles so no one
   cycle repeats audibly. Where parts of different tone meet in one loop, most of the slow swell between
   them is taken out in four bands, by filters that wrap round with the loop.
3. **Microphone positions** (`carsynth/position.py`). A position without material across the range is
   derived from another one by matching its long-term spectrum where both exist, a tone control learnt
   from the pair. It is an approximation and always graded B.
4. **Levels, phase, grading** (`carsynth/pipeline.py`, `carsynth/quality.py`). Level jumps between
   neighbouring loops are smoothed, loops are rotated to a common cycle phase, and every loop is
   measured for seam, pitch and source coverage.

## How well it works

Measured on simulated engines with exact ground truth, on engines held back from development, and on
one real four-cylinder car with known RPM (`bench/README.md` has the tables and the method).

- **Loops.** Every loop built has the exact length and pitch and no audible seam (worst seam
  1.35, where 1 is the level of the loop itself). With a correct RPM track a loop is
  1.8 dB RMS from the true steady sound of a simulated engine and
  1.8 dB from the real car's own loops; cross-fading the nearest stretch of
  recording, the usual manual method, scores 8.8 dB.
- **RPM tracking, simulated.** 51 of 60 recordings are tracked within 2 % gross error,
  including every idle, hold, limiter and cold start and every in-line engine. The others are quick blips
  and sweeps of boxer, cross-plane V8, odd-firing V6 and V12 engines.
- **RPM tracking, real car.** A warm idle is read right when the stated idle is right, but on this car
  only the stated idle decides between two readings, so the idle is flagged until its RPM is stated with
  `rpm_hint`. A steady clip is right once its RPM is stated
  (29 of 29 with `rpm_hint`); without it
  16 of 29 are read at a whole-number ratio of the truth. Revs and
  sweeps are not reliable unaided (45 % of frames off, 23 % with five
  anchors per clip): the loudest harmonic changes during a rev.
- **Grades.** A wrong RPM track gives a loop that is seamless and exactly in tune with its wrong label, so
  no measurement of the loop can catch it. The tracker's warnings do: on the real car every loop that
  draws on a flagged clip was held at B (0 A / 91 B from an idle and two rev clips per
  microphone with no RPM stated; 9 A / 44 B with a sweep and holds added and the RPM of
  idles and holds stated; the A loops are idles and holds at their own RPM). The price is that loops from flagged clips stay at B until the overlay in the report has
  been looked at and the clip marked `checked`.

- **A guide in place of the tracker's reading.** Where the tracker cannot hold a recording, its anchors
  can serve as the RPM curve (`guide: true`): with the true RPM given every 0.5 s, 0.3 % of the
  frames of simulated revs and sweeps are tracked wrong, against 9.2 % unaided. On real audio the guide has
  to be read off the spectrum, and a guide at a wrong whole ratio is followed like a right one: a guided clip
  stays at grade B until its overlay has been checked.
- **A draft of that guide.** On ten passages of real cars whose curve was read by hand (free revs, a coast, a
  drive-by), 76 % of the frames of the draft lie within 5 % of that curve (44 % and 45 % on two V8 revs), against
  23 % of the tracker's. Four of the ten were used to set the method up and the others were seen before its last
  change, so expect less of a new car; the figures come from one-off scoring, not from `bench/`. It saves much of the reading, not the looking: whole stretches can lie at
  half or twice the RPM or at another ratio, at idle and in the revs of V8s, V12s and odd-firing V6s, in simulation
  also of straight sixes with a split manifold, singles and unevenly firing parallel twins. Where the tracker holds
  an engine it is the more exact of the two, and it alone decides the RPM of the loops. No draft is made where the
  tracker is wrong without a doubt, as on some revs of boxers and cross-plane V8s.

Limits to know about:

- There is no real free-rev recording with independently measured RPM in the benchmark. Moving RPM on real
  audio is tested on material replayed from a loop bank, so expect to place `anchors` on real revs.
- The engine data in `car.yaml` is taken on trust. A wrong cylinder count can put every clip at a wrong
  ratio without a warning. A cold or fast idle labelled `idle` is read near the stated idle, usually at
  half its true RPM, unless it carries an `rpm_hint`; the tracker warns in about
  90 % of such cases on simulated engines, and an idle described as cold or fast in its
  file name or notes is held at grade B until it has one.
- A steady tone in the background (fan, mains hum, a second engine) is tracked as an engine.
- Loops are only as good as the material near their RPM. Blips alone give thin `on` loops; holds and a slow
  sweep give the best ones.
- The loop builder trusts the RPM track. A stretch tracked at a whole-number ratio of its true RPM is used
  as if it were right, and only the warnings on the clip say so.
- Derived positions are a tone control learnt from one position pair, not a recording.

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
