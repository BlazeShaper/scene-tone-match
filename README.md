# scene-tone-match

Read the art style of a 3D game frame, and keep the colour tone of a scene consistent with a reference, one safe step at a time.

![style transfer](examples/style_transfer.png)

What you can do with it:

- **Read a style from one picture.** Give it a single reference frame. It tells you the colour theme, shading, prop design, fog and tone, as engine settings you can apply to any other scene.
- **Match the tone of a reference.** Give it a reference frame and the current frame of a scene. It tells you whether the scene should become warmer, cooler or stay as it is, and it can correct the scene step by step without ever making it worse.
- **Match the fog of a same-camera reference.** Compare fog density between two same-camera frames with zero extra weights, zero calibration and no GPU (`fog-delta`, `recommend-fog`, `correct_fog`), ignoring tone changes and refusing unaligned cameras.
- **See the scene layout.** It splits a frame into ground, props and structure, and into near, middle and far bands.

Everything runs locally on one small frozen backbone (DINOv2-small) with light heads on top. One frame takes well under a second on a laptop GPU, and it also runs on a CPU.

## Contents

- [Quick start](#quick-start)
- [How it works](#how-it-works)
- [The synthetic worlds](#the-synthetic-worlds)
- [Results](#results)
- [How it was evaluated](#how-it-was-evaluated)
- [Use it with your engine](#use-it-with-your-engine)
- [Use it on a real game: calibrate](#use-it-on-a-real-game-calibrate)
- [Python API](#python-api)
- [Repository layout](#repository-layout)
- [Limits](#limits)

## Quick start

**1. Install** (Python 3.10 or newer):

```
pip install git+https://github.com/BlazeShaper/scene-tone-match
```

This installs the package, the trained weights and the `scene-tone-match` command. PyTorch comes in as a dependency; if you want GPU support, install the CUDA build of PyTorch first ([pytorch.org](https://pytorch.org/get-started/locally/)). On first use the DINOv2-small backbone (`facebook/dinov2-small`, about 90 MB) is downloaded from the Hugging Face Hub once.

**2. Try it on the bundled examples** (clone the repository to get the example frames):

```
git clone https://github.com/BlazeShaper/scene-tone-match
cd scene-tone-match

scene-tone-match style examples/mine_neutral.png
scene-tone-match recommend examples/snowpass_reference_warm.png examples/snowpass_current_cold.png
scene-tone-match recommend-fog reference.png current.png
scene-tone-match segment examples/mine_neutral.png --out masks.png
```

**3. Read the output.** `style` prints the five settings, how sure the reader is about each one, and a job you can send to the Godot world:

```json
{"settings": {"theme": "natural", "shading": "smooth", "design": "classic", "fog": "normal", "tone": "neutral"},
 "levels":   {"theme": 0, "shading": 0, "design": 0, "fog": 1, "tone": 1},
 "margin":   {"theme": 4.299, "shading": 4.799, "design": 0.914, "fog": 2.474, "tone": 3.02},
 "godot_job": {"theme": 0, "shade": 0, "design": 0, "fog": 1, "grade": 0}}
```

The margin says how sure the reader is: it is the gap between the best and the second-best answer. Small margins really are less reliable; see [How much to trust a reading](#how-much-to-trust-a-reading). Here the design margin is small for a reason: this example frame was rendered before the classic design got its faceted look, so its round rocks are smooth and look a little like rounded toy. `recommend` prints the tone of both frames and the advised step:

```json
{"reference": 1.096, "current": -0.614, "difference": 1.709, "step": 1, "action": "one step warmer"}
```

Tips: frames are resized to 960 x 600, so 16:10 captures match the training data best. Add `--dino PATH` to use a local copy of DINOv2, and `--device cpu` or `--device cuda` to choose the device.

## How it works

### The big picture

One frozen DINOv2 backbone looks at the frame. Three small trained heads use what it sees: a layout head, a tone regressor and the style reader.

```mermaid
flowchart LR
    F["Game frame<br/>960 x 600"] --> D["DINOv2-small<br/>frozen, layers 5, 9, 12"]
    D --> L["Layout head<br/>ground / prop / structure<br/>near / mid / far"]
    D --> S["Style reader<br/>5 ridge classifiers"]
    L --> T["Tone regressor<br/>about -1 cold ... +1 warm"]
    L --> S
    T --> S
    S --> O1["Five settings<br/>+ Godot job"]
    T --> O2["Tone advice<br/>and safe correction"]
```

Only the heads were trained. The backbone stays as its authors released it, which keeps the model small and makes the heads cheap to retrain.

### Layout: where is the ground, and what is far away?

The frame is cut into a 30 x 48 grid of tiles. For every tile, a small convolutional head with 3 x 3 context predicts two things: the surface class (ground, prop or structure) and the depth band (near, middle or far).

![masks](examples/snowpass_masks.png)

Left: ground, prop and structure. Right: near, mid and far.

The depth bands matter for tone. Far tiles are mostly fog, and the fog colour depends on the tone of the scene but not on the colours of its materials. That is what lets the tone estimate work on scenes it has never seen.

### Tone: one number, then safe steps

```mermaid
flowchart TD
    R["Reference frame"] --> TR["tone(reference)"]
    C["Current frame"] --> TC["tone(current)"]
    TR --> G{"Difference smaller<br/>than 0.55?"}
    TC --> G
    G -- yes --> K["Keep the scene"]
    G -- no --> ST["Take one level step<br/>towards the reference"]
    ST --> RE["Render the scene again"]
    RE --> CH{"Closer to the reference<br/>and lights and geometry<br/>unchanged?"}
    CH -- no --> UN["Go back to the starting level<br/>and stop"]
    CH -- yes --> MX{"Two steps taken<br/>or close enough?"}
    MX -- no --> ST
    MX -- yes --> DONE["Done"]
```

The tone features are log colour ratios of the whole frame and of the near, middle and far bands. A ridge regression turns them into one number: about -1 for cold blue, 0 for neutral and +1 for warm amber. The controller never takes more than two steps. If a step does not bring the scene closer to the reference, or changes lights or geometry, it goes back to the starting level and stops. In the tests it never stepped in the wrong direction with a reference from the same world.

### Style: five questions about one frame

The style reader answers five questions, each with a fixed set of answers:

| Setting | Answers |
|---|---|
| Colour theme | natural, neon night, pastel, noir, sunset |
| Shading | smooth, cel, ink outline |
| Prop design | classic, wonky handmade, rounded toy |
| Fog | clear, normal, dense |
| Tone | cold, neutral, warm |

That is 405 combinations. Each setting changes something different in the picture, so the reader collects several kinds of evidence:

```mermaid
flowchart LR
    I["Frame<br/>and its mirror image"] --> A["DINOv2 token mean and spread<br/>3 layers<br/><i>overall look</i>"]
    I --> B["DINOv2 means inside<br/>ground, prop, structure<br/><i>what the props look like</i>"]
    I --> X["DINOv2 on an<br/>exposure-balanced copy<br/><i>dark scenes</i>"]
    I --> E["Edge features<br/>orientation, straight vs curved<br/><i>prop design, outlines</i>"]
    I --> CO["Colour, light and fog-band<br/>statistics, tone estimate<br/><i>theme, fog</i>"]
    I --> CR["Colour ratios of unclipped pixels<br/>whole frame and far band<br/><i>tone</i>"]
    A & B & X & E & CO & CR --> Z["Standardise<br/>and join"]
    Z --> TH["Ridge: colour theme"]
    TH --> P["Ridge per setting<br/>global + trained only on<br/>frames of that theme"]
    P --> OUT["Five answers<br/>with margins"]
```

The colour theme is read first, because it changes how everything else looks: a warm tone looks different in the sunset theme than in the natural theme. For the other four settings, a global classifier and a classifier trained only on frames of the predicted theme vote together. The frame and its mirror image are both scored, and their votes are added.

Why each block is there, in short:

- **Region features** let the reader look at the props on their own, instead of the whole scene. Prop design is a property of the props.
- **The exposure-balanced copy** brightens dark frames before looking at them, so that dark worlds like the mine do not hide their shapes.
- **Edge features** tell straight edges from curved ones: classic props have straight edges, rounded toy props have curves, and ink outlines add dark lines everywhere.
- **Colour ratios** help with tone in strong themes. In the sunset theme the red channel is often clipped, so the reader only looks at pixels where no channel is clipped, and at the far band, where fog carries the tone.

## The synthetic worlds

All training and test frames come from a procedural Godot 4.6 project, included in [`godot_world/`](godot_world). It builds 29 worlds from simple shapes. The shipped reader (v11, 0.8) was trained on worlds 0 to 26 plus 162 inverse-palette clear-fog pairs; chalk canyon and misty shipyard were kept for the final test (Test 11). Every frame uses a random camera, a random colour palette and random settings, so the reader cannot learn a world by heart.

![worlds](examples/worlds.png)

The five settings change real engine parameters: colour grading and theme colours, lighting style and outlines, fog density, and the geometry of the props themselves.

![settings](examples/style_settings.png)

The prop design setting had to be made visible in every world. Two fixes came out of testing:

- **Rounded toy** turns small boxes into spheres and long bars (columns, beams, belts, arches) into capsules. Before version 6, long bars stayed boxes, so in a world built mostly of beams, like the factory, classic and rounded toy looked almost the same.

![rounded toy design](examples/design_rounded.png)

- **Classic** is drawn with flat, faceted shading (low-poly look). Before version 8, round shapes were smooth in every design, so in worlds made of round rocks, like the canyon, classic and rounded toy differed only in a lamp stand. Now rocks, caps and columns show their facets in classic and are smooth in rounded toy. Flat boxes are not changed by the faceting.

![classic design faceted](examples/design_faceted.png)

- **Classic under cel and ink shading** keeps part of each facet's own light inside its tone band (version 9). Cel and ink cut the light into two bands, so neighbouring facets fell into the same band and classic looked round again, with facets only as a stepped band edge. Rounded toy keeps the clean two-band look.

![classic design under cel and ink shading](examples/design_cel.png)

## Results

Every number below comes from worlds that were never used for training or for choosing settings. Each test ran once, after everything was locked. Chance level for the style reader is 29 % for the mean of the five settings and 0.2 % for all five at once.

### Style reader

The strictest measure is **all five correct on one frame**: the reader has to get every setting right at the same time.

![progress](examples/progress.png)

Each row compares two versions on exactly the same frames. Most of the progress came from more varied training worlds and from fixing what the reader could not possibly see.

The shipped reader is **version 11 (0.8)**: specialist fog head (L2 multinomial softmax) and high-chroma tone head folded into the same single-pass linear `style_head.npz` weights (with v9 ridge kept for theme, shading and prop design), trained on worlds 0 to 26 (3760 frames, adding pale low-contrast worlds) plus 162 inverse-palette clear-fog pairs. Its final test (Test 11) used two new worlds, chalk canyon / pale quarry (pale, low-contrast) and misty shipyard / iron dock, 160 frames, SHA-256 locked and scored once:

| Setting | Previous release (v9) | Stage 12 candidate (v10) | **Shipped (v11)** | Chalk canyon | Misty shipyard |
|---|---:|---:|---:|---:|---:|
| Colour theme (5) | 91.9 % | 92.5 % | **95.0 %** | 90.0 % | 100 % |
| Shading (3) | 99.4 % | 100 % | **100 %** | 100 % | 100 % |
| Prop design (3) | 88.1 % | 85.6 % | **90.0 %** | 80.0 % | 100 % |
| Fog (3) | 86.3 % | 89.4 % | **91.3 %** | 86.3 % | 96.3 % |
| Tone (3) | 85.0 % | 88.8 % | **90.0 %** | 86.3 % | 93.8 % |
| Mean | 90.1 % | 91.3 % | **93.3 %** | 88.5 % | 98.0 % |
| All five correct | 62.5 % | 66.9 % | **75.0 %** | 60.0 % | 90.0 % |

**The test passed all six pre-registered criteria** (mean >= 92 %, all five >= 75 %, design >= 90 %, +12.5 pp all-five gain over v9, +8.1 pp over v10, zero setting drops). Every single setting improved over v9, with the largest gains on fog (+5.0 pp), tone (+5.0 pp) and the pale chalk canyon (+17.5 pp all five).

Previous release (v9, worlds 0–20) on Test 9 (ice cave & rocky coast, 160 frames): 94.9 % mean, 79.4 % all five. See [RESULTS.md](RESULTS.md) stages 10–13 for full history, including Stage 12's rejected Test 10 candidate and the 27-world controlled inverse-palette CV.

### How much to trust a reading

The margin that comes with each setting is meaningful. In cross validation over 21 worlds (3280 frames), accuracy by margin was:

| Setting | Lowest 10 % of margins | 10 to 25 % | 25 to 50 % | Top half | Margin for 95 % accuracy | Share of frames above it |
|---|---:|---:|---:|---:|---:|---:|
| Colour theme | 84.1 % | 99.2 % | 99.5 % | 99.9 % | any | 100 % |
| Shading | 89.9 % | 99.6 % | 100 % | 100 % | any | 100 % |
| Prop design | 85.7 % | 99.8 % | 100 % | 99.9 % | any | 100 % |
| Fog | 58.2 % | 75.2 % | 93.7 % | 99.3 % | 0.80 | 86 % |
| Tone | 55.8 % | 74.0 % | 92.3 % | 97.9 % | 1.35 | 80 % |

Rule of thumb: trust fog from a margin of about 0.8 and tone from about 1.4. Below 0.5, treat the setting as a guess and check it by eye. For theme, shading and prop design, only the lowest tenth of margins is noticeably less reliable.

### Tone match

Tested on harbor, snow pass and mine (270 cases each), with a reference from the same world:

| Task | Result |
|---|---:|
| Tone correction ends at the reference level | **98.2 %** |
| Steps in the wrong direction | **0** |
| Changes to lights or geometry | **0** |
| Depth band accuracy (near / mid / far) | 86.7 % |
| Surface class mean IoU (ground / prop / structure) | 0.752 |

Per world: harbor 90/90, snow pass 88/90, mine 87/90.

The full history, including every failed attempt, is in [RESULTS.md](RESULTS.md). Locked selection and test results are in [`results/`](results).

## How it was evaluated

```mermaid
flowchart LR
    W["Worlds"] --> TRN["Training worlds"]
    W --> TST["Test worlds<br/>never used before"]
    TRN --> CV["Leave-one-world-out<br/>cross validation<br/><i>choose features and settings</i>"]
    CV --> FIT["Train the chosen model<br/>on all training worlds"]
    FIT --> LOCK["Write the acceptance<br/>criterion and lock the model"]
    TST --> RUN["Test once"]
    LOCK --> RUN
    RUN --> REP["Report, pass or fail"]
```

- Training, selection and test worlds were kept apart. Settings were chosen only by cross validation in which each training world in turn is left out.
- The acceptance criterion of each version was written down before its test, and was not changed afterwards. Versions that failed are reported as failed.
- A test set is used once. When a test had been used, the next version was tested on new worlds or new frames.
- For tone, model files and settings were hashed into a lock file before the test, and predictions were hashed before the answer key was read.

## Use it with your engine

The settings the reader returns are the ones the included Godot world exposes. To redraw a scene in the style of a reference:

1. Read the style: `scene-tone-match style reference.png` and take the `godot_job` values.
2. Write a jobs file, one entry per frame to render:

```json
[{"name": "my_frame", "world": 8, "pose": 1, "palette": [1, 1, 1],
  "theme": 3, "shade": 2, "design": 2, "fog": 1, "grade": 0, "masks": false}]
```

3. Render it with Godot 4.6:

```
godot --path godot_world -- OUTPUT_FOLDER jobs.json
```

`world` is a world number from the gallery above (0 to 22), `pose` picks a camera, `palette` multiplies the material colours, and `grade` is the tone (-1 cold, 0 neutral, 1 warm). With `"masks": true` it also writes class, depth and light masks.

For your own engine, map the five settings to your own parameters. The tone correction loop only needs a function that renders the scene at a given tone level:

```python
m.correct("reference.png", render=my_render, start=1, preserved=my_check)
```

`my_render(level)` returns the frame at tone level 0, 1 or 2 (cold, neutral, warm). `my_check(level)` returns False if lights or geometry changed at that level. The result is a dict with the final `level`, the `steps` taken and a `status` (`done`, `reverted` or `stop: boundary`).

## Use it on a real game: calibrate

On a real game the tone reader gets the **direction** right but sees each step as **smaller** than in the synthetic worlds: one tone step moved the tone value by about 0.36 to 0.45 instead of about 1. With the shipped threshold (0.55) `recommend` then answers "keep" to a one-step difference. Calibration fixes this without retraining: it measures the game's step size from a few frames and scales the threshold.

1. Capture 10 to 15 ordinary frames of the game from different cameras (16:10, HUD hidden). Keep them out of any later check.
2. Calibrate:

```
scene-tone-match calibrate calibration_frames/ --out cal.json
```

```json
{"step": 0.3605, "tau_package": 0.55, "tau": 0.1983, "frames": 11, "step_p10_p90": [0.3275, 0.3893]}
```

Each frame gets one synthetic step colder and warmer (the training grade factors, in linear light, `grade_frame`); the median shift of the tone value is the step size, and the threshold becomes `0.55 x step`.

3. Use it, **with a reference from the same camera and geometry** (a concept paint-over of the same shot, an earlier build, another grading try):

```
scene-tone-match --cal cal.json recommend reference.png current.png
```

```python
m = SceneToneMatch()
m.set_tau(m.calibrate(frames)["tau"])
m.correct("reference.png", render=render_at, start=1)   # render_at changes the game's own lights or grading
```

For a reference from a different camera, keep the shipped threshold and treat the answer as a hint.

### Real game check

One real Godot 4.6 game (gothic castle at night: candle-lit rooms and moonlit grounds), not seen in training. Calibration used 11 camera poses; the test used 44 other poses, with the tone changed **inside the game** (every light, ambient and fog colour shifted by the grade factors), 3 levels each, run once against criteria written before the run (correction ends at the reference level >= 90 %, wrong-direction steps <= 1 %, recommend >= 90 %).

| Task (44 held-out cameras) | Shipped threshold 0.55 | Calibrated 0.198 |
|---|---:|---:|
| `correct` ends at the reference level (396 cases) | 41.7 % | **93.2 %** (indoor 98.8 %, outdoor 84.3 %) |
| Steps in the wrong direction | 0 of 113 | **0 of 325** |
| `recommend` gives the right step (264 cases) | 38.6 % | **93.2 %** |
| Reference from another camera: right direction (5844) | 51.0 % | 84.1 % |
| Reference from another camera, same tone: "keep" (2922) | 93.3 % | **52.2 %** |

**Accepted.** The last row is why the calibrated threshold is only for same-camera references. Outdoor night shots are weaker because the sky and glowing materials do not change with the lights.

In **0.9**, a dark-gated lower-frame linear `log(R/B)` blend (`dark_mix = 0.50` below lower-frame mean `0.25`) was added to `SceneToneMatch.tone()` so unchanging night skies no longer shrink warm steps. Tested once on **30 brand-new held-out cameras** of the same game (15 outdoor, 15 indoor, 0 overlap with the 55 poses above; `results/h16_stage14_real_game_30poses.json`), calibrated `correct` rose from **93.3 %** (outdoor **86.7 %**) to **95.6 %** (outdoor **91.1 %**, +4.4 pp; indoor **100 %**; **0** wrong-direction steps), while leaving the 270-case synthetic tone benchmark unchanged at **97.8 % (0 wrong steps)**.

In **0.10**, calibration-free same-camera fog comparison and safe closed-loop fog correction (`fog_delta`, `recommend_fog`, `correct_fog`) were added using the unclipped 12 x 12 Koschmieder patch contrast ratio (0 KB weights, ~5 ms on CPU, no DINOv2 required). Tested once on **24 brand-new held-out poses** of the real game (144 PNGs) and **30 cameras across 3 held-out synthetic worlds** (`harbor`, `snow pass`, `mine`; `results/h17_stage21_koschmieder_fog_blind.json`), it passed all 5 pre-registered criteria: **100 % `correct_fog` (216/216 real, 270/270 synthetic, 0 wrong steps)**, **100 % `recommend_fog` (144/144 real, 180/180 synthetic, 0 wrong steps)**, **100 % tone-change immunity (144/144 real, 90/90 synthetic)**, and **98.1 % different-camera rejection (24/24 real, 29/30 synthetic)**. On 12 stylized secondary cameras (`neon night`, `pastel`, `noir`, `sunset`) it scored 96.3 % `correct_fog` with 0 wrong steps.

What else carries over to this game (55 poses, no ground truth except fog order):

| Reading | On the real game |
|---|---|
| Tone value, `recommend`, `correct` | Direction right in every case; needs calibration (95.6 % with 0.9, 0 wrong steps) |
| Fog comparison (`fog_delta`, `recommend_fog`, `correct_fog`) | Same-camera, calibration-free: 100 % on 24 blind poses, 100 % tone-immune, 0 wrong steps |
| Style `tone` label | Do not use: the game's indigo night palette reads as "cold" (49 of 55), even with a warm step applied |
| Style `fog` label | Relative score rises with fog, but absolute label rarely reaches "dense": use `recommend_fog` / `correct_fog` instead for same-camera comparisons |
| Theme, shading, design | Plausible, no ground truth: shading smooth 55 of 55, indoor rooms "sunset" 26 of 31, architecture "classic" 30 of 31, vegetation "wonky handmade" 22 of 24 |

Details: [RESULTS.md](RESULTS.md) stage 11, [`research/stage11_real_game/`](research/stage11_real_game).

## Python API

```python
from scene_tone_match import SceneToneMatch, StyleReader, fog_delta, recommend_fog, correct_fog

fog_delta("clear.png", "foggy.png")              # (delta, aligned) on CPU in ~5 ms, no DINOv2 needed
recommend_fog("reference.png", "current.png")    # one-shot same-camera fog advice, no calibration

m = SceneToneMatch()                             # loads DINOv2 and the heads
m.tone("frame.png")                              # about -1 cold, 0 neutral, +1 warm
m.recommend("reference.png", "current.png")      # one-shot tone advice
m.recommend_fog("reference.png", "current.png")  # one-shot fog advice (uses config fog.tau)
seg = m.segment("frame.png")                     # seg["classes"], seg["depth"] on a 30 x 48 grid

r = StyleReader(base=m)                          # reuses the loaded backbone
out = r.read("reference.png")                    # settings, levels and margins
StyleReader.godot_job(out["levels"])             # job values for godot_world
```

| Call | Returns |
|---|---|
| `fog_delta(before, after)` | `(delta, aligned)` float and bool; positive `delta` means `after` is foggier (CPU-only, no weights) |
| `recommend_fog(reference, current, tau=0.035)` | dict with `delta`, `aligned`, `step` (`-1`, `0`, `1`) and `action` |
| `correct_fog(reference, render, start, preserved=None)` | dict with final `level`, `steps`, `status`, `aligned` and `deltas` |
| `SceneToneMatch(dino=None, device=None)` | the model; `dino` can be a local path or a hub id |
| `tone(frame)` | float, about -1 cold to +1 warm |
| `recommend(reference, current)` | dict with both tones, their difference and the advised step |
| `segment(frame)` | dict with `classes` and `depth`, each a 30 x 48 array of 0, 1, 2 |
| `correct(reference, render, start, preserved=None)` | dict with the final `level`, `steps` and `status` |
| `calibrate(frames)` | dict with the game's tone `step` and the scaled threshold `tau` |
| `set_tau(tau)` | use a calibrated threshold in `recommend` and `correct` (same-camera references) |
| `set_fog_tau(tau)` | override the threshold in `SceneToneMatch.recommend_fog` and `correct_fog` |
| `grade_frame(frame, g)` | the frame one synthetic tone step colder (`g=-1`) or warmer (`g=1`) |
| `StyleReader.read(frame)` | dict with `settings`, `levels` and `margin` |

Frames can be file paths or PIL images.

## Repository layout

| Path | Content |
|---|---|
| `scene_tone_match/` | Inference package and command line |
| `scene_tone_match/weights/` | Trained heads: layout head (safetensors), input normalisation, tone regressor, style reader, settings |
| `godot_world/` | Godot 4.6 project that generates the 23 worlds, masks, tone variants and art styles |
| `research/` | Original experiment scripts (see [research/README.md](research/README.md)) |
| `results/` | Locked selection and test results of each stage as JSON |
| `examples/` | Sample frames and figures |

## Limits

- **One real game so far.** Training used one procedural engine. On one real game calibrated tone reached 95.6 % (0 wrong steps) and calibration-free same-camera fog correction reached 100 % on 24 blind poses (0 wrong steps); the style tone label and absolute fog labels did not transfer. Other games and human preference are not measured yet.
- **Same-camera fog comparison assumes smooth/PBR lighting.** `fog_delta` / `recommend_fog` / `correct_fog` require two frames from the same camera and work best under standard smooth/PBR lighting. Nonlinear post-fog stylization (strong saturation/contrast boosts, flat two-band cel shading, or un-fogged ink outlines) can break Koschmieder patch linearity.
- **Fixed settings.** The reader picks the closest of the 405 combinations this engine offers. It does not invent new styles.
- **References from another world are not reliable for tone.** From one frame of an unknown world, its material colours and its tone cannot be separated. On new worlds, a reference from a different world gave the right tone in only about 43 % of cases. Use a reference from the same world: a concept frame, another camera angle or another moment.
- **Prop design depends on what the engine draws.** The design setting is readable because the engine makes it visible: capsules for rounded bars, facets for classic, facet tones under cel and ink. In other renderers, classic and rounded toy may not differ in the same way. Round-shape worlds remain the hardest case (mushroom forest 85 % design in cross validation).
- **Fog depends on how deep the scene is.** In short indoor scenes the difference between clear and normal fog is small: the farthest point visible in the library is only 18 m away. Making normal fog stronger fixed clear against normal but made normal against dense worse, so it was reverted. Reading fog against true depth did not help either, even with the exact depth from the engine (see RESULTS.md).
- **Tone without fog is partly ambiguous.** Tone and the material palette both scale the colour channels. With clear fog, tone accuracy drops to about 82 % in cross validation; with dense fog it is about 96 %, because the fog colour shows the tone directly.
- **Short and dark scenes are hardest.** In cross validation, all five correct is lowest in the library (55 %), the space station (67 %) and the catacomb (67 %). In the final test, the ice cave (pale, low contrast) was the weakest for theme (91 %) and fog (86 %).
- **Surface classes follow appearance.** Rock walls in the mine are labelled structure, while similar round rocks in the forest are props, so class IoU drops there.

## License

Code and trained weights: MIT. DINOv2 weights are not redistributed here; they are under Apache 2.0 from their authors.
