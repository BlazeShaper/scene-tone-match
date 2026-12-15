# scene-tone-match

Fog-aware scene tone estimation, safe step-wise tone correction and single-frame art style reading for 3D game frames.

Two tools share one DINOv2 backbone:

- **Tone match:** keeps the colour tone of a scene consistent with a reference frame, one safe step at a time.
- **Style reader:** reads five engine art settings (colour theme, shading, prop design, fog, tone) from one reference frame, so the engine can redraw any other scene in that style.

![style transfer](examples/style_transfer.png)

## Style reader

```
python -m scene_tone_match style reference.png
{"settings": {"theme": "pastel", "shading": "cel", "design": "rounded toy", "fog": "dense", "tone": "neutral"}, ...
 "godot_job": {"theme": 2, "shade": 1, "design": 2, "fog": 2, "grade": 0}}
```

The `godot_job` values plug straight into a job of the included Godot world, which then redraws the scene with those settings. The settings change colour grading, lighting style, outlines and the prop geometry itself (wonky handmade props, rounded toy props).

![settings](examples/style_settings.png)

One reference frame, applied to six worlds:

![one reference](examples/style_one_reference_neon.png)

### Results on unseen worlds

Every test below used worlds that were never used for training or selection, new cameras and random settings and palettes, and ran once. Chance level: 29 % mean, 0.2 % all five.

The shipped reader (0.3) was trained on 2040 frames from 13 worlds. Test on two new worlds, desert ruins and sewer (160 frames):

| Setting | 0.2 reader (8 training worlds) | **0.3 reader (13 training worlds)** |
|---|---:|---:|
| Colour theme (5) | 93.8 % | **97.5 %** |
| Shading (3) | 93.8 % | **95.6 %** |
| Prop design (3) | 99.4 % | **100 %** |
| Fog (3) | 88.1 % | **93.1 %** |
| Tone (3) | 88.7 % | **86.3 %** |
| Mean | 92.8 % | **94.5 %** |
| All five correct on one frame | 67.5 % | **75.6 %** |

Per world, all five correct: desert ruins 76.3 %, sewer 75.0 %. Both readers were scored on the same frames.

On a later test with two more new worlds, factory and swamp (160 frames), the 0.3 reader got 93.1 % mean and 70.6 % all five. Earlier results of the 0.2 reader on harbor, snow pass and mine are in [RESULTS.md](RESULTS.md).

Known limits:
- Tone is the weakest setting. Most errors are in the sunset theme, where the warm theme clips the red channel and the tone mixes with the palette. A colour-ratio feature helps (tone 91.9 % against 90.6 % on factory and swamp), but it is a research result and not in the shipped reader yet.
- Prop design is only readable when the world has props it can change. The rounded toy design turns boxes smaller than 6 m into spheres. In the factory world most shapes are long beams, tall columns and tanks that are already round, so classic and rounded toy look almost the same (22 of 26 rounded frames were read as classic).
- Dark scenes are harder. In cross validation the mine world has the lowest all-five score (46 %).
- The settings are the ones this engine exposes. The reader does not invent new styles; it picks the closest of 405 combinations.

How it works: DINOv2 token mean and spread from three layers, DINOv2 means inside the predicted ground, prop and structure regions, colour, edge and fog-band statistics, and the tone estimate, plus DINOv2 statistics of an exposure-normalised copy of the frame and edge features (orientation histograms, structure-tensor coherence at two scales, gradient histograms). A ridge classifier reads the colour theme first; the other four settings combine a global ridge with a ridge trained only on frames of that theme. The frame and its mirror image are both scored.

## Tone match

Given a reference frame and the current frame of a scene, the model estimates whether the current frame should become warmer, cooler or stay as it is, and proposes at most two single-level steps. Each step is re-rendered and kept only if it moves the frame closer to the reference and leaves lights and geometry untouched.

![reference vs current](examples/reference_vs_current.png)

```
python -m scene_tone_match recommend examples/snowpass_reference_warm.png examples/snowpass_current_cold.png
{"reference": 1.096, "current": -0.614, "difference": 1.709, "step": 1, "action": "one step warmer"}
```

### Results on unseen worlds

The final evaluation uses three procedurally built Godot worlds (harbor, snow pass, mine) that were never used for training or model selection. The test ran once after all models and settings were locked.

| Task | Previous version | This version |
|---|---:|---:|
| Tone correction, reference from the same world (270 cases) | 85.9 % | **98.2 %** |
| Wrong-direction steps | 0 | **0** |
| Light or geometry changes | 0 | **0** |
| Depth band accuracy (near / mid / far) | 73.1 % | **86.7 %** |
| Depth band mean IoU | 0.571 | **0.754** |
| Surface class mean IoU (ground / prop / structure) | **0.786** | 0.752 |

Per world tone correction: harbor 90/90, snow pass 88/90, mine 87/90.

Known limits:
- A reference from a **different** world is not reliable yet (76.7 %, 5 wrong-direction steps out of 270). The materials of an unknown world and the tone cannot be separated from one frame. Ask for a reference from the same world: a concept frame, another camera angle, or a screenshot of another moment.
- Surface class IoU dropped in the mine world. Its rock walls are labelled "structure" while similar round rocks in the training forest are labelled "prop". The head follows appearance, so a function-based labelling across worlds is needed.
- All worlds come from one synthetic engine. Transfer to real game footage has not been measured.

The full history of the experiments, including the failed ones, is in [RESULTS.md](RESULTS.md).

### How it works

1. **Features:** DINOv2-small patch features (layers 5, 9 and 12) on a 30 x 48 grid, plus simple colour and position statistics for each tile.
2. **Depth and class head:** A small convolutional head with 3 x 3 context blocks predicts the surface class and depth band of every tile. It was trained on eight worlds with random palettes and per-material colour jitter.
3. **Tone features:** Global log colour ratios, plus colour ratios inside the near, mid and far bands. Distant tiles carry the fog colour, which depends on the tone but not on the material palette. This is what makes the estimate transfer between scenes.
4. **Tone regressor:** Ridge regression maps the features to a tone value: about -1 for cold blue, 0 for neutral and +1 for warm amber.
5. **Controller:** If |reference - current| < 0.55, it keeps the frame. Otherwise it takes one level step towards the reference, with at most two steps. A step is reverted unless the distance shrinks and the preservation check passes.

## Install

```
pip install -r requirements.txt
```

The DINOv2-small weights (`facebook/dinov2-small`, Apache 2.0) are downloaded from the Hugging Face Hub on first use. To use a local copy, pass `--dino PATH`. A CUDA GPU is optional; one frame takes well under a second on an RTX 4050 laptop GPU.

## Usage

```python
from scene_tone_match import SceneToneMatch

m = SceneToneMatch()
m.tone("frame.png")                          # about -1 cold, 0 neutral, +1 warm
m.recommend("reference.png", "current.png")  # one-shot advice
seg = m.segment("frame.png")                 # seg["classes"], seg["depth"] on a 30 x 48 grid

from scene_tone_match import StyleReader
r = StyleReader(base=m)                      # reuses the loaded backbone
r.read("reference.png")                      # settings, levels and margins

# closed loop: render(level) returns the same camera at a tone level (0 cold, 1 neutral, 2 warm)
m.correct("reference.png", render=my_render, start=1, preserved=my_check)
```

Command line:

```
python -m scene_tone_match tone FRAME
python -m scene_tone_match recommend REFERENCE CURRENT
python -m scene_tone_match segment FRAME --out masks.png
python -m scene_tone_match style REFERENCE
```

Frames are resized to 960 x 600. Use 16:10 captures for the best match with training.

![masks](examples/snowpass_masks.png)

Left: ground, prop and structure. Right: near, mid and far.

## Repository layout

| Path | Content |
|---|---|
| `scene_tone_match/` | Inference package and command line |
| `weights/` | Trained head (safetensors), input normalisation, tone regressor, style reader, settings |
| `godot_world/` | Godot 4.6 project that generates the 17 synthetic worlds, masks, tone variants and art styles |
| `research/` | Original experiment scripts (see [research/README.md](research/README.md)) |
| `results/` | Locked test results of each stage as JSON |
| `examples/` | Sample frames from the unseen test worlds |

## Evaluation protocol

- Train, select and test worlds were kept apart. Test worlds were seen only once, in a smoke render from a pose that is not part of the test.
- Settings were chosen with leave-one-world-out cross validation. The selection rule was: zero wrong-direction steps first, then accuracy, then the most conservative threshold.
- Before each test, model files and settings were hashed into a lock file. Predictions were hashed before the answer key was read.
- Acceptance criteria were written before testing and were not changed afterwards. Results that failed their criterion are reported as failed.

## License

Code and trained weights: MIT. DINOv2 weights are not redistributed here; they are under Apache 2.0 from their authors.
