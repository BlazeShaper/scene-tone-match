# scene-tone-match

Fog-aware scene tone estimation and safe, step-wise tone correction for 3D game frames.

Given a reference frame and the current frame of a scene, the model estimates whether the current frame should become warmer, cooler or stay as it is, and proposes at most two single-level steps. Each step is re-rendered and kept only if it moves the frame closer to the reference and leaves lights and geometry untouched.

![reference vs current](examples/reference_vs_current.png)

```
python -m scene_tone_match recommend examples/snowpass_reference_warm.png examples/snowpass_current_cold.png
{"reference": 1.096, "current": -0.614, "difference": 1.709, "step": 1, "action": "one step warmer"}
```

## Results on unseen worlds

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

## How it works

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

# closed loop: render(level) returns the same camera at a tone level (0 cold, 1 neutral, 2 warm)
m.correct("reference.png", render=my_render, start=1, preserved=my_check)
```

Command line:

```
python -m scene_tone_match tone FRAME
python -m scene_tone_match recommend REFERENCE CURRENT
python -m scene_tone_match segment FRAME --out masks.png
```

Frames are resized to 960 x 600. Use 16:10 captures for the best match with training.

![masks](examples/snowpass_masks.png)

Left: ground, prop and structure. Right: near, mid and far.

## Repository layout

| Path | Content |
|---|---|
| `scene_tone_match/` | Inference package and command line |
| `weights/` | Trained head (safetensors), input normalisation, tone regressor, settings |
| `godot_world/` | Godot 4.6 project that generates the 11 synthetic worlds, masks and tone variants |
| `research/` | Original experiment scripts (see [research/README.md](research/README.md)) |
| `results/` | Locked test results of each stage as JSON |
| `examples/` | Sample frames from the unseen test worlds |

## Evaluation protocol

- Train, select and test worlds were kept apart. Test worlds were seen only once, in a smoke render from a pose that is not part of the test.
- Settings were chosen with leave-one-world-out cross validation. The selection rule was: zero wrong-direction steps first, then accuracy, then the most conservative threshold.
- Before each test, model files and settings were hashed into a lock file. Predictions were hashed before the answer key was read.
- Acceptance criteria were written before testing and were not changed afterwards. One result in this repository failed its criterion and is reported as failed.

## License

Code and trained weights: MIT. DINOv2 weights are not redistributed here; they are under Apache 2.0 from their authors.
