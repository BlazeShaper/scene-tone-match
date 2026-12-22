# scene-tone-match

**v0.22.0** - Fast, local **3D visual QA and technical defect detector** with **$0 API cost**.

Compare build screenshots with approved renders to catch missing props, broken materials, dead lights, and camera drift.
Use the JSON report as a CI gate or a look-dev companion while you work with real 3D assets. Leave artistic judgment to the reviewer.

![closed-loop tone and fog correction](examples/closed_loop_demo.png)

*Left: target reference. Middle: cold, low-fog initial Godot 4.6 render. Right: after 2 JSON-only steps driven solely by `scene-tone-match` (`tone: 0.566 -> 1.350`, fog gap cut by 94 %, zero intermediate image inspection).*

## Why use this?

The first two rows compare a tool-assisted workflow with direct multimodal review, in that order. The last row measures a standalone local scan.

| Workflow | Outcome | Images opened | Total tokens | Runtime |
|---|---|---:|---:|---:|
| **Single-scene look-dev** (1 camera, 2 rounds) | Both matched the reference | 1 vs 4 | +23% with CLI overhead | 17m vs 12m |
| **20-camera build regression scan** (5 hidden bugs) | 20/20 vs 20/20 | 2 vs 40 (**-95%**) | **-44.4%** | 112 s vs 132 s |
| **50-camera local scan** (100 PNGs) | 5/5 bugs, 0 false alarms | 0 | **0 tokens ($0.00)** | **34 s** |

Run `scan` locally across every camera, then open only the flagged frames for human or vision model review.

## What it catches

| Layer | What to check | What to look for in the report |
|---|---|---|
| 1. Lighting and atmosphere | Exposure, contrast, fog, tone, and ACES/Filmic highlight plateaus | `light_health` flags `highlight_compression`. Paired checks suggest a correction. |
| 2. Geometry and scene changes | Missing or moved props, dead lights, camera shifts, and broken frames | `detect_defects` reports the defect type and pixel bounds (`bbox`). |
| 3. Framing and layout | Blocked views, too much sky or floor, flat depth, and redundant cameras | `audit --concept` flags `concept_layout_mismatch` and points to the weakest regions. |
| 4. Materials and textures | `missing_magenta` on thin props, UV checkerboards, clay surfaces, and repeated textures | `texture_audit` classifies defects. `tiling_audit` estimates the repeat period in pixels. |
| 5. Optics, color, and continuity | Blur, noise, fireflies, banding, tilt, color casts, and exposure jumps | The cinematography `profile` includes left/right balance (`lr_balance`). `multi_cam_consistency` checks highlights (`p90_ev`) alongside median exposure. |
| MCP server | `scene-tone-match-mcp` exposes 8 CPU tools over stdio | Compact JSON with prioritized actions and no extra server dependencies. |
| Style and masks | `StyleReader` estimates theme, shading, design, fog, and tone | `segment` maps surface classes and depth bands. |

## Quick start (30 seconds)

Install with Python 3.10+ and run a paired check with your own screenshots.

```bash
pip install git+https://github.com/BlazeShaper/scene-tone-match
scene-tone-match audit current.png --reference reference.png --cpu-only --compact
```

**CPU only.** Use `--cpu-only` with `audit` or `scan` to skip the model download. The individual defect checks below also run on CPU.

**DINOv2.** Full audits, concept matching, composition, camera diversity, style, masks, and single-frame tone download the weights once (about 90 MB).

### Read the report

In this compact audit excerpt, blur takes priority. Fix focus and render again before investigating the suppressed camera, material, and fog warnings.

```json
{
  "schema_version": "1.0",
  "status": "defect",
  "score": 65.0,
  "actions": [{
    "priority": 1, "layer": "optics", "code": "defocus_blur",
    "instruction": "Sharpen camera focus or disable excessive full-frame DoF / blur (sharpness_ratio=0.071 < 0.25).",
    "params": ["camera.dof_blur", "camera.focus_distance", "post_process.blur"],
    "suppressed_fallout": ["defect:camera_shift", "texture:untextured_clay", "fog"]
  }],
  "profile": {
    "lighting_key": "balanced", "key_to_fill_ev": 3.48,
    "subject_separation": 34.3, "lr_balance": 98.7
  }
}
```

### Check a build

`scan` pairs files by name. In CI, check `total` against your expected camera count and use `flagged` to decide whether to stop the build.
Use `consistency` to compare cameras within a single build.

```bash
scene-tone-match scan references/ build/ --cpu-only --compact
scene-tone-match consistency build/ --compact
```

### Investigate a frame

```bash
# CPU checks
scene-tone-match detect-defects reference.png current.png
scene-tone-match texture-audit current.png
scene-tone-match tiling-audit current.png
scene-tone-match optics-audit current.png
scene-tone-match color-audit current.png
scene-tone-match light-health current.png

# Same-camera corrections
scene-tone-match recommend-exposure reference.png current.png
scene-tone-match recommend-contrast reference.png current.png
scene-tone-match recommend-fog reference.png current.png
scene-tone-match recommend-tone reference.png current.png
scene-tone-match recommend-saturation reference.png current.png
scene-tone-match recommend-tint reference.png current.png

# Concept art, framing, and style with DINOv2
scene-tone-match audit current.png --concept concept.png --compact
scene-tone-match visual-match concept.png current.png
scene-tone-match composition current.png
scene-tone-match camera-diversity build/
scene-tone-match style current.png
scene-tone-match segment current.png --out masks.png
```

### Zero-dependency MCP server

Add this stdio configuration to an MCP-compatible agent or IDE. The server needs no additional packages after installation.

```json
{
  "mcpServers": { "scene-tone-match": { "command": "scene-tone-match-mcp" } }
}
```

The 8 CPU tools are `audit_frame`, `scan_folder`, `multi_cam_consistency`, `detect_defects`, `texture_audit`, `tiling_audit`, `optics_audit`, and `color_audit`.

### Run the CPU tests

From a local checkout, install the development dependencies and run the suite. The recorded result for `0.22.0` is **11/11**.

```bash
pip install -e ".[dev]"
pytest -v tests/test_scene_tone_match.py
```

## Visual examples

![style transfer](examples/style_transfer.png)

*Style transfer using the theme, shading, design, fog, and tone settings from `StyleReader`.*

![layout and depth masks](examples/snowpass_masks.png)

*Left shows ground, props, and structures. Right shows near, middle, and far depth bands.*

## Verified results

Across 53 stages, the tests cover **34 third-party Godot 4 worlds**, **1 full PBR game with 240+ poses**, **29 procedural worlds**, and **15 non-Godot cinematography scenes**.
Each row links to the recorded test for that stage. These scores measure different tasks and should be read separately.

| Stage | Locked blind test or verification | Measured result |
|---:|---|---|
| [53](results/h30_stage53_thin_magenta_highlight_concept.json) | Thin magenta posts and ACES plateaus | 9/16 posts and 9/16 plateaus detected, 32/32 clean and neon controls passed the magenta check |
| [52](results/h29_stage52_consistency_tiling_mcp.json) | Organic UV tiling and [continuity retest in 0.22.0](results/h30_stage53_thin_magenta_highlight_concept.json) | 7/7 exact repeat periods. Exposure outliers caught in 8/8 underexposed and 8/8 overexposed sets. 6/8 clean sets passed. |
| [51](results/h28_stage51_dop_profile_and_hardening_blind.json) | Camera motion and cinematography | 16/16 real camera shifts detected, 16/16 complete profiles |
| [49](results/h27_stage49_dop_optics_color_blind.json) | Non-Godot optics | 7/7 defocused frames detected, 21/21 noise, firefly, and banding cases caught |
| [47](results/h26_stage47_microshift_homography_magenta_blind.json) | Small camera rotations | 16/16 small yaw shifts passed as clean, 10/16 missing props detected (10/11 visible) |
| [44](results/h25_stage44_fft_checker_shadow_magenta_blind.json) | UV checkerboards and magenta | 80/80 checkerboards and 16/16 shadowed magenta defects detected, 16/16 neon signs passed |
| [42](results/h24_stage42_geometry_material_camera_blind.json) | Single-prop material defects | 40/40 localized in the game and 60/60 in synthetic masonry scenes |
| [41](results/h23_stage41_pairwise_tone_blind.json) | Pairwise tone correction | 216/216 real-game cases and 270/270 synthetic cases corrected |
| [39](results/h22_stage39_unseen4_third_party_blind.json) | Unseen third-party worlds | 32/32 exposure directions correct, 48/48 unrelated changes triggered no fog correction |
| [36](results/h19_stage36_scene_defects_blind.json) | Real-game scene regressions | 47/48 missing or moved props and 23/24 dead lights detected |
| [34](results/h21_stage34_texture_audit_blind.json) | Material classification | 61/64 real-game frames and 118/120 synthetic frames classified correctly |
| [30](results/h20_stage30_composition_blind.json) | Real-game framing | 57/60 poor views flagged, 20/20 good views passed |
| [24](results/h18_stage24_exposure_contrast_blind.json) | Real-game lighting correction | 216/216 exposure cases and 214/216 contrast cases corrected |
| [21](results/h17_stage21_koschmieder_fog_blind.json) | Fog correction | 216/216 real-game cases and 270/270 synthetic cases corrected |
| [14](results/h16_stage14_real_game_30poses.json) | Calibrated tone on 30 new game poses | 95.6 % success, 0 wrong steps out of 228 |
| [13](results/h15_style_test11.json) | Style on unseen worlds | 93.3 % mean accuracy across 5 settings, 75.0 % exact matches |

See [RESULTS.md](RESULTS.md) for the full history and rejected runs. Of the `h1` through `h30` series, [`results/`](results/) contains JSON records from `h8` through `h30`.

## Python API

Pass file paths or PIL images. Use the same camera for `reference` and `current`. The concept image can come from a different scene.

```python
from pathlib import Path
import scene_tone_match as stm

reference, current = "reference.png", "current.png"
cameras = sorted(Path("build").glob("*.png"))

# CPU checks
report = stm.audit_frame(current, reference=reference, compact=True)
defects = stm.detect_defects(reference, current)
texture = stm.texture_audit(current)
tiling = stm.tiling_audit(current)
optics = stm.optics_audit(current)
color = stm.color_audit(current)
continuity = stm.multi_cam_consistency(cameras, compact=True)
lighting = stm.light_health(current)
advice = [check(reference, current) for check in (
    stm.recommend_exposure, stm.recommend_contrast, stm.recommend_fog,
    stm.recommend_tone, stm.recommend_saturation, stm.recommend_tint,
)]

# Full 5-layer audit with a separate concept reference
model = stm.SceneToneMatch()
full = model.audit(current, reference=reference, concept_reference="concept.png")
framing = model.composition_audit(current)
layout = model.visual_match("concept.png", current)
diversity = model.camera_diversity(cameras)

# Calibrate on 10-15 ordinary game frames held apart from the test shots
calibration = model.calibrate(sorted(Path("calibration").glob("*.png")))
model.set_tau(calibration["tau"])
tone_advice = model.recommend(reference, current)
style = stm.StyleReader(base=model).read(reference)
```

## Honest limits

- **Technical QA detector, not an aesthetic art director.** A clean report says little about modeling craft, realism, or appeal.
- **Same-camera pairs.** Match viewpoint and geometry for regression checks. Use `audit --concept` for looser layout comparisons.
- **Stylized clay.** Intentional monochrome materials and flat shading can trigger `untextured_clay`.
- **Perspective and micro-tiling.** `tiling_audit` can miss small ground patterns foreshortened to about 18 px.
- **Fog linearity.** Strong grading after fog or ink outlines that bypass fog can distort the estimate.
- **Engine coverage.** Tests include Godot 4 and 15 non-Godot scenes. Unity and Unreal remain unmeasured.
- **Single-frame tone.** Uncalibrated `tone()` is unreliable across worlds. Prefer `recommend_tone` when you have a same-camera reference.

## Repository layout

- [`scene_tone_match/`](scene_tone_match/) contains the Python package, CLI, MCP server, and trained weights.
- [`tests/`](tests/) contains the CPU regression suite.
- [`godot_world/`](godot_world/) generates procedural worlds, renders, and masks.
- [`RESULTS.md`](RESULTS.md) and [`results/`](results/) document the experiments and measurements.
- [`research/`](research/) contains training and evaluation scripts.
- [`examples/`](examples/) contains sample frames and visual comparisons.

## License

The code and trained weights use the MIT license. The separately downloaded DINOv2 weights use Apache 2.0.
