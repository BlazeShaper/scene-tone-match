# scene-tone-match

Local lighting, exposure, contrast, fog, tone, and art-style verification for 3D game frames.

Check exposure, contrast, fog, and tone regressions across dozens of camera shots at **$0 API cost**, run calibration-free CPU checks in **~5-6 ms with zero weights**, inspect single-frame lighting health, and extract 5 engine-ready style settings from a single reference image.

![closed-loop tone and fog correction](examples/closed_loop_demo.png)
*Left: target reference. Middle: cold, low-fog initial Godot 4.6 render. Right: after 2 JSON-only steps driven solely by `scene-tone-match` (`tone: 0.566 -> 1.350`, fog gap cut by 94 %, zero intermediate image inspection).*

---

## Why use this?

If you build or test 3D scenes in Godot, Unity, or Unreal, lighting and fog drift quietly between builds — and feeding dozens of screenshots to a multimodal model on every check gets slow and expensive.

We ran two real A/B benchmarks comparing a multimodal workflow against `scene-tone-match`:

| Workflow (measured A/B) | Accuracy | Images opened | Total tokens | Runtime | Takeaway |
|---|---:|---:|---:|---:|---|
| **Single-scene look-dev** (1 camera, 2 polish rounds) | Both match ref | 1 vs 4 | +23 % higher with CLI overhead | 17m vs 12m | For 1-off artistic polish, inspect directly with vision. |
| **20-camera build regression scan** (40 PNGs, 5 hidden tone/fog bugs) | **20/20 (100 %)** vs 20/20 | **2 vs 40 (-95 %)** | **-44.4 % total** (-50.3 % cache, -28.6 % output) | **112 s** vs 132 s | **Use `scene-tone-match` for multi-camera QA & triage.** |
| **50-camera local scan** (100 PNGs, standalone script, 0 LLM calls) | **5/5 bugs, 0 false alarms** | **0** | **0 tokens ($0.00)** | **34 s** (`2.4 s` CPU fog + `25 s` GPU tone) | **Drop-in local CI / nightly build gate.** |

**Best hybrid workflow:** scan all game cameras locally with `scene-tone-match` at zero token cost, and only open the few flagged frames for visual inspection or fixing.

---

## Quick start

**1. Install** (Python 3.10+):

```bash
pip install git+https://github.com/BlazeShaper/scene-tone-match
```

> CPU commands (`exposure-delta`, `recommend-exposure`, `contrast-delta`, `recommend-contrast`, `fog-delta`, `recommend-fog`, `light-health`, `scan --cpu-only`, `scan --fog-only`) are **pure NumPy on CPU (~2-6 ms/frame)** and never download a neural network. Tone, layout, and style commands download `facebook/dinov2-small` (~90 MB) once on first run (or pass `--dino LOCAL_PATH`).

**2. Run it in 30 seconds:**

```bash
# Single-frame lighting health check (CPU-only, ~2 ms, no reference needed)
scene-tone-match light-health frame.png

# Compare exposure, contrast, or fog between two same-camera shots (CPU-only, no calibration)
scene-tone-match recommend-exposure reference.png current.png
scene-tone-match recommend-contrast reference.png current.png
scene-tone-match recommend-fog reference.png current.png

# Scan an entire folder of build screenshots against references (CPU-only: exposure + contrast + fog + health)
scene-tone-match scan ref_shots/ build_shots/ --cpu-only

# Full exposure + contrast + fog + tone scan on a real game (calibrate tone once on 10 normal shots)
scene-tone-match calibrate normal_shots/ --out cal.json
scene-tone-match --cal cal.json scan ref_shots/ build_shots/

# Read 5 art-style settings from one reference frame
scene-tone-match style examples/mine_neutral.png

# One-shot tone advice and 30x48 layout/depth masks
scene-tone-match recommend examples/snowpass_reference_warm.png examples/snowpass_current_cold.png
scene-tone-match segment examples/mine_neutral.png --out masks.png
```

Example `recommend-fog` output:

```json
{"delta": 0.222, "aligned": true, "step": 1, "action": "one step foggier"}
```

Example `style` output:

```json
{
 "settings": {"theme": "natural", "shading": "smooth", "design": "classic", "fog": "normal", "tone": "neutral"},
 "levels":   {"theme": 0, "shading": 0, "design": 0, "fog": 1, "tone": 1},
 "margin":   {"theme": 4.407, "shading": 4.839, "design": 0.667, "fog": 3.886, "tone": 2.021},
 "godot_job": {"theme": 0, "shade": 0, "design": 0, "fog": 1, "grade": 0}
}
```

---

## What it does

| Capability | Output | Hardware / Speed | Calibration needed? |
|---|---|---|---|
| **Same-camera exposure & contrast** (`exposure_delta`, `contrast_delta`, `recommend_*`, `correct_*`) | EV / `log2` contrast delta, `aligned`, step (`-1 / 0 / +1`), 100 % cross-axis immune | CPU only, **~6 ms** (0 KB weights) | **No** (`tau = 0.15` EV / `0.08`) |
| **Single-frame lighting health** (`light_health`) | `median_ev`, `shadow_crush`, `highlight_clip`, `dynamic_range_ev`, flags | CPU only, **~2 ms** (0 KB weights) | **No** (no reference needed) |
| **Same-camera fog check & fix** (`fog_delta`, `recommend_fog`, `correct_fog`) | `delta`, `aligned`, step (`-1 / 0 / +1`) | CPU only, **~5 ms** (0 KB weights) | **No** (`tau = 0.035` works out of the box) |
| **Tone match & safe loop** (`tone`, `recommend`, `correct`) | Tone score (`-1` cold to `+1` warm), safe `<=2` step loop | GPU `<0.3 s` / CPU | Yes for real games (`calibrate` on 10–15 frames) |
| **Single-frame art style** (`StyleReader`) | 5 settings (405 combinations) + confidence margins + `godot_job` | GPU `<0.4 s` / CPU | No |
| **Scene layout & depth bands** (`segment`) | 30 x 48 grid: `ground / prop / structure` & `near / mid / far` | GPU `<0.3 s` / CPU | No |

![style transfer](examples/style_transfer.png)

![layout and depth masks](examples/snowpass_masks.png)
*Per-tile surface class (left: ground, prop, structure) and depth bands (right: near, mid, far). Far tiles isolate fog colour from material palettes, which lets tone transfer to unseen worlds.*

---

## Verified results (locked blind tests)

Every result below was pre-registered, SHA-256 locked, and scored **once** on unseen worlds or unseen real-game camera poses. Full 24-stage history — including every rejected experiment — is in [RESULTS.md](RESULTS.md) and [`results/`](results/).

### 1. Calibration-free exposure, contrast & lighting health (0.11, Stage 24)
Linear-light patch EV & affine contrast separation (`exposure_delta`, `contrast_delta`, `light_health`). Passed **6/6** pre-registered criteria across 558 brand-new blind PNGs (`results/h18_stage24_exposure_contrast_blind.json`):

| Blind test set | `correct_exposure` | `correct_contrast` | Cross-axis immunity (6 arms) | Different-camera guard | `light_health` monotone |
|---|---:|---:|---:|---:|---:|
| **Real PBR game** (24 new poses, 288 PNGs) | **216/216 (100 %, 0 wrong)** | **214/216 (99.1 %, 0 wrong)** | **864/864 (100 %)** | **24/24 (100 %)** | **24/24 (100 %)** |
| **Synthetic 3 worlds** (`archive`, `canyon`, `mushrooms`, 270 PNGs) | **270/270 (100 %, 0 wrong)** | **270/270 (100 %, 0 wrong)** | **720/720 (100 %)** | **30/30 (100 %)** | **30/30 (100 %)** |

### 2. Calibration-free fog comparison & correction (0.10, Stage 21)
Unclipped 12 x 12 Koschmieder patch contrast ratio (`fog_delta`). Passed **5/5** pre-registered criteria across 315 blind PNGs (`results/h17_stage21_koschmieder_fog_blind.json`):

| Blind test set | Monotone order | Closed-loop `correct_fog` | One-shot `recommend_fog` | Tone-change immunity | Different-camera guard |
|---|---:|---:|---:|---:|---:|
| **Real PBR game** (24 unseen poses) | **24/24 (100 %)** | **216/216 (100 %, 0 wrong)** | **144/144 (100 %, 0 wrong)** | **144/144 (100 %)** | **24/24 (100 %)** |
| **Synthetic 3 worlds** (`harbor`, `snow pass`, `mine`, 30 cams) | **30/30 (100 %)** | **270/270 (100 %, 0 wrong)** | **180/180 (100 %, 0 wrong)** | **90/90 (100 %)** | **29/30 (96.7 %)** |
| **Stylized secondary** (`neon / pastel / noir / sunset`, 12 cams) | 11/12 (91.7 %) | 104/108 (96.3 %, 0 wrong) | 70/72 (97.2 %, 0 wrong) | — | — |

### 3. Tone correction (0.9, Stage 14)
Dark-gated lower-frame linear `log(R/B)` blend preserves bright scenes and fixes outdoor night skies (`results/h16_stage14_real_game_30poses.json`):

| Blind benchmark | `correct` reaches target | Wrong-direction steps |
|---|---:|---:|
| **Synthetic 3 unseen worlds** (270 cases) | **97.8 %** (264/270) | **0** |
| **Real PBR game** (30 unseen poses, calibrated `tau=0.266`) | **95.6 %** (indoor **100 %**, outdoor night **91.1 %**) | **0 of 228** |

### 4. Single-frame style reader (0.8, v11, Stage 13)
Trained on 27 procedural worlds + 162 inverse-palette pairs; tested once on 2 unseen worlds (`chalk canyon` and `misty shipyard`, 160 frames; `results/h15_style_test11.json`):

| Setting | v9 (prev) | **v11 (shipped)** | Gain |
|---|---:|---:|---:|
| Colour theme (5) | 91.9 % | **95.0 %** | +3.1 pp |
| Shading (3) | 99.4 % | **100.0 %** | +0.6 pp |
| Prop design (3) | 88.1 % | **90.0 %** | +1.9 pp |
| Fog (3) | 86.3 % | **91.3 %** | +5.0 pp |
| Tone (3) | 85.0 % | **90.0 %** | +5.0 pp |
| **Mean / All five exact** | 90.1 % / 62.5 % | **93.3 % / 75.0 %** | **+3.2 / +12.5 pp** |

*Confidence margins are calibrated: trust fog above margin `0.8`, tone above `1.4`, and treat any margin below `0.5` as uncertain.*

---

## Python API

```python
from scene_tone_match import (
    SceneToneMatch, StyleReader,
    exposure_delta, recommend_exposure, correct_exposure,
    contrast_delta, recommend_contrast, correct_contrast,
    fog_delta, recommend_fog, correct_fog,
    light_health,
)

# 1. CPU-only exposure, contrast, fog & single-frame lighting health (no DINOv2, no calibration)
health = light_health("frame.png")
exp_advice = recommend_exposure("reference.png", "current.png")
cnt_advice = recommend_contrast("reference.png", "current.png")
fog_advice = recommend_fog("reference.png", "current.png")
result = correct_exposure("reference.png", render=render_at_exp, start=1)

# 2. Tone estimation, real-game calibration & safe closed-loop fix
m = SceneToneMatch()
cal = m.calibrate(normal_game_frames)          # 10-15 ordinary shots
m.set_tau(cal["tau"])                          # for same-camera references
m.recommend("reference.png", "current.png")
m.correct("reference.png", render=render_at_tone, start=1)

# 3. Single-frame art style & layout masks
r = StyleReader(base=m)
style = r.read("reference.png")                # settings, levels, margins
seg = m.segment("frame.png")                   # 30x48 classes & depth
```

Frames can be file paths or PIL images (resized internally to `960 x 600`; 16:10 captures match best).

---

## Honest limits

- **Same-camera references for automated loops:** `recommend_fog` / `correct_fog` require the same camera and reject unaligned frames (`aligned=False`); calibrated `tone` thresholds are also same-camera only. Different-world references are not reliable for automated tone steps.
- **Smooth / PBR lighting for fog:** `fog_delta` relies on Koschmieder patch linearity. Strong post-fog stylization (heavy saturation/contrast boosts, flat two-band cel shading, or un-fogged ink outlines) can degrade it.
- **One real game tested so far:** Validated across 120+ held-out poses of one real Godot 4.6 PBR game plus 29 procedural worlds (`godot_world/`). Other engines and human aesthetic preference studies are not yet measured.
- **Style labels on real games:** Absolute `style.tone` and `style.fog` labels reflect the procedural training palette and do not transfer directly to arbitrary real-game palettes; use `recommend` (calibrated) and `recommend_fog` for real games.
- **Short indoor rooms & clear fog:** In short rooms fog accumulates little; under clear fog, material palette and tone remain partially ambiguous.

---

## Repository layout

| Path | Content |
|---|---|
| [`scene_tone_match/`](scene_tone_match/) | Inference package, CLI (`scan`, `light-health`, `exposure-delta`, `recommend-exposure`, `contrast-delta`, `recommend-contrast`, `fog-delta`, `recommend-fog`, `tone`, `recommend`, `calibrate`, `style`, `segment`), and trained weights |
| [`godot_world/`](godot_world/) | Procedural Godot 4.6 project generating all 29 worlds, masks, tones, and art styles |
| [`RESULTS.md`](RESULTS.md) | Complete 24-stage experimental log (accepted and rejected runs) |
| [`results/`](results/) | SHA-256 locked selection and blind test JSON records |
| [`research/`](research/) | Original training and evaluation scripts |
| [`examples/`](examples/) | Bundled sample frames and visual comparisons |

## License

Code and trained weights: MIT. DINOv2 weights are downloaded from Hugging Face under their authors' Apache 2.0 license.
