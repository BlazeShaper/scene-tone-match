# scene-tone-match

Fast, local, zero-API-cost **3D visual QA and technical defect detector** for game and render frames across five layers: lighting/atmosphere, 3D scene defects, framing composition, material/texture quality, and optics/focus/color/continuity.

Use it as a local CI gate or automated look-dev companion alongside real 3D assets to catch technical regressions across dozens of cameras at **$0 API cost**: missing or moved 3D objects, dead local lights, missing-magenta (full-scene, single-prop, and thin distant posts) / UV-checkerboard / organic UV tiling / untextured-clay materials, out-of-focus blur, high-ISO noise, path-tracing fireflies, 8-bit gradient banding, ACES/Filmic highlight plateaus, broken green/magenta white-balance casts, milky lifted blacks, saturation drift, multi-camera exposure/color continuity breaks, blocked or tilted cameras, and exposure / contrast / fog / tone regressions locally in milliseconds.

![closed-loop tone and fog correction](examples/closed_loop_demo.png)
*Left: target reference. Middle: cold, low-fog initial Godot 4.6 render. Right: after 2 JSON-only steps driven solely by `scene-tone-match` (`tone: 0.566 -> 1.350`, fog gap cut by 94 %, zero intermediate image inspection).*

---

## Why use this?

If you build or test 3D scenes in Godot, Unity, or Unreal, visual bugs creep in silently between builds — broken materials, missing props, shifted cameras, blown exposure, or drifted fog — and feeding dozens of screenshots to a multimodal model on every check gets slow and expensive.

We ran two real A/B benchmarks comparing a multimodal workflow against `scene-tone-match`:

| Workflow (measured A/B) | Accuracy | Images opened | Total tokens | Runtime | Takeaway |
|---|---:|---:|---:|---:|---|
| **Single-scene look-dev** (1 camera, 2 polish rounds) | Both match ref | 1 vs 4 | +23 % higher with CLI overhead | 17m vs 12m | For 1-off artistic polish, inspect directly with vision. |
| **20-camera build regression scan** (40 PNGs, 5 hidden tone/fog bugs) | **20/20 (100 %)** vs 20/20 | **2 vs 40 (-95 %)** | **-44.4 % total** (-50.3 % cache, -28.6 % output) | **112 s** vs 132 s | **Use `scene-tone-match` for multi-camera QA & triage.** |
| **50-camera local scan** (100 PNGs, standalone script, 0 LLM calls) | **5/5 bugs, 0 false alarms** | **0** | **0 tokens ($0.00)** | **34 s** (`2.4 s` CPU fog + `25 s` GPU tone) | **Drop-in local CI / nightly build gate.** |

**Best hybrid workflow:** run `scene-tone-match scan` or `audit` locally across every camera at zero token cost, and only open the few flagged frames (with exact pixel `bbox`) for visual inspection or fixing.

---

## Five-layer architecture

| Layer | Capability | Output | Hardware / Speed | Calibration? |
|---|---|---|---|---|
| **1. Lighting & Atmosphere** | Exposure, contrast, fog, lighting health (`black_floor`), calibration-free pairwise tone, saturation & green-magenta tint (`exposure_delta`, `contrast_delta`, `fog_delta`, `tone_delta`, `saturation_delta`, `tint_delta`, `light_health`, `correct_*`) | EV / contrast / fog / R-B tone / saturation / tint deltas, steps (`-1/0/+1`), single-frame `median_ev`, `black_floor` & `dynamic_range_ev` | CPU **~2–6 ms** (`0 KB` weights); single-frame `tone()` GPU `<0.3 s` | **No** for all paired CPU checks & `light_health` |
| **2. 3D Scene & Geometry Defects** | Missing/moved 3D props, dead local lights, camera shift, broken frames (`detect_defects` — immune to `<= 6 px` 3D camera breathing / TAA micro-shifts via 8-DOF log-luma homography), plus cross-domain 3x3 reference layout match (`visual_match`) | `defect_type`, exact pixel `bbox`, `affected_pct`, `regions`, optional `micro_shift_px`; cross-domain `match_score` (`0..100`) & 3x3 `weakest_regions` diff | CPU **~8 ms** (`detect_defects`); GPU `<0.3 s` (`visual_match`, `0 KB` extra weights) | **No** |
| **3. Framing & Camera Diversity** | Reference-free framing & depth layering (`composition_audit`) + multi-camera viewpoint redundancy (`camera_diversity`) | `score` (`0..100`), `flags` (`blocked_camera`, `sky_heavy`, `floor_heavy`, `flat_depth`), `diversity_score` & `redundant_pairs` | GPU `<0.3 s` / CPU (`0 KB` extra weights over `segment`) | **No** (no reference needed) |
| **4. Material & Texture Quality** | Full-scene & single-prop missing textures (shadowed, mid-tone, warm-lit & AgX bright; neon-pink safe), 3-scale 2D Fourier UV checkerboards (rotation, perspective & scale invariant with 50/50 duty-cycle guard against ceramic tile/window/brick grids), untextured clay (`texture_audit`), plus organic UV texture repetition detection (`tiling_audit`, 2D FFT autocorrelation with half-period prominence & 2nd-harmonic check) | `predicted`, `localized`, exact pixel `bbox`, `quality_score` (`0..100`), `tiling_peak`, `period_px` | CPU (`1.7 KB` trained head, `0 KB` for `tiling_audit`) | **No** (no reference needed) |
| **5. Optics, Focus, Color & Continuity** | Full-frame `defocus_blur` (shallow-DoF bokeh safe), `high_noise` (Immerkaer 3x3), path-tracing `fireflies`, 8-bit `banding`, `horizon_tilt` (`optics_audit`), off-Planckian `green_cast`/`purple_cast` (warm/cool grading safe), `lifted_blacks`, `flat_lighting`, `oversaturated`/`desaturated`, `lighting_key`, `key_to_fill_ev`, `subject_separation`, `lr_balance` (`color_audit`), plus shot-to-shot `multi_cam_consistency` | `flags`, `score` (`0..100`), `profile`, `consistency_score`, outlier cameras & deltas | CPU **~15 ms** (`0 KB` weights, no DINOv2) | **No** (no reference needed) |
| **Agent Integration (MCP)** | Zero-dependency stdio JSON-RPC 2.0 MCP server (`scene-tone-match-mcp`) exposing 8 CPU auditing tools (`audit_frame`, `scan_folder`, `multi_cam_consistency`, `detect_defects`, `optics_audit`, `color_audit`, `texture_audit`, `tiling_audit`) | Compact `schema_version 1.0` JSON briefs (`-74 %` to `-88 %` tokens) | CPU, zero extra deps | **No** |
| **Bonus: Art Style & Layout** | 5 engine-ready style settings (`StyleReader`) & 30x48 layout/depth masks (`segment`) | `theme / shading / design / fog / tone` + confidence margins + `godot_job` | GPU `<0.4 s` / CPU | **No** |

---

## Quick start

**1. Install** (Python 3.10+):

```bash
pip install git+https://github.com/BlazeShaper/scene-tone-match
```

> CPU commands (`detect-defects`, `texture-audit`, `light-health`, `exposure-delta`, `recommend-exposure`, `contrast-delta`, `recommend-contrast`, `fog-delta`, `recommend-fog`, `tone-delta`, `recommend-tone`, `audit --cpu-only`, `scan --cpu-only`, `scan --fog-only`) are **pure NumPy on CPU (~2–15 ms/frame)** and never download a neural network. Composition, single-frame `tone`, layout, and style commands download `facebook/dinov2-small` (~90 MB) once on first run (or pass `--dino LOCAL_PATH`).

**2. Run it in 30 seconds:**

```bash
# All-in-one single-frame, paired, or concept-guided audit (add --cpu-only to skip DINOv2, --compact for ~75% fewer tokens)
scene-tone-match audit current.png --reference reference.png
scene-tone-match audit current.png --concept concept_art.png --compact
scene-tone-match audit current.png --reference reference.png --cpu-only --compact

# Individual CPU-only checks (~2-15 ms, no DINOv2 download)
scene-tone-match detect-defects reference.png current.png
scene-tone-match texture-audit frame.png
scene-tone-match tiling-audit frame.png
scene-tone-match optics-audit frame.png
scene-tone-match color-audit frame.png
scene-tone-match consistency showcase_shots/ --compact
scene-tone-match light-health frame.png
scene-tone-match recommend-exposure reference.png current.png
scene-tone-match recommend-contrast reference.png current.png
scene-tone-match recommend-fog reference.png current.png
scene-tone-match recommend-tone reference.png current.png
scene-tone-match recommend-saturation reference.png current.png
scene-tone-match recommend-tint reference.png current.png

# Reference-free framing, cross-domain geometry match & camera diversity
scene-tone-match composition frame.png
scene-tone-match visual-match concept_reference.png render_hero.png
scene-tone-match camera-diversity showcase_shots/

# Scan an entire folder of build screenshots against references (add --compact for concise agent briefs)
scene-tone-match scan ref_shots/ build_shots/ --cpu-only --compact
scene-tone-match --cal cal.json scan ref_shots/ build_shots/

# Read 5 art-style settings & layout/depth masks
scene-tone-match style examples/mine_neutral.png
scene-tone-match segment examples/mine_neutral.png --out masks.png
```

Example `audit --cpu-only --compact` Director brief on an out-of-focus frame (root-cause prioritized, cascading false `camera_shift` / `untextured_clay` / `fog` fallout suppressed automatically, plus cinematographic `profile`; `-74 %` tokens vs full raw JSON):

```json
{
 "schema_version": "1.0",
 "status": "defect",
 "score": 65.0,
 "verdict": "Sharpen camera focus or disable excessive full-frame DoF / blur (sharpness_ratio=0.071 < 0.25).",
 "actions": [
  {
   "priority": 1,
   "severity": "defect",
   "layer": "optics",
   "code": "defocus_blur",
   "instruction": "Sharpen camera focus or disable excessive full-frame DoF / blur (sharpness_ratio=0.071 < 0.25).",
   "params": ["camera.dof_blur", "camera.focus_distance", "post_process.blur"],
   "suppressed_fallout": ["defect:camera_shift", "texture:untextured_clay", "fog"]
  }
 ],
 "profile": {
  "lighting_key": "balanced",
  "key_to_fill_ev": 3.48,
  "subject_separation": 34.3,
  "lr_balance": 98.7
 }
}
```

### Zero-dependency MCP server

Connect `scene-tone-match` directly to any MCP-compatible agent or IDE over stdio JSON-RPC 2.0 (zero extra dependencies beyond `numpy` and `Pillow`):

```json
{
  "mcpServers": {
    "scene-tone-match": {
      "command": "scene-tone-match-mcp"
    }
  }
}
```

Or run `python -m scene_tone_match.mcp_server`. Exposed CPU tools: `audit_frame`, `scan_folder`, `multi_cam_consistency`, `detect_defects`, `optics_audit`, `color_audit`, `texture_audit`, and `tiling_audit`.

Run the built-in CPU regression test suite (`pytest`, `< 15 s`, zero external assets or GPU required):

```bash
pytest -v tests/test_scene_tone_match.py
```

Example `detect-defects` output on a missing 3D prop:

```json
{
 "status": "defect",
 "defect_type": "geometry_defect",
 "bbox": [408, 312, 540, 468],
 "affected_pct": 3.2,
 "regions": [{"size": 128, "bbox": [408, 312, 540, 468], "mean_r": -0.007}]
}
```

Example `texture-audit` output:

```json
{
 "status": "ok",
 "predicted": "clean",
 "quality_score": 96.42,
 "probabilities": {"clean": 0.9642, "missing_magenta": 0.0004, "checkerboard_uv": 0.0012, "untextured_clay": 0.0342}
}
```

---

![style transfer](examples/style_transfer.png)

![layout and depth masks](examples/snowpass_masks.png)
*Per-tile surface class (left: ground, prop, structure) and depth bands (right: near, mid, far). Reused with zero added weights for both fog-aware tone estimation and reference-free framing composition audits.*

---

## Verified results (locked blind tests)

Every result below was pre-registered, SHA-256 locked, and scored **once** on unseen worlds, unseen non-Godot cinematography scenes, or unseen real-game camera poses. Full 53-stage history — including every rejected experiment, 34 third-party Godot 4 cross-world evaluations, and 15 non-Godot cinematography scenes — is in [RESULTS.md](RESULTS.md) and [`results/`](results/).

### 0. Thin-prop magenta, ACES highlight plateau, highlight continuity & concept audit (0.22, Stage 53)
Built directly from real failure modes caught in a live 4-camera Godot 4.6 closed-loop build: pixel-level connected-component `missing_magenta` detection for thin/distant props (neon-pink safe), ACES/Filmic `highlight_compression` detection in `light_health` (`highlight_headroom_ev`), `p90_ev` highlight continuity with same-sign exposure guard in `multi_cam_consistency`, and `concept_reference` (`--concept`) `visual_match` integration inside `SceneToneMatch.audit` & `director_brief` — **`0 B` added weights** (`results/h30_stage53_thin_magenta_highlight_concept.json`):

| Stage 53 verification (`0.22.0`) | `0.21.0` | **`0.22.0`** | Gain |
|---|---:|---:|---:|
| Stage 53 (`96` PNGs, 4 never-used Godot 4 worlds): `thin_magenta_post` (narrow `0.075 m` 3D post) | 4/16 (25.0 %) | **9/16 (56.2 %)** | **+31.2 pp** |
| Stage 53: `ref_clean_no_mag` & `hard_neg_neon_no_mag` (`0` false alarms) | 32/32 (100.0 %) | **32/32 (100.0 %)** | 0.0 pp |
| Stage 52 (`8` Godot 4 worlds): `multi_cam_consistency` `exp_under` / `exp_over` caught | 5/8 / 5/8 (62.5 %) | **8/8 / 8/8 (100.0 %)** (`clean 6/8` unchanged) | **+37.5 pp** |
| Live 4-cam Godot 4.6 showcase: Tur 0 thin magenta / `cam3` `+0.82 EV` / Tur 1 ACES highlight plateau | 1/4 / 0/1 / 0/4 | **4/4 / 1/1 / 4/4 (100.0 %)** | **+75 to +100 pp** |
| Clean `highlight_compression` precision (`non-Godot 15 + AB_9 + Stage 44 + unseen4 + Stage 51`) | — | **72/72 (100.0 %)** (`0` FP) | — |
| Automated CPU `pytest` suite (`tests/test_scene_tone_match.py`) + locked regressions | 9/9 | **11/11 PASS (15.5 s), 0 regressions** | — |

### 0a. Multi-camera continuity, organic UV tiling audit, MCP server & pytest suite (0.21, Stage 52)
Reference-free shot-to-shot continuity (`multi_cam_consistency` using robust median + MAD thresholds across exposure, Planckian tint, warmth, and saturation), organic UV texture repetition detection (`tiling_audit` via 2D FFT high-pass autocorrelation with half-period prominence guard against straight horizon/wall edges + 2nd-harmonic verification), `lr_balance` in `color_audit` & `director_brief["profile"]`, zero-dependency stdio JSON-RPC 2.0 MCP server (`scene-tone-match-mcp`, 8 CPU tools), and automated CPU `pytest` suite — **`0 B` added weights** (`results/h29_stage52_consistency_tiling_mcp.json`):

| Stage 52 verification (`0.21.0`) | Measured result | Notes |
|---|---:|---|
| `tiling_audit` clean precision (15 non-Godot cinematography scenes, Stages 48–49) | **15/15 (100.0 %)** | `0` false alarms (blinds, subway tiles, brick, horizons safe) |
| `tiling_audit` organic UV-tiled ground recall (7 Stage 49 scenes, 56/72 px tiles) | **7/7 (100.0 %)** | Exact pixel period recovered on `7/7` (`56 -> 56`, `72 -> 72`) |
| `multi_cam_consistency` real multi-cam builds (`AB_testA` & `AB_testB`) | **2/2 `ok` (100.0)** | Clean continuity verified across 4-camera sets |
| `multi_cam_consistency` 8 third-party Godot 4 worlds (`Stage 44 + Stage 51`) | **6/8 clean `ok`**, **8/8 (100.0 %) green-cast caught**, **5/8 exposure-outlier caught** | 2 clean worlds flagged real dark-angle cameras (`-2.42 EV`, `-1.06 EV`) |
| `lr_balance` across 15 clean non-Godot scenes | **min 82.0 / median 94.8 / max 99.8** | Included in `color_audit` & `director_brief["profile"]` |
| `scene-tone-match-mcp` live stdio JSON-RPC & CLI smoke tests | **8/8 tools, `0.21.0` pass** | Zero external deps; `audit_frame`, `tiling_audit`, `multi_cam_consistency` verified |
| Automated CPU unit & physics-invariant `pytest` suite (`tests/`) | **9/9 PASS (12.4 s)** | Zero external assets, GPU, or network required |

### 0a. Director brief (`--compact`), cinematography profile & cross-domain hardening (0.19–0.20, Stage 51)
Agent-ready `director_brief` (`schema_version 1.0`, `score`, `verdict`, priority `actions` with engine `params` and automatic `suppressed_fallout`, `--compact` CLI cutting tokens by `-74 %` to `-88 %`), cinematography `profile` (`lighting_key`: `high_key` / `balanced` / `low_key` / `flat`, `key_to_fill_ev`, `subject_separation`), bright-sky AgX/Filmic highlight-shoulder `exposure_delta` fix, and sequential 3-gate `texture_audit` micro-detail guard against false `untextured_clay` on clean snow/sci-fi/concrete scenes — **`0 B` added weights**. Validated on **4 never-used third-party Godot 4 worlds** (`ragdoll_physics`, `particles`, `trails`, `sprites`; 240 PNGs; `results/h28_stage51_dop_profile_and_hardening_blind.json`) plus all locked holdouts:

| Verification suite (0.20.0) | Before | **`0.20.0`** | Gain |
|---|---:|---:|---:|
| Stage 51 (`240` PNGs, 4 never-used Godot 4 worlds): `micro_shift_x / exp_ev / exp_clean / cam_shift / mag_mid / chk_tilt / neon / brick / noise / cast_green / profile` | `profile 0/16` | **12/17 metrics at 16/16 (100.0 %)** | **+100.0 pp profile** |
| Stage 47 locked (`224` PNGs): bright-sky `micro_shift_exp_ev` (`truck_town` Filmic shoulder) | 13/16 (81.2 %) | **16/16 (100.0 %)** | **+18.8 pp** |
| Stages 48–49 (`15` non-Godot cinematography scenes): `clean` texture precision (`alpine_snow`, `scifi_corridor`) | 13/15 (86.7 %) | **15/15 (100.0 %)** | **+13.3 pp** |
| Stages 48–49 (`15` scenes): `desat_dead` brief fallout suppression (`0` spurious `tone` / `clay`) | — | **15/15 (100.0 %)** | — |
| `--compact` JSON token cost vs full audit JSON (Stage 49 batch / clean frame) | 37,977 ch / 1,171 ch | **10,043 ch (-73.6 %) / 137 ch (-88.3 %)** | **-74 to -88 % tokens** |
| All locked regressions: Stage 44 (`240`), `unseen4` (`384`, 28/28), Stage 36 (`336`), Stage 34 (`184`), `AB_9` | baseline | **0 regressions across 1,153 PNGs** | — |

### 0b. Layer 5 Director of Photography — optics, focus, noise & color grading (0.18, Stage 49)
Reference-free `optics_audit` (peak-tile focus sharpness immune to shallow DoF, Immerkaer 3x3 quiet-tile noise estimator, isolated 1x1 path-tracing firefly detector, vectorized 8-bit gradient banding, architectural horizon roll) + `color_audit` (linear-light Planckian green-magenta tint immune to golden-hour/moonlight grading, lifted blacks, flat ambient lighting, gamut blowout) + calibration-free paired `saturation_delta` (log-chromaticity spread invariant to exposure & WB multipliers) and `tint_delta` — **`0 B` added weights**. Locked zero-leakage A/B test on **7 brand-new never-seen non-Godot scenes** (`underwater_coral_reef`, `steampunk_watchmaker_workshop`, `tokyo_subway_platform`, `tuscan_vineyard_sunset`, `brutalist_museum_atrium`, `crystal_cavern_hero`, `japanese_autumn_garden_bridge`; 105 PNGs; `results/h27_stage49_dop_optics_color_blind.json`):

| Stage 49 locked blind test (105 PNGs, 7 new non-Godot scenes) | `0.17.0` | **`0.18.0`** | Gain |
|---|---:|---:|---:|
| Full-frame `defocus_blur` (vs shallow-DoF bokeh `0/7` FP) | 2/7 (28.6 %) | **7/7 (100.0 %)** | **+71.4 pp** |
| High-ISO `noise_iso` / `fireflies` / `banding_8bit` | 0/21 (0.0 %) | **21/21 (100.0 %)** | **+100.0 pp** |
| Broken `cast_green` / `cast_purple` (vs warm/cool `0/21` FP) | 4/14 (28.6 %) | **13/14 (92.9 %)** *(paired: 14/14)* | **+64.3 pp** |
| Milky `lifted_blacks` & `flat_lighting` | 8/14 (57.1 %) | **14/14 (100.0 %)** | **+42.9 pp** |
| Paired `saturation_delta` (`desat`, `oversat`, `0` cast/WB cross-talk) | — | **42/42 (100.0 %)** | **+100.0 pp** |
| Clean optics precision (7 non-Godot + 57 Godot 3D frames) | — | **64/64 (100.0 %)** (`0` FP) | — |
| Locked Godot `unseen4` `tint_delta` cross-axis immunity (`exp/cnt/fog/tone`) | — | **64/64 (100.0 %)** | — |

### 0c. 8-DOF micro-shift homography, continuous magenta & tile-grid guard (0.17, Stage 47)
2D phase-correlation + Huber-robust unclipped log-luma 8-DOF homography (`H = K R K^-1`, exact for small 3D camera rotations up to `<= 6 px`) with `2x2` anti-aliased aligned defect correlation, 3-branch continuous magenta detection (warm/shadowed/pastel/AgX with physical neon-pink verification gate), and 50/50 duty-cycle symmetry filtering on 2D Fourier checkerboards — **`0 B` added weights**. Locked zero-leakage A/B test on **4 third-party Godot 4 worlds** (`truck_town`, `platformer`, `csg`, `navigation`; 224 PNGs; `results/h26_stage47_microshift_homography_magenta_blind.json`):

| Stage 47 locked blind test (224 PNGs, 4 third-party worlds) | `0.16.0` | **`0.17.0`** | Gain |
|---|---:|---:|---:|
| Real 3D camera breathing: `0.35 deg` yaw (`detect_defects == clean`) | 4/16 (25.0 %) | **16/16 (100.0 %)** | **+75.0 pp** |
| Real 3D camera breathing: `-0.30/+0.30 deg` yaw+pitch (`clean`) | 0/16 (0.0 %) | **16/16 (100.0 %)** | **+100.0 pp** |
| Breathing + `1.75x` exposure (`clean` / `EV > +0.30`) | 4/16 / 8/16 | **16/16 (100.0 %) / 13/16 (81.2 %)** | **+75.0 / +31.2 pp** |
| Missing 3D prop under `0.35 deg` breathing (`geometry_defect`) | 6/16 (37.5 %) | **10/16 (62.5 %)** *(10/11 visible)* | **+25.0 pp** |
| Pastel / tonemapped mid-bright `missing_magenta` | 1/16 (6.2 %) | **15/16 (93.8 %)** | **+87.5 pp** |
| Clean refs, neon-pink & brick hard negatives (`0` false alarms) | 48/48 (100.0 %) | **48/48 (100.0 %)** | 0.0 pp |
| Locked Stage 44 `mag_bright` / `chk` (240 PNGs) | 14/16 / 80/80 | **16/16 (100.0 %) / 80/80 (100.0 %)** | **+12.5 pp / 0.0 pp** |
| Locked `unseen4` holdout (384 PNGs, 28 metrics) | 28/28 baseline | **28/28 bit-exact zero regression** | 0.0 pp |

### 0d. Invariant 2D Fourier checkerboard, shadowed magenta & neon-pink guard (0.16, Stage 44)
3-scale (`1x / 2x / 4x`) 2D Fourier checkerboard theorem with even-harmonic / cross-peak rejection of window grids and brick mortar, dual-branch shadowed + AgX magenta detection with neon-pink rejection, and `tau_fog = 0.15` defect gating — **`0 B` added weights**. Locked zero-leakage A/B test on **4 brand-new never-seen third-party Godot 4 worlds** (`visibility_ranges`, `rigidbody_character`, `waypoints`, `kinematic_character`; 240 PNGs; `results/h25_stage44_fft_checker_shadow_magenta_blind.json`):

| Stage 44 locked blind test (240 PNGs, 4 new third-party worlds) | `0.15.0` | **`0.16.0`** | Gain |
|---|---:|---:|---:|
| UV checkerboard (`0 / 30 / 45 deg`, 3D perspective tilt, large cells) | 0/80 (0.0 %) | **80/80 (100.0 %)** | **+100.0 pp** |
| Shadowed non-emissive `missing_magenta` | 3/16 (18.8 %) | **16/16 (100.0 %)** | **+81.2 pp** |
| Hard negative: bright neon-pink sign (`0` false magenta) | 0/16 (0.0 %) | **16/16 (100.0 %)** | **+100.0 pp** |
| Clean refs & hard negative brick wall (`0` false checker/magenta) | 32/32 (100.0 %) | **32/32 (100.0 %)** | 0.0 pp |
| Bright emissive AgX `missing_magenta` | 16/16 (100.0 %) | 14/16 (87.5 %) | -12.5 pp |
| Locked `unseen4` holdout (384 PNGs, 28 metrics) | `tex_checker` 15/16 | **28/28 zero regression; `tex_checker` 16/16 (100 %)** | **+6.2 pp** |

### 0e. 3D geometry match, masonry-safe texture v2 & camera diversity (0.15, Stage 42)
2D checkerboard phase autocorrelation (`min(-r_x, -r_y, r_d1, r_d2) >= 0.35`, zero false alarms on cobblestones/stone masonry/railings), cross-domain 3x3 layout match (`visual_match`), and multi-camera viewpoint redundancy (`camera_diversity`) — **`0 B` added weights**. Passed **6/6** criteria across 310 brand-new blind PNGs (`results/h24_stage42_geometry_material_camera_blind.json`):

| Stage 42 locked blind test (310 PNGs) | Real PBR game (20 new poses, 160 PNGs) | Synthetic hard-masonry (`w24/25/26`, 150 PNGs) |
|---|---:|---:|
| Clean material accuracy (`0` false checker / `0` false magenta) | **20/20 (100.0 %)** | **30/30 (100.0 %)** |
| Single-prop defects (`single_magenta` + `single_checker` + `bbox`) | **40/40 (100.0 %)** | **60/60 (100.0 %)** |
| `visual_match` ranking (`tone_warm > cam_sky` & `cam_distinct`) | **20/20 (100.0 %, +47.0 pts)** | — |
| `visual_match` 3x3 missing-prop localization (top-2 `weakest_regions`) | **20/20 (100.0 %)** | — |
| `camera_diversity` (`cam_jitter` redundant / `cam_distinct` clean) | **49/50 (98.0 %)** / **50/50 (100.0 %)** *(combined)* | *(included in 50/50 combined)* |

### 1. Calibration-free pairwise tone across tonemappers & third-party worlds (0.14, Stage 41)
Linear R-minus-B patch EV shift with Koschmieder `sl_ml * fd <= 0` tinted-fog immunity (`tone_delta`, `recommend_tone`, `correct_tone`; `0 KB` weights, ~5 ms CPU, zero calibration). Passed **6/6** criteria across 486 brand-new blind PNGs (`results/h23_stage41_pairwise_tone_blind.json`), plus zero-leakage evaluation on the 4 unseen third-party Godot 4 worlds (384 PNGs):

| Locked blind test set | Tone ordering (`t0<t1<t2`) | `correct_tone` / `recommend_tone` | Cross-axis immunity (`exp / cnt / fog`) | Misaligned guard |
|---|---:|---:|---:|---:|
| **Real PBR game** (24 new poses, 216 PNGs) | **24/24 (100.0 %)** | **216/216 (100 %, 0 wrong)** / **144/144 (100 %)** | **72/72 (100.0 %)** | **24/24 (100.0 %)** |
| **Multi-tonemap synthetic** (`w21` Linear, `w22` ACES, `w23` AgX; 270 PNGs) | **30/30 (100.0 %)** | **270/270 (100 %, 0 wrong)** / **180/180 (100 %)** | **150/150 (100.0 %)** | **29/30 (96.7 %)** |
| **Unseen 4 third-party Godot 4 worlds** (384 PNGs) | **16/16 (100.0 %)** *(vs 4/16 = 25.0 % uncalibrated single-frame `tone()`)* | — | **48/48 (100.0 %)** | — |

### 2. Cross-world unseen third-party Godot 4 benchmark (0.13, Stage 39)
Locked zero-leakage A/B test on **4 completely unseen third-party Godot 4 worlds** (`graphics_settings` [PolyHaven PBR], `material_testers` [AgX], `tonemap_color_correction` [Filmic], `decals`; 384 PNGs; `results/h22_stage39_unseen4_third_party_blind.json`):

| Unseen 4 third-party worlds (384 PNGs) | `0.12.0` | **`0.13.0`** | Gain |
|---|---:|---:|---:|
| Exposure direction (AgX / Filmic / PBR) | 75.0 % (24/32) | **100.0 % (32/32)** | **+25.0 pp** |
| Fog cross-axis immunity (`exp / cnt / tone`) | 33.3 % (16/48) | **100.0 % (48/48)** | **+66.7 pp** |
| `tone()` crash safety (black/blown frames) | 25.0 % (4/16) | **100.0 % (16/16)** | **+75.0 pp** |
| Single-prop missing magenta (`+ bbox`) | 0.0 % (0/16) | **87.5 % (14/16)** | **+87.5 pp** |
| Single-prop UV checkerboard (`+ bbox`) | 0.0 % (0/16) | **93.8 % (15/16)** | **+93.8 pp** |
| Open-world floor framing (`comp_floor`) | 75.0 % (12/16) | **81.2 % (13/16)** | **+6.2 pp** |

### 3. 3D scene & geometry defect detection (0.12, Stage 36)
`12 x 12` luma patch correlation + connected-component clustering + P90 dark-crater detector with global exposure/contrast/fog gates (`detect_defects`, `0 KB` weights, ~8 ms CPU). Passed **6/6** criteria across 336 brand-new blind PNGs (`results/h19_stage36_scene_defects_blind.json`):

| Blind test set (336 PNGs) | Geometry (`missing`/`moved`) | Local light (`dead_light`) | Camera shift | Broken frame | Negative immunity (`exp/cnt/fog/tone`) | Identity |
|---|---:|---:|---:|---:|---:|---:|
| **Real PBR game** (24 new poses, 192 PNGs) | **47/48 (97.9 %)** | **23/24 (95.8 %)** | **24/24 (100 %)** | **24/24 (100 %)** | **48/48 (100 %, 0 false)** | **24/24 (100 %)** |
| **Synthetic 3 worlds** (`w15/16/17`, 144 PNGs) | **36/36 (100 %)** | — | **18/18 (100 %)** | — | **72/72 (100 %, 0 false)** | **18/18 (100 %)** |

### 4. Reference-free composition & framing audit (0.12, Stage 30)
Depth-band / surface-class framing & edge balance on top of `segment()` (`composition_audit`, `0 KB` added weights, ~11 ms CPU). Passed **5/5** criteria across 152 brand-new blind PNGs (`results/h20_stage30_composition_blind.json`):

| Blind test set (152 PNGs) | Good framing (`ok`) | Bad framing flagged (`warning`) | `blocked / sky / floor` recall | Score gap (`good - bad`) | Paired ranking |
|---|---:|---:|---:|---:|---:|
| **Real PBR game** (20 new poses, 80 PNGs) | **20/20 (100 %)** | **57/60 (95.0 %)** | **90 % / 95 % / 90 %** | **+56.1 pts** | **95.0 %** |
| **Synthetic 3 worlds** (`w6/7/8`, 72 PNGs) | **18/18 (100 %)** | **50/54 (92.6 %)** | **100 % / 77.8 % / 100 %** | **+67.9 pts** | **92.6 %** |

### 5. Domain-invariant material & texture defect audit (0.12, Stage 34)
`1.7 KB` L2 multinomial head (`weights/texture_head.npz`) over 12 lighting-invariant texture & chromaticity features, trained **only** on 12 synthetic worlds (`w0..w11`, zero real-game training). Passed **5/5** criteria across 184 brand-new blind PNGs (`results/h21_stage34_texture_audit_blind.json`):

| Blind test set (184 PNGs) | 4-class accuracy | Binary defect accuracy | `clean / magenta / checker / clay` recall | Quality gap (`clean - defect`) |
|---|---:|---:|---:|---:|
| **Synthetic 3 unseen worlds** (`w26/27/28`, 120 PNGs) | **118/120 (98.3 %)** | **98.3 %** | **93.3 % / 100 % / 100 % / 100 %** | **+87.8 pts** |
| **Real PBR game zero-shot** (16 new poses, 64 PNGs) | **61/64 (95.3 %)** | **63/64 (98.4 %)** | **100 % / 100 % / 100 % / 81.3 %** | **+85.6 pts** |

### 6. Exposure, contrast & lighting health (0.11, Stage 24)
Passed **6/6** criteria across 558 blind PNGs (`results/h18_stage24_exposure_contrast_blind.json`):
- **Real PBR game (24 new poses):** `correct_exposure` **216/216 (100 %, 0 wrong)**, `correct_contrast` **214/216 (99.1 %, 0 wrong)**, 6-arm cross-immunity **864/864 (100 %)**, misaligned guard **24/24 (100 %)**, `light_health` **24/24 (100 %)**.
- **Synthetic 3 worlds (`archive`, `canyon`, `mushrooms`):** **100 %** on every exposure, contrast, cross-immunity, guard, and `light_health` metric (0 wrong steps).

### 7. Calibration-free fog & single-frame tone / style (0.10 Stage 21 & 0.9 Stage 14)
- **Koschmieder `fog_delta` (Stage 21, 5/5 PASS):** `correct_fog` **100 % (0 wrong)** on both 24 unseen real-game poses (216/216) and 3 synthetic worlds (270/270), **100 %** tone-change immunity (`results/h17_stage21_koschmieder_fog_blind.json`).
- **Fog-aware `tone` (Stage 14, 4/4 PASS):** **97.8 % (264/270, 0 wrong)** synthetic, **95.6 % (0 wrong of 228)** on 30 unseen real-game poses (indoor **100 %**, outdoor night **91.1 %**; `results/h16_stage14_real_game_30poses.json`).
- **Single-frame `StyleReader` v11 (Stage 13, 6/6 PASS):** **93.3 %** mean across 5 settings (**75.0 %** all-five exact; `results/h15_style_test11.json`).

---

## Python API

```python
from scene_tone_match import (
    SceneToneMatch, StyleReader,
    detect_defects, texture_audit, tiling_audit, optics_audit, color_audit,
    multi_cam_consistency, composition_audit, audit_frame,
    exposure_delta, recommend_exposure, correct_exposure,
    contrast_delta, recommend_contrast, correct_contrast,
    fog_delta, recommend_fog, correct_fog,
    tone_delta, recommend_tone, correct_tone,
    saturation_delta, recommend_saturation,
    tint_delta, recommend_tint,
    light_health,
)

# 1. Pure CPU checks (~2-15 ms, no DINOv2 download, no calibration)
cpu_report = audit_frame("current.png", reference="reference.png", compact=True)
defects = detect_defects("reference.png", "current.png")
tex = texture_audit("current.png")
tile = tiling_audit("current.png")
continuity = multi_cam_consistency(["cam0.png", "cam1.png", "cam2.png", "cam3.png"], compact=True)
health = light_health("current.png")
exp_advice = recommend_exposure("reference.png", "current.png")
fog_advice = recommend_fog("reference.png", "current.png")
tone_advice = recommend_tone("reference.png", "current.png")

# 2. Full 4-layer audit (adds framing, cross-domain geometry match & camera diversity)
m = SceneToneMatch()
full_report = m.audit("current.png", reference="reference.png")
comp = m.composition_audit("current.png")
vm = m.visual_match("concept_reference.png", "current.png")
div = m.camera_diversity(["cam0.png", "cam1.png", "cam2.png", "cam3.png"])

# 3. Tone calibration, closed-loop fix & art style reading
cal = m.calibrate(normal_game_frames)          # 10-15 ordinary shots
m.set_tau(cal["tau"])                          # for same-camera references
m.correct("reference.png", render=render_at_tone, start=1)
style = StyleReader(base=m).read("reference.png")
```

Frames can be file paths or PIL images (resized internally to `960 x 600`; 16:10 captures match best).

---

## Honest limits

- **Technical QA detector, not an aesthetic art director:** `scene-tone-match` checks physical, optical, material, and regression signals — it does **not** judge artistic taste, 3D modeling craft, or photorealism. A scene built from crude primitive shapes with no technical signal defects can still score `100/100`. Pair it with real 3D assets and human or vision-model art review for aesthetic look-dev.
- **Same-camera references for paired checks:** `detect_defects`, `recommend_fog`, `recommend_exposure`, `recommend_contrast`, `recommend_tone`, `recommend_saturation`, and `recommend_tint` require same-camera pairs; unaligned frames are flagged as `camera_shift` or `aligned=False` (use `audit --concept` / `visual_match` for cross-domain concept layout checks).
- **Single-material stylized scenes and `texture_audit`:** `untextured_clay` relies on low chromaticity micro-gradient and 2D albedo diversity; intentionally monochrome clay-render or flat-shaded minimalist art styles will score low on `texture_audit`.
- **Perspective-foreshortened micro-tiling:** `tiling_audit` reliably catches large/mid-period (`>= 32 px`) organic UV repetition with zero false alarms on architectural blinds/tiles, but remains conservative on very small (`~18 px`) perspective-foreshortened ground tiles.
- **Smooth / PBR lighting for fog:** `fog_delta` relies on Koschmieder patch linearity; heavy post-fog stylization (strong contrast/saturation boosts or un-fogged ink outlines) can degrade it.
- **Validated across 34 third-party Godot 4 3D worlds, 1 full PBR game (240+ poses), 29 procedural worlds, and 15 non-Godot cinematography scenes:** Unity/Unreal engines and human preference studies are not yet measured.
- **Honest cross-world limits remaining:** Single-frame uncalibrated `tone()` remains unreliable on arbitrary third-party worlds without `calibrate` (use calibration-free pairwise `recommend_tone` whenever a same-camera reference exists), and intentionally flat/untextured concrete/CSG worlds can trigger `untextured_clay` or heavy-fog `geometry_defect` warnings.
- **Style labels on real games:** Absolute `style.tone` and `style.fog` labels reflect the procedural training palette; use calibrated `recommend` and `recommend_fog` for real games.

---

## Repository layout

| Path | Content |
|---|---|
| [`scene_tone_match/`](scene_tone_match/) | Inference package, CLI (`audit`, `scan`, `consistency`, `detect-defects`, `texture-audit`, `tiling-audit`, `optics-audit`, `color-audit`, `composition`, `visual-match`, `camera-diversity`, `light-health`, `exposure-delta`, `recommend-exposure`, `contrast-delta`, `recommend-contrast`, `fog-delta`, `recommend-fog`, `tone-delta`, `recommend-tone`, `saturation-delta`, `recommend-saturation`, `tint-delta`, `recommend-tint`, `tone`, `recommend`, `calibrate`, `style`, `segment`), stdio MCP server (`mcp_server.py` / `scene-tone-match-mcp`), and trained weights (`texture_head.npz` 1.7 KB, `tone.npz`, `head.safetensors`, `style_head.npz`) |
| [`tests/`](tests/) | Fast CPU-only `pytest` unit and physics-invariant regression suite (zero external assets or GPU) |
| [`godot_world/`](godot_world/) | Procedural Godot 4.6 project generating all 29 worlds, masks, tones, and art styles |
| [`RESULTS.md`](RESULTS.md) | Complete 53-stage experimental log (accepted and rejected runs, 34 third-party Godot 4 worlds, and 15 non-Godot cinematography scenes) |
| [`results/`](results/) | SHA-256 locked selection and blind test JSON records (`h1` through `h30`) |
| [`research/`](research/) | Original training and evaluation scripts |
| [`examples/`](examples/) | Bundled sample frames and visual comparisons |

## License

Code and trained weights: MIT. DINOv2 weights are downloaded from Hugging Face under their authors' Apache 2.0 license.
