# Research scripts

These are the original experiment scripts, kept as they were run. They are a record of the method, not a packaged training pipeline. They expect the local folder layout of the original workspace: each stage in its own folder, the earlier stages next to it, and a local Godot 4.6 binary. Identifiers and comments are in Turkish.

| Stage | Files | Purpose |
|---|---|---|
| 1 | `base8.py`, `heads.py`, `render.py`, `test8.py` | Render 6 worlds, DINOv2 features, ridge class/depth head, locked hold-out test |
| 2 | `tone8.py` | First tone controller with real Godot steps |
| 3 | `h9.py` | Palette variation and fog-band features |
| 4 | `h10.py`, `jit.py`, `cv.py`, `cv2.py`, `nonlin.py`, `haze.py`, `haze2.py`, `secim.py`, `final.py` | New worlds, material jitter, cross validation, rejected approaches, final test |
| 5 | `h11.py` | Convolutional context head, out-of-fold bands, tone cross validation, lock, test, scoring |
| 6 to 10 | `stage6_style/` | Art settings in the Godot world, style dataset, style reader (`h12.py` v1, `h12b.py` v2, `h12c.py` v3, `h12d.py` v4, `h12f.py` v5 colour ratio, `h12g.py` v6 rounded design fix, `h12h.py` fog block, `h12i.py` v7 fog definition (rejected), `h12j.py` v6b and confidence, `h12k.py` v8 faceted classic design, `h12l.py` v9 facet tones under cel and ink, `kahin.py` and `kahin_g.py` fog against true depth, `derinlik.py` metric depth reader), different-world tone control (`h12e.py`), export (`disa_aktar2.py` to `disa_aktar6.py`), figures and previews (`figures/`, `onizleme_v9.py`, `onizleme_v9b.py`) |
| 11 | `stage11_real_game/` | First real game: style readings, fog order, tone threshold calibration (pre-registered, run once) |

Typical order for stage 5: `dino`, `baslik` (heads), `ton_oz` (tone features), `ton_cv`, `kilit` (lock), `test`, `puan` (score).
