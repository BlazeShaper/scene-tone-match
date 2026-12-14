# Research scripts

These are the original experiment scripts, kept as they were run. They are a record of the method, not a packaged training pipeline. They expect the local folder layout of the original workspace: each stage in its own folder, the earlier stages next to it, and a local Godot 4.6 binary. Identifiers and comments are in Turkish.

| Stage | Files | Purpose |
|---|---|---|
| 1 | `base8.py`, `heads.py`, `render.py`, `test8.py` | Render 6 worlds, DINOv2 features, ridge class/depth head, locked hold-out test |
| 2 | `tone8.py` | First tone controller with real Godot steps |
| 3 | `h9.py` | Palette variation and fog-band features |
| 4 | `h10.py`, `jit.py`, `cv.py`, `cv2.py`, `nonlin.py`, `haze.py`, `haze2.py`, `secim.py`, `final.py` | New worlds, material jitter, cross validation, rejected approaches, final test |
| 5 | `h11.py` | Convolutional context head, out-of-fold bands, tone cross validation, lock, test, scoring |
| 6 | `stage6_style/` | Art settings in the Godot world, style dataset, style reader (`h12.py` version 1, `h12b.py` version 2), showcase and export |

Typical order for stage 5: `dino`, `baslik` (heads), `ton_oz` (tone features), `ton_cv`, `kilit` (lock), `test`, `puan` (score).
