# Stage 11: first real game

Frames from a real Godot 4.6 game by the author (gothic castle at night, candle-lit rooms, moonlit grounds). The game itself was not changed: a copy of the project was run with a capture script that places the player camera on 55 fixed poses (960 x 600, HUD hidden) and changes only runtime values (fog density, light colours). Game frames are not published.

| File | Purpose |
|---|---|
| `first_look.py` | Five settings on the game's own look, fog at 0x / 1x / 3x the game's fog, tone with a synthetic step on the finished frame |
| `PLAN.md` | Pre-registered calibration test (written before the run; Turkish) |
| `calibration_test.py` | Calibration on 11 poses, test on the other 44 with tone changed inside the game (all light, ambient and fog colours shifted by the training grade factors in linear light) |

Results: `results/h13_real_game_first_look.json`, `results/h13_real_game_tone_calibration.json` (keys in Turkish: `paket` = package threshold, `kalibre` = calibrated, `ref_seviyesinde` = ended at the reference level, `yanlis_adim` = steps in the wrong direction, `ic`/`dis` = indoor/outdoor).
