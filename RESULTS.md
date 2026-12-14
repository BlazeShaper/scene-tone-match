# Results history

Each stage was tested on worlds that were held out from training and selection. The test ran after a lock file was written. Acceptance criteria were fixed before testing. Raw numbers are in [results/](results/).

## Stage 1: surface class and depth bands (frozen DINOv2 + ridge head)
- Test worlds: forest and gothic castle (60 frames).
- Pixel-only baseline: class IoU 0.493, depth accuracy 0.606.
- DINOv2 ridge head: class IoU 0.815, depth accuracy 0.703.
- Criterion: +3 points on both. **Accepted.** Memory 488 MiB.

## Stage 2: tone correction from global colour
- Forest and gothic castle in both directions, 180 cases, every step rendered in Godot.
- Correct 18.3 %, wrong-direction steps 35, preservation violations 0. **Rejected.**
- Cause: within one world the order of tones was perfect. Across worlds, however, the material palette added a constant offset that the model read as a tone difference.

## Stage 3: fog bands
- Added colour ratios inside the near, mid and far bands, and trained with random palettes.
- Correct 81.1 %, wrong-direction steps 4. **Rejected**, because the criterion required zero wrong-direction steps.
- Analysis: global colour reached 29 %, fog bands 82 %, fog bands with the ground-truth depth mask 93 %.

## Stage 4: two new test worlds (dungeon, desert bazaar)
- Cross validation over 15 world pairs showed that the earlier 81 % came from the easiest pair.
- With a reference from a different world, every approach stalled near 64 %. The approaches tried were: ground-truth depth, per-material colour jitter, haze-line and haze-plane airlight estimation, and gradient boosting, extra trees, MLP and RBF kernels.
- Found along the way: Godot's Compatibility renderer mixes fog in sRGB space. The sRGB model fits 100 times better than a linear-light model.
- Same-world reference: 88.9 %, zero wrong-direction steps. **Accepted.** Different-world reference: 63.3 %. **Rejected.**

## Stage 5: accuracy push (this release)
- Diagnosis of the stage 4 misses: dark scenes compressed the tone estimates (-1.1 / -0.1 / +0.4), so the steps stayed under the threshold.
- Changes:
  - a convolutional context head for the depth bands,
  - an eight-world training pool,
  - out-of-fold depth bands for the training features,
  - global colour combined with fog bands,
  - a threshold chosen for stability over three case samples.
- Tried and not selected: a "render all candidates and pick the closest" controller (92.4 % in cross validation) and a smaller log epsilon for dark scenes (no gain).
- Unseen test worlds: harbor, snow pass, mine.

| | Previous | Stage 5 |
|---|---:|---:|
| Tone, same-world reference | 85.9 % | **98.2 %**, 0 wrong |
| Tone, different-world reference | 73.7 % (4 wrong) | 76.7 % (5 wrong) |
| Depth band accuracy | 0.731 | **0.867** |
| Depth band IoU | 0.571 | **0.754** |
| Surface class IoU | 0.786 | 0.752 |

- Tone correction with a same-world reference: **accepted.**
- Depth and class head: **rejected** under its own criterion (+3 points on both class IoU and depth accuracy). Depth improved a lot, but class IoU fell in the mine world, where the rock walls are labelled "structure" while similar rocks in the training data are "prop". Neither the labels nor the criterion were changed after the test.

## Next steps
- Use function-based surface labels that are consistent across all worlds, then measure stage 1 again on fresh worlds.
- Validate on real game footage and with human preference judgements.
- Develop a different-world reference mode that only gives advice and leaves every step to user approval.
