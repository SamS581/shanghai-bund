# Checkpoint 1181 — independent evidence for physical ground height

A training-only multi-view plane sweep reprojects seven original calibrated source panoramas over a 7 cm ground grid and 22 candidate elevations. Neutral, mutually agreeing and textured samples require at least three training cameras. There are 2,689 confident textured grid points; a robust plane has 779 inliers across a 15.82 × 9.80 m span with median residual 4.0 cm. Its estimated offset from the previously hidden navigation-ground plane is small at the patch center (−2.3 cm), with modest local slope variation. This is a photometric geometry estimate, not surveyed ground.

Two complete independently withheld photographs were evaluated at identical shared training-supported positions across all three candidate surfaces. Mean RGB reprojection error:

| Reserved view | Shared positions | Existing visible deck | Hidden ground plane | New estimated plane |
|---|---:|---:|---:|---:|
| 86 | 19,829 | .044016 | .035420 | .034887 |
| 88 | 6,836 | .063777 | .053639 | .054693 |

Both alternatives substantially outperform the current visible graded deck; the simpler hidden plane is competitive in both and better in the second. This provides independent support for an actual physical surface-height correction, rather than trying more appearance-only stripe adjustments. The estimate and hidden plane have not yet been rendered as new geometry; no selected scene change is claimed. Next, inspect the existing deck mesh and carefully test a bounded geometry correction with seam continuity, crowd grounding and walking clearance before selection. Distant facade acquisition is being optimized with target-mesh ray pretraversal plus exact whole-scene occlusion and resumable training-view checkpoints. No source pixels or private coordinate data published.