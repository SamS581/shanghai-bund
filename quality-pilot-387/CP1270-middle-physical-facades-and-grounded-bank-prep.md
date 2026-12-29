# CP1270 — stronger source-only middle skyline preparation

The previous independently verified actual checkpoint remains CP1269. The cloud executor reset during an unfinished subsequent render run. No new held-out actual images survived that run, so this checkpoint contains **no new actual-render quality assertion or selected scene change**. The exact CP1269 private source archive and five native/prepared source archives were recovered with matching recorded SHA-256 digests; all native ZIP CRCs and pose/manifest role sets checked. All 144 training and 28 reserved whole-photo source images remain disjoint.

## Four robust front-plane candidates

Four visible facade outlines were manually bounded in a training-only native anchor image. Robust vertical plane fits to calibrated multiview tracks then required at least ten inliers, sufficient vertical span and adequate color/outline consistency. Actual native texture reprojection uses only the 13 training cameras, with at least three independent color corroborations for strict texels. No holdout pixels are fitted.

| Candidate | Inlier tracks | Median plane residual | Strict source texture fraction |
| --- | ---: | ---: | ---: |
| Dark rectangular front | 28 | 3.06 m | 99.05% |
| Warm rectangular front | 17 | 2.81 m | 99.76% |
| Cream lower front | 19 | 2.30 m | 99.02% |
| Rose lower front | 14 | 2.31 m | 98.64% |

All four pass the preparation gates: 78 total inlier tracks and 361,192 strictly corroborated filtered texture pixels. The physical vertical planes are candidates, not surveyed surfaces, full buildings or a selected scene. Older unrelated city geometry remains unchanged; matching experimental grid alpha may be suppressed only in the corresponding marked source polygons. Source texture constraints support appearance, not true surface reflectance. The separately provided actual comparison scripts use previously reserved independent whole-photo positions and the same prior render baseline.

## Continuous distant bank with stricter ground-contact support

The CP1269 grid's distance restriction removes much of the far-bank profile. Its prepared v1 continuous-depth ribbon still has weak low-bank support, as building-only semantic gating does not include the observed vegetated and other static shoreline layers beneath the distant building fronts. The v2 candidate preserves the same 147 qualified calibrated far tracks and 26 depth bins (median distance approx. 1.97 km). It extends only the candidate ribbon into a narrowly bounded lower-height region, with source static-class/horizon gating and exclusion of water/boat/near-lamp labels. In that low band at least five agreeing source images are required for strict color and at least six for separately identified silhouette support. Unknowns remain transparent; no arbitrary opaque gap closure. Atlas resolution is 920 × 480 with 86,957 strictly supported texels, including 20,485 low-bank strict texels.

Normalized to the same inferred height range (−8.5…30 m), v1 vs v2 source-prepared alpha comparisons show:

- Visible low-band coverage: 7.44% → 87.12%.
- Horizontal columns with low-bank support: 19.87% → 95.76%.
- Longest unsupported horizontal column run: 51.97% → 2.93% of ribbon width.

This is a **training-source preparation coverage comparison**, not an actual render, surveyed shoreline structure, independently measured water level or proof that floating fragments are resolved. Independently evaluate projected source building regions and actual visual ground-contact continuity before selection. Higher-resolution texture counts are not directly comparable to previous atlas sizes.

## Next actual tests (only after restoring verified physical dusk cache)

1. Test v2 far-bank ribbon alone versus the already saved baseline, at the same three predeclared whole-photo holdouts:
```bash
blender -b <verified-private-integrated-dusk-cache.blend> -t 2 -P quality-pilot-387/render_signal_original_corridor_cached_middle_far_bank_skyline_v2_ab_2004.py -- 72 85 95
PYTHONPATH=<verified-opencv-runtime> python quality-pilot-387/evaluate_signal_original_corridor_middle_far_bank_skyline_v2_2004.py
```
2. Separately test four front planes against the identical prior scene with no new ribbon, and evaluate fixed individual projected building and all-building regions:
```bash
blender -b <verified-private-integrated-dusk-cache.blend> -t 2 -P quality-pilot-387/render_signal_original_corridor_cached_middle_tower_faces_ab_2004.py -- 72 85 95
PYTHONPATH=<verified-opencv-runtime> python quality-pilot-387/evaluate_signal_original_corridor_middle_tower_faces_2004.py
```
3. Select only improvements that pass both independent actual comparisons and visual coherence. Combine qualified geometry, test new source-direction analytical sky independently, then validate at translated 1.65 m eye positions. Never redistribute private source derivatives or infer day/night appearance from dusk photographs. Prior verified default remains unchanged until actual evidence supports selection.

The CP1270 compact source-only continuation archive and source-prep comparison proofs are private to the owner. No new original photo duplicates are stored in public GitHub or new backup archives.
