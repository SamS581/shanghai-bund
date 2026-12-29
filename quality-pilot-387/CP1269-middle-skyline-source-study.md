# CP1269 — middle-route independent source reconstruction and visual gate

The restored base is the previously selected physical day/dusk/night scene, not a new interactive release. The source images and every recovered private archive were checksum verified. This checkpoint targets the still-empty, disconnected Pudong skyline visible around the middle of the 490 m west-bank promenade.

## Actual matched views

- Source data: 13 native training panoramas, 1,055 calibrated multiview tracks (median reprojection residual 0.519 px). The bounded local analysis retained 834 measured points, 10,106 interpolated grid vertices and 16,818 qualified triangles. Unknown texels remain transparent. There are 131,535 color-corroborated texture texels; other silhouette-only or anchor-color supports are explicitly separate.
- Three previously reserved whole-photo positions were chosen before comparisons. Each uses the actual fixed camera pose and identical 880 × 560, 24-sample Cycles settings, with no crowd; sixth-only scenic ribbon hidden in both variants, and all other prior physical geometry retained. The prior and candidate each rendered all three. Region masks use source semantics and projected geometry, not candidate appearance.
- Fixed projected building RGB MAE fell by 15.59%, 13.81%, and 11.87%; full building region MAE fell by 9.89%, 7.99%, and 7.02%. Upper sky change was negligible.
- A separate actual 768 × 512, 24-sample walking view at 1.65 m confirmed exact deck and center-forward clearance. All 132 locally placed static visitor instances used the 22 licensed scan prototypes and grounded with zero foot residual; all 33 center-forward probes passed. The middle grid was active and first/sixth absent; visible distant fragments confirm the visual problem at an ordinary translated walking viewpoint.
- **Visual decision: not selected by default.** The local grid adds visible right-bank detail but does not reliably connect the low far-bank buildings to their true base. In multiple actual images it creates isolated floating-looking facade fragments. Pixel error reduction does not override the realism gate. The skyline still looks distorted, water too smooth and some existing layers misaligned. Preserve the prior selected scene. The optional `BUND_MIDDLE_PUDONG=1` diagnostic is gated to the middle training-camera path interval only, and should not be treated as a seamless or playable scene improvement.

## Next specific improvements prepared, not yet actual-render selected

1. **Longer-range far-bank structure.** The middle local grid rejects tracks beyond 1.6 km by design, whereas the visually missing distant left skyline contains 147 usable far depth tracks in 26 horizontal range bins, with median range approximately 1.97 km. A continuous bounded vertical ribbon now uses that independently recovered depth profile and multiview source silhouette/color, not disconnected nearby facade triangles. Its 760 × 360 atlas has 34,654 corroborated texels plus 2,133 separately classified silhouette-supported fallback texels. Inspect the actual three previously reserved views before considering any selection. This is a scenic depth-varying approximation, not full surveyed buildings or day/night radiance.
2. **Regional dusk sky.** Fit a smooth analytical directional sky using 13 training images and 66,780 sky samples. Against the prior directional fit, representative whole-photo reserved sky color error is 47.25–74.20% lower across five independent source panoramas. This is a source-color preparation check, not an actual rendered improvement, measured lighting, or HDR map. Render the region-specific shader and compare water/sky separately before selection.

To use the next isolated trial after restoring verified private evidence and the physical dusk cache:

```bash
blender -b <private-integrated-static-cache.blend> -t 2 -P quality-pilot-387/render_signal_original_corridor_cached_middle_far_skyline_ab_2004.py -- 72 85 95
PYTHONPATH=<verified-opencv-runtime> python quality-pilot-387/evaluate_signal_original_corridor_middle_far_skyline_2004.py
```

The evaluator reuses the three already-generated prior actual image files; it compares the separate continuous far-ribbon hypothesis against the same baseline. The three middle-grid comparisons remain available separately. Render only the new candidate, retaining independent source references and raw images in the owner's private storage. If selected, next test combined right-grid/long-distance structure at translated 1.65 m walking viewpoints and verify scene boundaries. Do not extrapolate local dusk photographic materials to day or night, redistribute private source derivatives, or claim lifelike interactive quality until coherent geometry, illumination, vegetation, water, motion and runtime tests are complete.
