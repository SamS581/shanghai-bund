# CP1366 — actual linear-guide validation diagnostic (no selection)

A bounded actual Cycles 4.3.2 render used the existing CP1309 integrated fourth-region river walking-eye recipe, 768×512, 24 samples and the ten exact existing layer audit checks. The actual run exited zero and reported raw PNG and three 32-bit EXR exports at 79.26 seconds render time; PFM reads were finite, unchanged, and bottom-up. No geometry, material, light, occupancy, sample-count or camera adjustment was requested. The frozen guide gate was deliberately strict.

| Actual exported pass | Minimum | Maximum | Gate |
| --- | ---: | ---: | --- |
| Linear beauty | 0 | 2.51234055 | Pass |
| Linear denoising albedo | 0.00265988 | 2.59840369 | **Fail** (maximum allowed 1.05) |
| Linear denoising normal | -0.99991894 | 0.99998903 | Pass |

Normal norm maximum 1.00000048; 70.6973% nonzero norm above 0.5; zero invalid component or norm pixels. The actual guide export reported allGuidesValid=false. The standalone official Open Image Denoise 2.5.1 CPU filter therefore was **not run**; the digest-verified Apache-2.0 distribution and independent exact tone-map/frozen edge/noise evaluation scripts were prepared but no denoised output exists. No arbitrary clamp, normal synthesis, or fallback filter was performed.

The cloud scratch then reset before private raw image/EXR/PFM upload and before raw equality or invalid-region analysis could be completed. These numeric actual log results remain recorded; the individual raw files from this run are unavailable and independently unverified after reset. The compact frozen prep was privately backed up and checksum-restored; the existing CP1309 physical scene and previously verified CP1363 replay restart manifest are intact. No raw-pixel equality claim applies to this lost run. Existing selected scene unchanged; no visual-quality, accuracy, runtime, or photorealism improvement is claimed. Do not rerun expensive invalid guides without a justified physically valid strategy.

Public repository contains code and aggregate metrics only. Images, private calibrations, exact frozen masks and owner-only archive identifiers are intentionally excluded.
