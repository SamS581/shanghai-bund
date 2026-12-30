# CP1368 — actual independent q79 camera-only sky comparison

The exact recovered native dusk cache and CP1359 archived raw source-camera baseline were used. All 4,710 scene-object transforms/identities except the unchanged fixed camera setup, target geometry, camera position/rotation/lens/seed, exact original cull scope and Standard view transform were checked. Native geometry, lights, other objects and the original noncamera world branch remained unchanged. The actual candidate was rendered at 800×640 and 24 samples; exit zero, 45.14 s actual render+save.

Frozen whole-photo q79 source controls, established before the candidate:

| Metric | Result |
|---|---:|
| 100,498 selected core sky RGB MAE, prior | 0.03425099 |
| Candidate core sky MAE | 0.01389740 |
| Core RGB MAE reduction | **59.42%** |
| 112,074 fixed building pixel source MAE relative change | −0.0123% |
| 292,223 outside pixels mean RGB change | 0.000000085 |
| Outside fraction with >0.03 change | 0 |
| 138,172 horizon pixels mean RGB change | 0 |

All frozen quantitative gates pass. Visual review shows modest, smoother broad upper sky color correction, not new clouds or physical atmospheric radiometry; the lower horizon, buildings and water reflections are effectively unchanged. Unlike CP1273, no glossy branch is replaced. The near and distant architecture retains conspicuous geometric/textural gaps.

**Selection:** source-camera qualification only, candidate remains optional and does not change the current selected integrated scene. Next verify the exact CP1309 river walking-eye recorded geometry, illumination, source-scoped effect and outside/horizon controls. That eye pose has no independent photograph, so only isolation/perceived visual quality can be tested, not image-reference accuracy. No day/night, browser, full route or photorealism claim.

Exact private raw pair, source-derived mask and audit privately backed up; public aggregate and code only.
