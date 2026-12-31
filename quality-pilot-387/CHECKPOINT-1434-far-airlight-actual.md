# CP1434 — Actual far-architecture airlight comparison

The native exact wrapper census established 110 identical old day-blue depth-haze graph signatures across 137 materials, with no same-color near-miss. Scope was frozen to 81 wrappers used exclusively by 92 named distant architecture meshes. The other 29 were excluded (shared or ambiguous materials, foreground, ground, vegetation, shoreline, wake, and boats). No material clones, geometry changes, actual light additions or water changes. Existing source-conditioned dusk scene, sky world, camera, distance extinction and original physical shader paths preserved; only the identified final airlight color of already present camera/glossy wrappers changed in the separate candidate. Original daylight remains unchanged.

One whole independently held source pose was rendered twice, 1000×600, 24 samples, seed 0; 92.05s baseline and 97.77s candidate. Fixed camera, normalized complete material graph, geometry/assignment, world graph, lights, and original animation audit fields were identical, except mode and changed wrapper count 0 versus 81.

| Frozen source region | Pixels | Baseline RGB MAE | Candidate RGB MAE | Gain |
|---|---:|---:|---:|---:|
| Whole building mask | 60,207 | .169270 | .146845 | 13.25% |
| Open-water region | 130,962 | .157910 | .145890 | 7.61% |
| Eroded source-sky mask | 206,017 | .012202 | .011990 | 1.73% |

The source-sky A/B mean difference .000236 passes its .001 limit, but the fraction with difference >.025 was .003048, above the frozen .002 limit. Source-mask overlap with displaced native skyline may contribute; a future native visibility diagnosis is not grounds to retroactively pass this gate. Foreground source mask is approximate/diagnostic, not exact native object identity.

**Rejected; no selection.** The scene-wide comparison shifts the skyline away from the old blue cast, but now appears washed-out pink/gray, with insufficient natural illumination on actual building surfaces and still synthetic reflections. The whole second reserved photo qualified for the source-only airlight estimate but was not rendered for this rejected candidate. Do not promote based on pixel improvement, lower the sky gate, or claim lifelike scene-wide accuracy. Keep the original CP1424 and existing control. Future work should prioritize physically coherent illuminated architectural surfaces and realistic material detail rather than additional uniform haze recoloring. All actual raw images, exact scene/audit and source masks remain privately verified owner-only.
