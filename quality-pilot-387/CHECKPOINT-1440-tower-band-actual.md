# CP1440 — Actual Shanghai Tower source-supported dark-band comparison

After recovering only the verified compact dusk baseline and frozen recipe following the cloud reset, one whole independent source camera was rendered twice at 1000×600, 24 samples, seed 0. Baseline actual took 92.85s, candidate actual 86.52s. The fixed physical source-support field attenuated only the existing named tower material image-color branches, adding no new emitters, changing no roughness, geometry, UV, light, world or water material. All baseline/candidate geometry, non-target material graph, original-target graph, world, lighting, camera and animation audit fields were identical except mode, exactly three modified consumer links and 15 new source-support nodes. The original source-dusk control and daylight remain intact.

| Frozen comparison | Baseline | Candidate | Source / gate |
|---|---:|---:|---:|
| Dark band/flank displayed luma ratio | 1.00913 | .78242 | .59662 |
| Dark-region RGB MAE (77px) | .24064 | .14175 | 41.09% reduction |
| Upper/lower flank mean A/B | — | .0000198 / 0 | ≤.005 |
| Eroded sky mean A/B (212,497 px) | — | 0 | ≤.0001 |
| Outside mean A/B (379,865px) | — | 5.16e−8 | ≤.0015 |
| Water mean A/B (146,000px) | — | 1.06e−6 | ≤.002 |

All strong-difference fractions in the protected sky, outside and water regions were zero. Relative ratio error decreased 54.96%, but the absolute residual .18581 exceeded the frozen .18 maximum. **Rejected; no selection, no threshold adjustment.** The source-supported dark feature is recognizable in the actual view and physically localized, but its isolated shape on the broadly flat-gray tower is still not a coherent full architectural appearance. The second held whole photo passed source/native support only and was not rendered after the actual gate failure. Retain the original scene and do not tune this candidate to the held result. Prioritize broader source-supported whole-glass/structure and authentic physical lighting/material detail. Exact private raw, audit, candidate scene and source proof remain owner-only.
