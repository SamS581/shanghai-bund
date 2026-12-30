# CP1330 — fixed public identity and independent roof test

The two recurring northern towers are now identified as **Raffles City The Bund**, using the named OpenStreetMap footprints (ODbL, through Overture December 2026) and the [architect's project description](https://pcparch.com/work/raffles-city-the-bund) and [official investment announcement](https://www.gic.com.sg/newsroom/news/gic-enters-5050-jv-with-capitaland-rccip-iii-to-acquire-shanghais-tallest-twin-towers-for-rmb12-8b/), which specify twin 263 m towers. The official height is relative to local ground; our proxy ground is inferred from a bounded DSM-derived candidate and is **not a surveyed entrance elevation**. We did not fit the public footprint, height, camera, or geometry to photographs. Ten training traces preceded the freeze, then six wholly held photographs were independently traced before projected overlays were generated. No actual renderer test is claimed.

| Tower | Training median at 650 focal (px) | Held median | Held P90 | Held maximum | Maximum upward extrusion |
|---|---:|---:|---:|---:|---:|
| West | 5.31 | 4.88 | 7.54 | 9.31 | 1.47 |
| East | 5.14 | 4.66 | 6.93 | 7.32 | 1.04 |

Predeclared normalized gates: median ≤6 px, P90 ≤10 px, maximum ≤12 px, per-view median ≤8 px, upward intrusion ≤4 px. Both pass. The residual is visibly meaningful and does not establish exact facade geometry or absolute georegistration. The fixed roof test does not qualify the unseen podium, interior, or glazing. The bounded public building-part retrieval found no linked parts for either tower. The exact private source traces and candidate have been archived separately; no private imagery, camera poses, or source geometry is in this commit. The prior selected physical scene and optional CP1328 local building remain unchanged. Next: source-backed façade texture and native ground/occlusion gate, followed by actual comparisons only if physically supported.
