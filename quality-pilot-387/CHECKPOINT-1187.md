# Checkpoint 1187 — source-constrained northern skyline roof correction

The previous integrated day/dusk/night scenes were restored byte-for-byte before this test. A single mapped skyline proxy had a coherent higher roof in five training photos, after adjusting the camera alignment against separate architectural anchors. The isolated 16-vertex component is raised from 61.75 m by 24.64 m; the median fitted height scatter was 0.77 m. Its plan footprint, topology and selected materials are unchanged.

Two completely withheld source-camera comparisons were rendered at 900 by 360, 32 samples, using the same physical scene and camera:

| Test | Source RGB region MAE, prior → corrected height | Anchor-adjusted MAE, prior → corrected height |
| --- | --- | --- |
| Reserve A | 0.26423 → 0.26618 | 0.27474 → 0.26566 |
| Reserve B | 0.15289 → 0.12797 | 0.15195 → 0.09777 |

The raw first comparison slightly regresses (a bright foreground lamp also occludes part of that fixed crop); the independently anchor-adjusted errors improve 3.3% and 35.7%. Visual review confirms the roof reaches a more plausible height in both reserves, though the real curved/stepped outline and facade remain poorly represented by the block. The correction is a bounded physical mapped-geometry hypothesis, not a surveyed building. The candidate passed the actual 1.65 m translated dusk walking view and was applied consistently to day/dusk/night. The day and night saved variants were rendered and visually inspected at the same walking eye height; the night raw 48-sample result remains noisy, and the available Blender build lacks OpenImageDenoise.

Each saved mode retained 14 exact route/river mesh fingerprints and 540 identical local navigation/clearance probes across five phase samples, with no new obstructions. All three saved variants were independently rebuilt from compact binary deltas and compared byte-for-byte.

The source and derivative imagery, image coordinates, calibrated landmarks and packed scene remain private. Public code documents the test and integration only. The skyline shape, close scenery, lighting and materials remain far from lifelike realism. Next priorities: multi-reference depth support of the dense central city facade band, and the calibrated physical paving stripes on the corrected deck.
