# Checkpoint 1273 — isolated middle-route analytic dusk sky

**Selection:** reject the present camera-plus-glossy world variant from the selected default. The prior physical scene and its world remain intact; the locally fitted sky gradient can be reconsidered with isolated camera-only and moving-view validation after coherent missing scenery.

The source fit used 66,780 training sky samples across 13 training photographs, and a directional polynomial encoded to linear sRGB. Independent source-only comparisons originally showed roughly 47–74% error reduction. The actual matched Blender test evaluated three entire withheld photos with the identical selected physical dusk base (without the rejected far ribbon or optional facade experiment), fixed camera, and 880 × 560/24-sample configuration. No direct diffuse lighting or water geometry changed, but the candidate affected camera and glossy ray appearance.

| View | Interior source-sky region RGB MAE reduction | All building region RGB MAE reduction | Whole-frame RGB MAE reduction |
|---|---:|---:|---:|
| A | 53.00% | -1.79% | 8.31% |
| B | 54.71% | -4.89% | 5.62% |
| C | 27.03% | -6.78% | -0.51% |

Each interior sky mask excluded source-labelled boundaries with four-pixel erosion and included 180,061–191,656 pixels; metric decisions use precisely these fixed source masks. The recovered blue-to-warm dusk gradient is visually closer in the upper sky, but the warm horizon exaggerates existing gaps in the skyline and the glossy variant worsens building-region agreement. The water and far-bank architecture remain conspicuously unrealistic. Keep the prior established default rather than select this partial metric gain. Next priority is individual measured missing left skyline structures with wider-baseline source triangulation; no additional ribbon extrapolation.

Private photographs, source derivative proof and storage references are not committed publicly.
