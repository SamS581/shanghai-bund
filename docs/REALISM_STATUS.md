# Shanghai Bund — realism status (24 December 2026)

## Intended final experience
One freely walkable, near-lifelike reconstruction of the approximately 490 m waterfront, with recognizable historic Bund façades and Pudong skyline, supported daytime and nighttime appearance, and credible close pedestrian-scale detail. The curved path currently follows 144 calibrated training camera positions; the selected route has approximately 495.8 m longitudinal coverage and 513.7 m actual along-path distance. This is an incomplete reconstruction preview, not a finished photorealistic experience.

## Current quality approach
- Original-resolution, privacy-blurred 2026 Mapillary panoramas with calibrated cameras, distinct whole-photo training/holdout roles, static multi-view stereo and region-specific native Gaussian optimization.
- A shared, independently trained far skyline; streamed route-local near fields with disjoint longitudinal tile ownership, stable actual reconstructed paving, estimated yet navigable railing/lamps, actual training-derived foliage materials.
- Depth-constrained local east/west photo surfaces use the actual calibrated source photo only where projected depth/color support agrees. No complete photo is used as a fixed billboard in the default walkthrough.
- World-registered historic facade textures with bounded stereo relief; conditional removal of older overlapping splats only in supported facade areas during dusk. Day/night counterparts with verified local registration are separate. Unknown alpha remains empty.
- Dusk is the only full-route capture time. Day and night combine actual local licensed capture, actual owner-authorized image observations, other previously licensed architectural imagery, and explicitly inferred lighting/geometry outside observed data.

## Recent held-out evidence
| Checkpoint | Observation | Decision |
| --- | --- | --- |
| 242 | Actual 14 east/west held-out image comparisons improved by 3.0%/6.4% respectively; 62 offline checks, no network/errors. | Select edge-constrained east and multi-source west. |
| 243 | New unconstrained native skyline had actual dark artifacts despite a better isolated metric; actual lower terrace coverage mostly occluded. | Reject that skyline; preserve earlier field until corrected. |
| 244 | Training-only covariance and silhouette constraints remove large dark skyline artifacts. Seven east-facing integrated masks improve by 12.4% in actual browser frames (mean RGB error 0.107905 to 0.094492). | Select constrained dusk skyline. |
| 245 | Southern tile actual nine examples improve 0.96% aggregate, with remaining visible halo artifacts. Higher-resolution historic surfaces alone give a slight aggregate regression because existing splats obscure them. | Retain previous near-12; cautiously use actual lamp glass color profile. |
| 246 | Conditional facade-supported near-splat removal: seven west-facing static masks improve (0.142772 to 0.138283, 3.14%). Twenty offline browser frames passed, including return to unchanged near fields for other lighting modes. | Select conditional dusk facade correction. |
| 248 | Near-water color fit: 6/7 actual masks improve, mean RGB error 0.055698 to 0.050629. Real overcast sky as an alternate study matches all five source overcast holdouts considerably better than the clear-sky prior (0.379171 to 0.026409 for predefined sky region). | Select water fit and overcast day study; clear sky remains selectable. |
| 249 | Dedicated adaptive foliage field: isolated error decreased 3.1%, but integrated error increased 2.1%; added silhouette halos. | Reject candidate; keep previous tile. |
| 250 | Thirteen masks reproduce identical Gaussian parameters; three paired actual browser frames byte-identical, nine menu day/night/dusk views and keyboard movement passed, zero errors/network. | Select compact masks; ZIP 518,443,546 bytes (24.3% smaller). |

Scores are normalized RGB mean absolute error on explicit source-supported regions; they are not a percentage of photorealism. Matching held-out frames does not guarantee a physically correct reconstruction or seamless translated views. Direct views and actual keyboard navigation are tested separately. The strong skyline results are not a claim of lifelike foreground.

## Remaining visible limits and next work
1. Ghost splats and color smears remain around foliage, near the rail, pavement, occluded facade sections and skyline silhouettes. Native adaptive Gaussian training may improve texture but often grows unsupported shapes; training-only pruning and actual independent comparisons are essential before promotion. The dedicated foliage experiment increased coverage slightly but the initial composite error regressed. Large model count alone is not evidence of quality.
2. Water is a physically estimated plane with sampled photographic color, approximate animated ripples, and fitted reflection probes. Wave shape and moving vessels are not continuously reconstructed.
3. Lifelike people and independently moving objects cannot be reconstructed accurately from this static survey. The optional visitors are generic, licensed synthetic humans with modeled skeletal motion; they are not captured real people.
4. The daytime and nighttime cameras do not provide an independent complete 490 m survey. Actual owner-authorized and public local images improve color, facades and reflections only where geometrically supported. Regions beyond those views use approximate lighting. A complete matched daylight/night capture with overlapping, close baseline routes and genuine multi-angle object coverage would materially improve the attainable result.
5. To approach novel-view photorealism, increase effective coverage and geometry accuracy, especially near vegetation and complex occlusions. Use quality gates on whole-photo holdouts and walking-height translations, keep global field and local surface seams coherent, and prefer a better supported smaller region over indiscriminate model growth.

## Provenance and private deliverables
Mapillary capture is CC BY-SA 4.0, with source contributor attribution in scene manifests. Geographic footprint data is attributed to OpenStreetMap under ODbL. Source textures from other licensed photos retain repository provenance. Owner-authorized media is processed locally and stored only in private authorized deliverables; do not publish raw owner photographs or metadata, credentials, or private calibrated source archives. The offline HTML and tile folder are distributed as a private versioned archive and can be opened without network requests. Final release artifact URLs are delivered privately, not in this public codebase.
