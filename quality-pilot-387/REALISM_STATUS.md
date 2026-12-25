# Shanghai Bund quality pilot: current direction

**Target:** one continuous ~490 m waterfront experience, freely walkable in the available promenade strip, with near-photographic realism in daytime and at night. The eventual delivery format is subordinate to scene quality.

This physical-scene quality pilot supersedes the earlier RGB-D/Gaussian walkthrough as the **quality experiment**, not as a completed interactive release. The existing standalone WebGL build remains the last verified interactive deliverable; the current Blender/Cycles physical scene has not been certified as a realtime experience.

## Scene and methodology

- Shared metric scene, mapped continuous promenade, modeled seawall/rail, physical paving, lamps, foliage, solid city geometry, authentic licensed static human scans, approximate ships, water, lighting.
- The primary public 360° dusk survey supplies calibrated original-resolution training images along a 495.8 m capture interval; 144 training camera positions and 28 entire held-out panoramas. Locally the source camera track spans only about 1.1 m laterally in a corridor about 6.4 m wide. The source cameras are higher than a normal pedestrian camera.
- The physical scene provides the foreground, stable collision-reference geometry, and all unobserved city fallback. Native texture transfer is gated by previously established physical visibility where available. It has substantial remaining visual defects.
- The latest experimental far-east dusk city renderer uses 2–4 nearby training photographs, projected onto a depth-varying local metric proxy constrained by cross-supported stereo. A robust source matte and existing solid geometry cover gaps where training photos are occluded. The optional river appearance blends actual observed source radiance over the physically shaded river; soft source reliability prevents large abrupt patch boundaries.
- This is explicitly a **view-dependent distant appearance layer**, not a global static photogrammetric city reconstruction. At far distances, the local camera spacing limits parallax error, while source resolution preserves real details. Unknown side/rear surfaces and other lighting conditions cannot be inferred accurately from this alone.

## What the recent experiments show

- Static multi-anchor photographic mesh (CP496): rejected because of pronounced horizontal stretching even where fixed-region RGB error improved.
- Independent dense bidirectional flow triangulation (CP497): 29,889 training depth samples had agreement across at least three baselines. This is cross-support, not a cadastral survey.
- Upright independent planar frontages (CP498): slight improvements in three of four withheld views, degraded northern view; not selected globally.
- Nearby two-source gated projection (CP500): four wholly withheld actual physical-scene renders reduced mean skyline-region RGB error by 53.2% versus the prior solid physical scene. This was a local experiment, not proof of an entire walk.
- Automated four-source projection and feathered observed water (CP502): two wholly withheld render comparisons reduced mean skyline-region error by 37.2% and mean fixed water-rectangle error by 19.3% versus their corresponding baselines. The weak reflection dynamics remain approximate.
- All training preparations and rendering avoid held-out photograph pixels. Whole-photo scores measure a limited region; actual visual coherence and translated eye-height views remain mandatory.

## Quality gate and remaining work

Do not report that the experience is lifelike or complete based on a region error score or one image. Evaluate east/west/longitudinal directions, walking-height translation, source-boundary continuity, day and night, complex foreground occlusion, water reflections and near material detail. The dominant remaining problem is coherent photorealistic **near scenery** (trees, foliage, rail fixtures, historic façades, crowds) across lateral movement. A wider or lower multi-view capture would be valuable. Dusk is the best-covered lighting mode; day/night observations are much sparser.

Recommended next quality work: test full-route local far appearance with stable transitions and real alternate-light sources; retain physically coherent foreground geometry/materials and rebuild its most visible near assets from adequate multi-view evidence. Then select an interactive renderer that preserves the validated quality and implements the mapped navigation/collision envelope. Do not regress the existing interactive build until the new experience is verified.

## Source / sharing notes

Source imagery from the Mapillary survey (andreymaznyak and filipb) is subject to CC BY-SA 4.0; map-derived data from OpenStreetMap is subject to ODbL. Actual human-scan models from HSRD-100/Digital Reality Lab are CC BY 4.0. Preserve detailed credits and license metadata. Owner-supplied original photographs and their derivatives are private; do not publish camera poses, original private imagery, derived private textures or credentials in the public GitHub repository. The actual private quality assets are retained separately.

## Offline render a station

The quality pilot is a reproducible offline Cycles scene, not the final realtime experience. With the retained private scene and route-source assets restored, render a walking-height view from the conservative path envelope:

```sh
blender -b quality-pilot-387/quality-pilot-535-diverse-selected.blend -t 8 \
  -P quality-pilot-387/render_route_quality_537.py -- 92.93 east dusk 0 896 32 route-smooth-virtual-water
```

Arguments: geographic local Z station (m), compass heading (east/west/north/south), lighting mode (day/dusk/night), lateral offset in meters, square output size, Cycles samples, and distant mode. Use `base` for the fixed physical scene or for day/night. The selected dusk distant quality option is `route-smooth-virtual-water`: four continuously tapered original source projections onto a viewer-local depth proxy, with existing solid fallback. Across six fully withheld actual views, mean skyline-region error fell 43.7% and fixed water-rectangle error fell 31.8% versus prior physical renders; all six improved in both. An actual 0.30 m eye-height test of the virtual depth mode reduced far-skyline color change by 25.2% at a nearest-source switch. The continuous weights were also audited across all 1,982 path-envelope samples. These are limited-region results, not a photorealism or realtime certification. All camera positions are constrained to the preliminary physical envelope. The source and scene data are intentionally private because they contain or reference owner-supplied photo derivatives; the repository contains code and aggregate verification.
