# Photorealism status — checkpoint 0.65

## Target
A browser-playable, lifelike 3D environment along the actual Bund, with a continuous approximately 490 m pedestrian route, free head rotation toward both the historic Bund and Pudong skyline, plausible close-range geometry and lighting, and no obvious texture stretching, missing walls or generic building proxies during normal camera movement.

## What is currently verified
- The geographic shoreline, walkable corridor and building footprints use public geodata. The 490 m main route, 122 m north deck, separate close-up/flower-wall areas, day/night and photographic skyline modes play offline.
- Three connected March 2026 street-side capture blocks provide 136 unique registered cameras and a corrected 338 m capture corridor. The footage is mainly at the **street-facing side**, not a complete promenade capture.
- Six additional local stereo selections extend the corrected video mesh study to 22 source views and add 332,637 triangles. Depth-tested neighbor-photo blending works where source views agree; holes/overlap remain.
- The local 2018 panorama is high-resolution, about 7 m diameter with analytic paving, estimated vertical foreground surfaces, and inferred remaining depth. It is the closest current local appearance to the target, but cannot demonstrate full volumetric coverage.
- Numerous individual historic façades have licensed recent photographs attached to modeled geometry. Several actual night illumination photographs are integrated. The real HSBC lions have separate reconstructed 3D surfaces.
- The mapped architecture and skyline positions are recognizable but some building sides, close streetscape detail and roof geometry are approximate. Distant photographic skyline methods are view-limited hybrids. Historic captured lighting and people are not live/current conditions.

- Real-person-height waterfront photographs from 2015 provide a rectified tile/band material and distinct modeled canted railing and lantern profile. Fixture spacing is estimated and repeatable, not surveyed.

- Nine actual waterfront photo cameras from September 2015 register at 0.312 px reprojection error over 374 m of inferred longitudinal span. Five stereo sweeps recover actual wall depth over 42–60% of selected static pixels; 0.54–0.95% median same-source sparse comparison error. This is dated and incomplete, not a survey. Bank of China’s upper tower now uses two fitted wall planes and actual side/front photo material; other dimensions remain estimates.

- The formerly flat northern deck now has seven physical stair rises, approximate 1.05 m elevation and divider collision. The 198.9 m Bund Center is a modeled tiered landmark at its mapped footprint with actual shaft detail.

- Generic real-rig animation adds walkers rather than frozen models. Ten local ground texture tiles show approximately 246 m² of visible photographic pavement; these are optional because the source capture is dated, coverage is incomplete and alignment is approximate.

- A photo-informed modeled 240 m planter belt uses actual cropped stone, grass and leaf appearances. Narrow mapped sections exclude obstructive fixtures and the plaza walk respects planter collision. The placement and seasonal planting are estimates.

- Six reusable 2022 daylight pictures yielded three registered views, 309 points and 0.180 px mean reprojection error; the geographic fit was rejected due to unphysical elevations. The 2022 sources still improve the authored southern seating, foliage and lamps and the mapped Gutzlaff Tower. No metric surface from the rejected fit is shipped.

- Daylight Customs House now uses actual clock images on circular 5.4 m faces, and the HSBC octagonal drum and dome use real 2022 source materials and a contemporary documented total height. Both remain partially authored geometry.

## Primary realism blockers
1. **Continuous source coverage:** adjacent, overlapping high-resolution capture from the pedestrian promenade, in both directions, is not yet available. Street-side video omits much of the walk's near-field view. Single-view depth and sparse internet photographs cannot recover hidden surfaces.
2. **True multi-view surface representation:** the current calibrated mesh fragments have incomplete occlusion coverage and visible registration conflicts. Simple surfel fusion was tested and rejected for visual quality; depth-checked color blending improves coverage locally but cannot resolve absent geometry.
3. **Geometry validation:** current absolute alignment uses approximate map control, not a survey. Holdout reprojection and distance agreement within the same video measure calibration consistency, not true independent geographic accuracy.
4. **Runtime:** the compact browser build is practical offline, but a future continuous detailed captured scene will require tiled asset streaming/LOD. A high-quality multi-view radiance-field or Gaussian-splat training pipeline is more practical on a GPU than the current CPU-only development environment.

## Next highest-leverage work
- Obtain reusable continuous pedestrian-level capture covering the actual north/south route. Prioritize overlapping moving imagery and both facing directions over additional isolated pictures. Record source licenses and capture dates.
- Acquire or reconstruct a small contiguous **ground-truth-quality** local section first; compare against held-out photos and translated views rather than only matching a source-camera image.
- Use calibrated positions for view-dependent radiance/mesh optimization, recover occlusion layers, and align to mapped navigation and collision geometry. Benchmark image accuracy, temporal stability, coverage, and browser performance, then expand along contiguous chunks.
- Keep the existing offline mapped walkthrough as the fallback while replacing approximate surfaces only when the captured version is visibly and geometrically superior.

A source-discovery lead for the next reconstruction pass is [Globitap's July 2026 walk](https://www.youtube.com/watch?v=gVk2mBVrzqo). Its published description explicitly states CC BY-SA and lists the Bund segment from 28:01 to 29:25. Version and permissible acquisition route are not yet confirmed; the segment has not been retrieved or evaluated, and may be street-side rather than elevated waterfront. No use in the current build.

A genuinely lifelike 490 m scene remains the goal; neither the local photographic study nor the current mapped hybrid should be presented as the completed photorealistic reconstruction. Publicly licensed source imagery and available compute determine how far this can be achieved without a new acquisition.

## Session validation
The compact HTML ZIP preserves the mapped 490 m route, north deck, photographic skyline, local photographic plaza and both lions; it excludes the bulky experimental street overlays. It remains below the 20 MiB attachment limit. Dedicated offline render checks cover the new railing, calibrated architecture, stairs, moving pedestrians, central and southern planting, signal tower and day landmarks. Direct navigation checks include 1,500 main-route steps, 1,400 north-deck steps, the seven individual stair rises and eight divider collision checks, plus 3,794 planter clearances and 58 blocked approaches. The compact day, wet night, and full-resolution local plaza regression passed as did the four final daylight landmark comparisons, the direct checked 54.86 m finial and four 5.4 m clock dials. The full Playwright suite was not rerun to completion in this session; targeted visual and geometric checks are the reported evidence.
