# Shanghai Bund — walkable digital twin

## Current project status (checkpoint 649)
**Target:** one continuous, lifelike or near-lifelike walk along the approximately 495.8 m captured Bund promenade, in daylight and at night. Realism is the priority; the final delivery engine and format are not yet selected.

| Branch of work | Status |
|---|---|
| Playable browser prototype | Last verified packaged preview: **v0.382**, checkpoint 382. It includes the full captured route, day/dusk/night, and optional visitors. The owner-authorized photo-derived assets are delivered separately and are not bundled with this public source checkout. This is not the final quality target. |
| Physical quality scene | Blender-based meter-scale solid geometry, source-informed surface maps, physically shaded foreground, water, lamps, foliage and distant architecture. This is an offline work-in-progress renderer, not a new released interactive build. |
| Verified actual comparisons | Checkpoint 644's local northern monument passed three reserved views. Checkpoint 647's southern canopy candidate lowered its predefined foliage-region error by 31.5% and whole-frame error by 7.1% in a withheld dusk view; small ground/static regressions remain. |
| Current texture candidate | Checkpoint 648 expanded northern facade training to 32 calibrated cameras. Its 88,870 newly covered low-alpha texels are provisional source evidence, not independent render improvement. Checkpoint 649 tightens the same-color-camera separation and source-border checks; actual render testing remains pending. |

The physical scene is visibly more coherent than the early warped photographic prototypes, but full scene-wide lifelike appearance is **not achieved**. Blended architecture, synthetic vegetation, material realism, lighting and occluded areas remain major challenges. Do not describe an experimental image or offline render as a completed playable experience.

The project preserves complete held-out camera sets and evaluates alternatives at the same independent poses, then at translated walking-height views. Public source, methods and aggregate measurements are kept separately from private original photographs and their derivatives. See [REALISM_STATUS.md](docs/REALISM_STATUS.md) for earlier coverage measurements and [the latest checkpoint notes](quality-pilot-387/checkpoint-649.md) for candidate validation status.

## Historical playable modes (checkpoint 99, v0.98)
- **Connected raised waterfront:** the existing geographically mapped 490 m route, stairs, terrace, wall and planter studies.
- **2026 coherent 35 m pilot:** ten original-resolution 2026 captures, measured multi-view depth and fused static landscape, regularized pavement and modeled fixtures. Three complete camera positions withheld for test. Toggle Raw RGB-D or measured-only and capture height vs 1.68 m eye height. Coherence improves motion stability but raw has lower held-out pixel error; neither is lifelike.
- **2026 photographic corridor:** five actual 360° pedestrian captures, depth-tested appearance and a shared measured pavement study, bounded to roughly 12 m. Near objects and moving visitors still warp; this is not a complete geometric reconstruction.
- **2026 multi-view architecture:** independently measured static spherical stereo patches, with unobserved gaps retained.
- **2025 multi-view skyline:** actual owner-authorized static architectural imagery projected onto depth-compatible physical city meshes.
- **2025 photo-surface skyline:** five geographically positioned image-conditioned depth surfaces; measured cells plus explicitly inferred fill. The original skyline and map-only modes remain available.
- Run `npm run build` for the full edit-friendly web build, or `npm run preview:portable` for one offline HTML. The compact artifact uses a 4096-pixel 2018 local panorama; the full build retains the 8192-pixel asset.

**Realism status:** Experimental. Full lifelike appearance from all positions and angles is not achieved. See [REALISM_STATUS.md](docs/REALISM_STATUS.md) for measurement coverage and limitations. Original owner media and complete EXIF are kept private.

## Original objective and initial engineering approach (historical)
The earliest milestone was a first-person browser experience along an initial 300–500 m section of the Bund, with recognizable historic facades and geographically accurate views across the Huangpu River to Pudong. The original plan evaluated licensed captured geometry and Gaussian splats in a local metric coordinate frame before committing to a hybrid renderer. The current higher-quality work instead tests solid, photogrammetry-informed PBR geometry and retains learned or projected appearance only where independent evidence supports it. The initial browser/daylight-first constraint has been superseded by the day/night quality-first target above.

## Research gates
- Identify legally redistributable Shanghai imagery, geometry and elevation data; record source, license, attribution and coverage before importing any asset.
- Compare captured splats, textured photogrammetry and authored PBR meshes against matched reference viewpoints.
- Verify shoreline geometry, promenade elevation, building positions and skyline angular alignment.
- Evaluate browser memory, GPU frame time, load time and visual artifacts on representative hardware.

## Acceptance criteria
- Continuous walkable shoreline with eye-height camera, collision boundaries and mouse-look.
- Recognizable historic buildings and Pudong landmarks, correctly placed and scaled.
- Convincing water, reflections, shadows, materials and atmosphere.
- Target 60 FPS on capable desktop hardware; report measured hardware and settings rather than claiming unmeasured performance.
- No unlicensed assets or undisclosed placeholder geometry in a release presented as photorealistic.

## Early prototype status (historical)
The foundational WebGL renderer, mapped shoreline, building massing and architectural material study were implemented. Geometry was approximate; asset coverage and matched-view validation remained key feasibility gates.

## Prototype 0.1 — development checkpoint
\`npm ci\`, then \`npm run dev\`. Open the printed local URL. Click Explore to lock the mouse; WASD/arrow keys move, Shift runs, Esc releases. East/west buttons orient the camera. The 360 m route and rail collision are **illustrative**, not surveyed. This is an authored Three.js/WebGL study, not a photographic reconstruction. 
\`npm run build\` builds the static application. \`npx playwright install chromium --only-shell\` installs the test browser; \`npm test\` checks navigation and browser rendering. 

## Prototype 0.2 — geospatial massing
The route now follows the mapped Huangpu shoreline for approximately 400 m. Both banks and 129 building footprints (in v0.2) come from OpenStreetMap; the principal Pudong towers have distinct authored silhouettes. Building heights not explicitly provided by the source are estimates, and facade materials, precise elevations and landmark architectural details remain approximations. See [data provenance and license](data/README.md). No third-party photography or scan has been imported.

## Prototype 0.3 — detail and physically based surfaces
Three authored landmark facade studies now use separate physical geometry for windows, columns, pediments, clock dials and roof details. Granite pavement, asphalt and sandstone use CC0 photoscanned diffuse, normal and roughness maps; trees, planters and lamps provide foreground scale. This remains a reconstruction study, not an archival photograph or completed photorealistic twin. Low-quality mode is available via `?quality=low`; `?capture=1` is a deterministic low-quality test view, not a performance benchmark.

## Prototype 0.4 — camera-alignment studies
The [reference-camera protocol](docs/REFERENCE_VIEWS.md) adds two CC0 photo comparison viewpoints and a reproducible calibration script. The east-bank low-rise context has been populated with additional mapped footprints, with missing heights explicitly estimated. The Pearl axis has been corrected using a separate geographical point. Water reflection has been softened to better approximate the turbid river.

## Prototype 0.5 — experimental photo-assisted surfaces
Enable **Photo detail** or open `?photo=1` to project the two licensed, masked reference photographs onto the actual 3D mesh surfaces. This does not replace the scene with a flat photo; camera movement and depth remain three-dimensional. The projection fades away as the player moves beyond 145 m from each capture position. For direct comparison, open `?reference=pudong&photo=1` or `?reference=bund&photo=1`. It is deliberately optional: baked lighting, inaccurate silhouettes and occlusions can produce texture misalignment. The standard PBR scene remains available.

## Prototype 0.6 — independent height refinement
A [clipped 10 m observational height estimate](data/HEIGHTS.md), sourced from CC BY 4.0 CNBH-10m data and stored independently of the OSM database, replaces 92 prior default heights. Six additional individually verified high-rise heights and distinct tower/podium geometry improve the Pudong context. The raster has a low maximum in this crop (~41 m), so skyscrapers depend on published building-specific heights. Photographic projection remains optional.

## Prototype 0.7 — live street and river
The street study now uses photoscanned bark and leaf-card detail rather than geometric green blobs, plus author-created moving road vehicles and passenger ferries. Instancing reuses plant and car-part geometry, with no mapping or route claim for individual vehicles or trees. The animation provides scale and motion, not a traffic simulation or reconstruction of actual people and vehicles.

A lightweight photoscanned overcast sky provides image-based environmental lighting and a real sky backdrop. `?weather=clear` restores the original procedural sky. Use `?capture=1&quality=high` for a deterministic frame at full quality; this remains a screenshot mode, not an FPS benchmark.

## Prototype 0.8 — adaptive rendering and profiling
[Performance notes and reproducible benchmark](docs/PERFORMANCE.md): reflection reuse, frustum-cullable vegetation batches, adaptive scaling and local shadow-update pacing. Short low-quality software-renderer frame samples improved from 63.4 ms median to 34.6 ms; this is not a hardware FPS claim. The runtime HUD measures actual elapsed time, not simulation time.

## Prototype 0.9 — night study
Select **Switch to night** or `?weather=night` for an interactive evening waterfront: location-captured night HDR environment lighting, sky color derived from the real HDR, illuminated building windows and iconic colored tower accents, warm promenade lamps, and reflected lights on moving water. Auto/high quality supports bloom; low keeps a simpler emission-only path. Night lighting is an authored approximation and the daytime photo projection is disabled at night to avoid combining mismatched lighting conditions.

## Prototype 0.10 — interactive preview and visitors
The promenade includes stationary synthetic 3D visitors on the edges of the walking zone (four CC0 figures, simplified and spatially instanced). A pair of scenic viewpoints places the viewer near the most useful photo-aligned camera positions; both are still inside the walkable region. The in-play UI can hide the title and controls for an unobstructed view. This remains a work-in-progress reconstruction, **not a completed photorealistic replica**.

### Portable offline preview
`npm ci && npm run portable` builds `dist/shanghai-bund-portable.html`, a self-contained local HTML with all assets and code embedded. Download/open that single file in Chrome or Edge; no server, plugins, or internet are required. Select Explore to enter first-person controls, WASD/arrow keys to walk, mouse to look, Esc to leave mouse lock. North/South viewpoint buttons help you find the most useful views. Optional Photo detail (day) and night toggles change the rendering mode. The standard Vite project is still the editable source of truth.

`npm run portable && CHROMIUM_PATH=/path/to/chromium node scripts/verify_portable.mjs` checks the actual file:// demo in a browser, both view directions, navigation, photo and night mode, visitors and absence of network fetches. For the default Playwright browser omit CHROMIUM_PATH.

## Prototype 0.11 — fixed photographic facades
Three west-bank landmark photo studies use rectified, licensed CC BY-SA facade images as local material maps on actual building faces. Unlike experimental view-dependent projection, these textures stay attached to each wall as the viewer walks. The source photographs, changes and derivative licenses are listed in [assets](docs/ASSETS.md); attribution appears directly within the app and portable demo. This improves architectural detail without claiming survey-level geometry or removing photographic shadows and occlusions. Disable with `?facades=off` to compare the underlying authored mats.

## Prototype 0.12 — mapped promenade and roadway
The actual OpenStreetMap pedestrian multipolygon replaces the constant-width walkway assumption. The modeled plaza now widens and narrows according to its mapped outline, and the 400 m walkable band follows the river-facing intervals after subtracting mapped inner rings. The boulevard, curbs, vegetation, lights, traffic and railing-edge visitors follow separate mapped road/promenade lines rather than offsets from a fictional straight roadway. Exact elevation and fixture positions remain approximations. Walking at corridor narrowings stops at the boundary rather than snapping the user sideways.

## Prototype 0.13 — independent skyline validation
A new July 2026 comparison camera is fitted using three tower tips, then evaluated against two excluded sphere centers (10.81 px RMSE at 960 × 720). It is not a whole-image metric. See [reference method](docs/REFERENCE_VIEWS.md) and [captured reconstruction plan and source audit](docs/RECONSTRUCTION_NEXT.md). Try `?reference=july2026` to inspect this camera in the browser without the optional photograph projection.

## Prototype 0.14 — foreground photo study
Updated the waterfront railing, stone piers, river-edge lamps and paving bands to more closely resemble the observed promenade in a 2019 reference photograph. These are authored, photo-informed estimated details rather than measured or scanned fixtures. See [assets](docs/ASSETS.md).

## Prototype 0.15 — skyline profiles and surface response
Shanghai Tower now has a twisting rounded-triangular rather than circular shell. The Shanghai World Financial Center aperture orientation and facade mapping were refined from matched-view comparison, curtain-wall materials vary across secondary towers, and daylight river reflections are reduced to better resemble its turbid appearance. These are photo-informed authored adjustments, not measured facade geometry or water optics.

## Prototype 0.16 — recognizable east-bank foreground
Custom riverfront geometry distinguishes the Museum of Art Pudong, its two glass halls, the International Convention Center's two globe structures and the mall's glass frontage from generic footprint massing. See [source notes](docs/ASSETS.md).

## Prototype 0.17 — sunny daylight
Choose Sunny daylight to display a separate CC0 photographed sky and lighting environment, with a directional light estimated from the source. Overcast and night remain available. `?weather=sunny` enables the same mode on comparison cameras. This is an illustrative weather option, not the original capture's measured atmospheric condition.

## Prototype 0.18 — much denser mapped city context
The city now has 535 additional building footprint records from Overture's December 2026 release, of which 178 are satellite-derived records. Existing landmark and promenade data take precedence. The source data, overlap filtering and licenses are documented in [geographic data](data/README.md). Heights remain tagged or estimated rather than surveyed.

The offline builder now inserts minified modules with callback replacements (avoiding accidental expansion of JavaScript dollar-token sequences). The expanded build's embedded module was additionally checked for valid ECMAScript syntax before browser verification.

## Prototype 0.19 — spatially culled context meshes
An optional `?contextTiles=1` mode groups the expanded context buildings into 240 m spatial tiles by material and shore. The measured tradeoff was fewer triangles but increased draw calls; the default bank-wide batches remain in place pending hardware testing. Map data and collision rules are unchanged. See [performance notes](docs/PERFORMANCE.md).

## Prototype 0.20 — less repetitive water normals
A tileable 26-mode directional wave slope field replaces the two sinusoidal inputs, retaining the animated water shader while reducing repeated bands. The water appearance remains an authored study, not a physical Huangpu hydrodynamics simulation.

The small original Overture bbox clip is also preserved with its source attribution and checksum, allowing offline regeneration of the 535-record filtered context even after the provider's release expires.

## Checkpoint 0.21 — measured multi-view overlap
A real-photography experiment found 279 robust fundamental-matrix correspondences between two 2024 skyline viewpoints, triangulating 203 sparse positive-depth points under approximate intrinsics. Three views are insufficient for a true walkable capture. The app remains v0.20; see [method, results and limitations](docs/RECONSTRUCTION_NEXT.md).

## Checkpoint 0.23 — depth-tested photo projection
Photo mode now builds a depth map from each photographic camera once at activation, and uses a surface-facing check plus metric depth tolerance to reject projection onto hidden or back-facing city geometry. The original projection is available for controlled comparison via `?photo=1&photoOcclusion=off`. This reduces geometric leakage, but cannot fix incorrectly aligned silhouettes or recover unseen surfaces. Verified actual offline screenshots from both playable viewpoints with mask enabled and disabled; no browser or shader errors.

## Checkpoint 0.24 — three additional historic landmark textures
The China Merchants Steam Navigation Company, Great Northern Telegraph and Bank of China buildings now have unique, photo-derived wall textures and photo-informed roof forms. The Bank of China height follows its owner's historical 227 ft specification rather than the former crude floor estimate. Masked street furniture is removed or filled from corresponding facade regions. Fixed-photo materials are protected from camera-dependent projection, so the actual wall detail remains stable as the user moves.

## Checkpoint 0.25 — first real photograph-derived building surface
A CPU COLMAP reconstruction of four CC BY 4.0 night photographs recovered 4,631 3D points and registered all four cameras. Approximate geographic alignment and sparse filtered triangulation produce an actual 5,821-triangle textured facade patch. Select **Captured night facade** to inspect this explicitly experimental partial reconstruction from the walkable path. The ordinary authored day/night view remains available. See [method and limitations](docs/RECONSTRUCTION_NEXT.md).

## Checkpoint 0.26 — regularized captured relief
A 32,046-triangle coherent facade relief interpolates measured depth from the sparse reconstruction and uses a planar fallback where capture support is weak. The same actual registered night photograph is mapped to the reconstructed surface. This reduces gaps while making estimated areas explicit in the documented confidence layer. Use `captureRaw=1` to see the prior incomplete sparse patch.

## Checkpoint 0.27 — longer route and captured nighttime appearance
The continuous mapped waterfront corridor now extends to 490 m, including a walkable close-up vantage for the captured Telegraph facade. Two fixed nighttime wall textures use actual licensed illuminated photographs of the Telegraph and Bank of China buildings; occluded areas are explicitly approximate fills. Mapped plaza inner rings have textured paving rather than flat-colored strips. This is still estimated night lighting and geometry, not a fully captured street.

## Checkpoint 0.28 — single-photograph depth reconstruction
Select **Photographic depth study** to see a separate, locally navigable 2018 night capture. Eight overlapping perspective views extracted from the real CC0 equirectangular photo are processed using Depth Anything V2 Small, calibrated against an estimated ground plane and distant-skyline distances, then fused into a 1024 × 512 depth map. A 262,144-triangle texture-mapped spherical-depth mesh permits up to 1.5 m of 3D translation with real parallax; it is not just a rigid panorama. Occlusions, people and thin structures distort when moving, and the source position is outside the mapped 490 m corridor. This is a local image-based rendering experiment, not a measured 3D reconstruction or a replacement for the full route. See [reconstruction notes](docs/RECONSTRUCTION_NEXT.md).

## Checkpoint 0.29 — dense multi-view facade depth and closer pedestrian viewpoints
A CPU plane sweep over 81 candidate depths and a 588 × 438 facade grid produces a 127,748-triangle relief using the four registered photographs. Confidence is high enough for approximately half of the sampled grid under a heuristic score; unsupported regions retain the regularized sparse fallback. The separate **Dense captured facade** option starts at the nearby modeled sidewalk, and **Explore plaza and sidewalk** permits walking within additional pedestrian intervals while excluding mapped inner rings. This improves the visible facade but adjacent buildings are still approximations. Roadside edges are modeled, not surveyed.

## Checkpoint 0.30 — distant photographic skyline study
Select **Photographic skyline study** to try a different distant-city rendering method. A high-resolution, licensed April 2026 photo supplies the actual skyline appearance, while geographic footprint intersections and identified landmarks estimate depth. The renderer offers a 21-layer parallax proxy near its capture position; at larger translations it smoothly reduces inter-building parallax into a single geographically located distant surface to avoid showing unknown hidden areas. It is an explicit visual LOD and **not a true volumetric skyline reconstruction**. The original 3D city remains the default. The full walking route, foreground geometry, river and navigation continue to be real 3D in both modes.

## Checkpoint 0.31 — seven additional historic fronts
Seven distinct historic buildings now have actual perspective-corrected May 2025 photographs and wall-specific geometric profiles: Bank of Communications, Russo-Chinese Bank, Bank of Taiwan, North China Daily News, Chartered Bank, Palace Hotel and Yokohama Specie Bank. Photographs remain fixed on their local 3D surfaces as the viewer moves. Approximate shallow column and cornice relief and authored crowns replace uniform facade boxes; these are photo-informed approximations, not surveyed geometry. Night retains the authored materials when no corresponding night photograph exists.

## Checkpoint 0.32 — actual photographic night skyline
The photographic skyline option also works with night weather. Eighteen depth-separated layers from a licensed April 2026 image capture the illuminated towers, glass facades and waterfront; a projective correction reduces camera keystone, and a sky-color gradient is estimated from the source. The existing real-time water reflects these surfaces. As with the daytime LOD, unobserved sides and wide-baseline disocclusions are not recovered; the original modeled city is available.

## Checkpoint 0.33 — promenade material and low terrace study
The photo-informed foreground now uses a lighter, warmer granite tone, an actual stone sample from the licensed 2019 walkway image, contact shadows at the river railing, and eleven stepped platform levels within four mapped inner-ring regions. Fourteen additional trees and planted strips establish scale. These low platform forms approximate the photographed promenade architecture; the mapped rings do not identify exact current stairs or elevations. They remain inside already excluded inner rings, and the default walking limits are unchanged. Set `streetscape=off` for the previous material/terrain study.

## Checkpoint 0.34 — street life and one photographed side wall
Added a partial photographed south-facing wall of the Bank of Taiwan, sculpted generic sedan body profiles with windows/wheels/lights, and denser visitor placement. At distance, daytime visitors use three small licensed photographic cutouts as an appearance LOD; approaching them switches to existing 3D models, so they are not flat sprites up close. The figures are illustrative static crowds, not tracked people or exact current human positions. `photoCrowd=off` restores exclusive 3D visitor geometry.

## Checkpoint 0.35 — dense multi-view neural geometry
A local CPU run of Apache-2.0 Depth Anything 3 Small jointly estimates depth and camera poses from five real May 2025 Bund photographs. Select **Neural 3D row study** to inspect four geographically aligned textured depth meshes from the captured and nearby translated viewpoints. The three fitted facades have 2.49 m anchor RMSE; the excluded Palace Hotel showed 19.08 m median discrepancy, so this is not survey-grade registration. Fusing the raw estimates remains visibly imperfect. Select **Neural facade relief** on the mapped route to try constrained depth residuals on three actual wall textures, rather than using the raw network shape wholesale. The regular mapped photo walls remain available.

## Checkpoint 0.36 — measured-from-photographs skyline disparity
The **Stereo skyline study** uses a second photograph taken in July 2026, a fitted 91 m camera baseline and 101 inverse-depth hypotheses. The two views contain 107 matched features; the fitted epipolar median on 27 held-back matches is 0.063 px at 960 px width (not an independent spatial accuracy measurement). Strong dense agreement occurs on 63.9% of the masked city pixels; a conservative geographic consistency filter directly accepts 33.6%, using regularized region estimates or mapped fallback for the rest. The layered appearance mode uses those corrected region distances. Add `skylineStereoRaw=1&skylineStereo=1&skylineCapture=1` to inspect actual calibrated per-pixel depth geometry without the wide-baseline layer LOD. The raw mode can exhibit occlusion holes and incorrect distant geometry. As before, a complete true volumetric skyline remains unresolved.

## Checkpoint 0.37 — second sunny capture with reverse stereo
Select **July sunny stereo skyline** to view the alternative July 2026 photograph on a calibrated per-pixel depth surface, with a source-matched sky palette and sunny lighting. Reverse plane sweep directly supports 34.0% of the visible masked city pixels under the conservative consistency filter; the others retain the reconstructed April/geographic depth prior. Near the July viewpoint the actual depth values govern parallax. Farther along the route the mesh progressively converges to a distant plane, reducing disocclusions and maintaining the source silhouette. This is an appearance study with actual cross-view matching, not a complete reconstruction of hidden surfaces or a seamless change between photographic dates.

## Checkpoint 0.38 — captured Customs House entrance
The original uploader's March 2026 video has a confirmed Creative Commons Attribution license. The three visible Customs House entry bays, fluted columns and pavement now use cropped and perspective-corrected imagery from this footage, with separate wall surfaces, 3D fluted columns, gate frames and coffered overhead structure. The modeled dimensions are estimates, not measured photogrammetry. Choose **Customs House close-up** to inspect the local 22 m sidewalk section with constrained first-person motion. The 490 m river-side route remains unchanged. `customsPortico=off` returns to the earlier facade treatment.

## Checkpoint 0.39 — calibrated dense geometry from continuous video
The **Video 3D street study** is a separate walkable inspection of three static facade/pavement patches recovered from the March 2026 footage. Each reference is matched to five registered video viewpoints, using estimated camera intrinsics and 121 candidate depths per ray. Direct support is approximately 41–50% of manually masked pixels. Same-source sparse-versus-dense median depth disagreement is 0.23–0.89 m (scale assumes camera height; these are not independently surveyed accuracies). A second option fits multiple masonry planes to the actual supported points and uses the estimated ground plane to regularize ambiguous surfaces, with the unregularized stereo samples available for comparison. The local coordinates are approximately aligned to the mapped Customs House gate. The missing street, moving visitors and unseen surfaces are deliberately not fabricated in this experiment; the standard waterfront route is preserved.

## Checkpoint 0.40 — captured geometry with mapped context
Choose **Experimental video geometry in mapped street** to place the recovered local surfaces alongside the existing modeled buildings and roadway. The nearest source is selected and its depth-surface boundaries are feathered against the mapped geometry. The visible seams and ghosting show that registration is not ready for default use. This hybrid appearance mode deliberately preserves the unobserved areas as authored geometry rather than claiming a complete capture. The local sidewalk inspection extends to 37 m, and the central west-side sidewalk now has the actual photographed granite, narrow cobblestone strip and tactile paving material. The repeated pavement pattern along the modeled frontage is approximate. The standard 490 m shoreline route is unchanged.

## Checkpoint 0.41 — reconstructed HSBC bronze lion
A close pass of the roaring bronze lion in the March 2026 video provides 12 registered camera views. Nine extracted silhouettes constrain an approximate visual hull; calibrated dense stereo from two reference frames carves away unsupported foreground volume. The resulting closed approximate mesh has 65,020 triangles, with calibrated source-photo atlas textures on 35.6% of faces and observed photo colors on about 43.6% of vertices; hidden surfaces and concavities are inferred, and 2.15 m overall length is an appearance estimate. Choose **HSBC bronze lion study** for 3D orbit inspection. A separately positioned replica, loaded near the viewpoint, appears on the modeled north side of the HSBC entrance. The other lion is not fabricated from the first model.

## Checkpoint 0.42 — distinct south bronze lion
The second quiet-mouthed lion is individually reconstructed, not a mirrored copy of the roaring north lion. Its own 12 registered video frames, nine silhouette masks and two calibrated depth sweeps provide a 48,380-triangle volume. An estimated dominant wall plane establishes the local canonical axes. Approximately 32.1% of faces use calibrated source-photo atlas textures; less-observed geometry and 2.15 m overall scale are estimates. The two reconstructions are placed at separate modeled entrance pedestals. Choose **HSBC bronze lions study** and switch between the two sculptures to inspect them.

## Checkpoint 0.43 — connected video capture track
**Connected video coverage** opens a sparse 3D inspection and the registered camera trajectory in the mapped city. Of 66 selected frames, 61 registered in one component (51 new frames, 10 shared with the earlier Customs House clip), with 17,558 triangulated points and 0.470 px mean reprojection error. The extended camera path is approximately 118 m long. Two held-out common cameras agree with the previous scaled reconstruction to a median 2.4 cm, but this is a same-source consistency check, **not** absolute geographic accuracy. The scale and location inherit the earlier assumed camera height and gate anchor; street alignment diverges farther from that anchor. This mode is a calibration diagnostic for dense capture, not a photoreal rendered surface. The existing 490 m walkable promenade is preserved.

## Checkpoint 0.44 — longer, dense captured street surfaces
**Extended dense video study** now includes eight manually masked masonry and pavement patches across approximately 87 m of calibrated capture positions, using the v0.43 connected trajectory. Calibrated six-source depth sweeps provide 208,421 raw mesh triangles; a conservative multi-plane and ground-regularized variant has 243,807 triangles. Same-source sparse comparison gives median depth disagreement from 0.11 to 0.74 m across patches (relative medians 1.4–4.4%). Unobserved pixels and visitors are excluded, producing visible gaps. The registration to the city still drifts, so these are independent local inspection surfaces rather than default replacement walls. The original walkable waterfront remains intact.

## Checkpoint 0.45 — aerial photogrammetric geometry
**Aerial reconstructed Bund** provides a true textured 3D surface from a reusable seven-second moving drone capture of the historic waterfront. All 21 selected cameras registered (9,308 points; 0.467 px mean reprojection error). Stereo from six neighboring cameras directly supports 97.1% of the selected sky/water-excluded mask before geographic clipping; 4,130 same-source sparse features give median depth disagreement 1.57 m (0.59% relative). The geographically clipped browser mesh has 80,517 triangles. A ground plane, three approximate landmark axes and six manually traced shoreline samples set scale/location; two held-out shoreline samples disagree by 0.45 m and 1.16 m. This is same-image consistency, not independent geographic survey. The estimated 67 m drone trajectory and 111 m camera height inherit the approximate map alignment. Choose actual reference and neighboring camera views, orbit geometry, or inspect mapped footprints and sparse points. The reconstruction has occlusions and does not capture building backs or eye-level walkway appearance; it is an aerial survey aid and not the default walkable scene.

## Checkpoint 0.46 — aerial-derived mature trees in the mapped walk
The default scene uses 13 prominent canopy-density peaks from the v0.45 aerial stereo reconstruction instead of relying only on invented small street trees. 2,909 matching green surface samples support the positions and estimated canopy extents. Local ground-relative height/radius estimates guide the modeled crowns; trunks are kept out of the standard walk corridor and speculative nearby trees are suppressed. The tree undersides and trunks are authored instanced 3D branch/leaf geometry, not captured scans. Set `aerialCanopy=off` for the previous vegetation. Six offline before/after views and corridor bounds checks passed.

## Checkpoint 0.47 — lower promenade and photographed floral wall
**Lower promenade flower wall** opens a separate 100 m public-space study adjacent to the historic HSBC frontage. The retaining wall uses a real, perspective-rectified CC0 November 2019 photograph with a modeled raised deck, 32,480 geometric wall triangles, and 1,764 small instanced floral/leaf cutouts for local relief. The lower plaza uses a rectified photograph of its granite paving. Approximate wall height (2.94 m), repeated seasonal flower patterns, transverse paving joints and study endpoints are authored estimates, not historic or current surveyed conditions. Navigation stays between mapped road and elevated-walkway edges; the original 490 m upper waterfront route is unchanged.

## Checkpoint 0.48 — continuous street reconstruction with geographic controls
**Corrected connected street capture** combines 136 unique registered camera positions and 35,994 retained/deduplicated sparse points from the two extended March 2026 clips. The second segment registered 90/90 selected frames (75 new, 15 exact shared) and 28,429 points, at 0.471 px mean reprojection error. Four held-out common camera positions gave 0.8 cm median same-source disagreement. Drift relative to the mapped buildings was substantial; an 8.86° yaw correction and 0.914 scale correction about the original Customs anchor came from observed vertical masonry planes at buildings No. 9, No. 7 and No. 6. No. 6 was withheld for a check: median distance to the approximate mapped façade plane fell from 38.4 m to 4.5 m before final refit. The final three fit residuals are 1.15–2.29 m. These are approximate OSM alignment checks, not surveyed accuracy. The combined corrected path is 338 m including the original shared approach, and the two new sections total about 303 m at the corrected scale. Compare original alignment against the corrected capture in the 3D study. The default 490 m shoreline remains unchanged.

## Checkpoint 0.49 — corrected dense southern street overlay
**Corrected photographic street overlay** combines eight prior and eight new March 2026 captured patches with the 136-camera map-corrected route. The southern surfaces use calibrated multi-view stereo and higher-resolution rectified 1440×810 color masks extracted from the original continuous footage. The new surfaces contribute 345,585 regularized triangles; all sixteen total 579,883 triangles. The scene chooses the nearest capture while the user moves along a constrained 338 m camera corridor. Toggle **Captured surfaces** to compare the pure mapped model and the captured overlay directly. This exposes actual photographed Gothic stonework and lower entrance details, but visible overlap and incomplete occluded regions mean it remains an experiment, not the default photoreal solution. Six offline before/after renders and camera-corridor bounds passed.

## Checkpoint 0.50 — permanent southern historic landmark reconstructions
No. 6 (the former Commercial/Imperial Bank of China), No. 5 (Nissin Building) and No. 3 (Union Building) are now individual 3D buildings in the main mapped scene using frontal/corner CC0 2025 photographs, instead of generic repeated façades. No. 6 has modeled Gothic gables, pitched roof and pinnacles, with a smoothed relative displacement map derived from 58,487 supported 2026 stereo samples (2,282 measured grid cells). No. 5 has its own roof/dormer profile; Union Building includes its east and visible north facade, chamfer and distinctive corner turret. These are hybrid textured architectural models, with approximate dimensions and inferred unseen surfaces. 30 additional southern OSM footprints provide context; 29 duplicate Overture outlines were removed to avoid overlapped massing. Choose **Historic southern row** to view the new landmarks from the upper walk. Six offline before/after views passed, and `southernLandmarks=off` restores generic proxies.

## Checkpoint 0.51 — coherent high-quality preview and compact controls
Choose **Best realism preview** to combine the actual layered/stereo-assisted photographic Pudong skyline with the mapped 3D Bund, higher-quality lighting and directional shadows, and a new small-radius contact occlusion pass for daytime. The preset supports the corresponding real sunny July and night skyline captures. It is explicitly a hybrid appearance preview, not a fully captured volumetric city. All reconstruction studies are still available beneath a compact collapsible control menu. Six AO comparison renders and final sunny/night preview, navigation and interface checks passed offline.

## Checkpoint 0.52 — observed northern plaza decking
The mapped north plaza replaces speculative trees and repeated hedge strips with a dark strip-deck surface derived from the CC0 2018 Bund panorama and a layout traced from the 2026 aerial reconstruction. Four low flower beds, five pale transverse bands and 2,080 flower/leaf cards approximate the observed planting. **North plaza deck** opens a separate approximately 122 m bounded walking area; the underlying mapped deck surface also appears in the standard walk. The original 490 m corridor is retained. Deck material, planter placement and height are approximate, not surveyed. Six offline before/after renders, scenic point checks and bounded navigation passed.

## Checkpoint 0.53 — recognizable moving Huangpu vessels
The generic cruise boats are replaced by a photo-informed 66 m Chuan Zhang 8 sightseeing ship (three decks and three masts) and an independently modeled red Shanghai passenger ferry. At night, a masked licensed photograph provides the actual historic illuminated broadside; the vessel remains a moving 3D model with modeled rigs, windows and wake. Daylight appearance and unseen sides are estimates. The ferry's approximately 30 m length is an illustrative estimate. Rigid geometry is batched by material for playback. Both boats follow illustrative paths, not actual live traffic.

## Checkpoint 0.54 — individually modeled northern historic facades
The former Jardine Matheson Building (No. 27) and Yangtze Insurance Building (No. 26) now have their own CC0 2025 perspective-corrected photo fronts and modeled cornices, pilasters, upper terraces and roof pavilions. The No. 27 visible corner uses a separate source panel. The width is mapped; the roof heights and unseen walls are estimates. Narrow foreground obstructions in the source were masked or filled from repeated source-photo architectural bays. Choose North plaza deck and turn west to inspect both new landmarks. Six before/after offline render checks passed.

## Checkpoint 0.55 — actual illuminated northern facade
No. 27 now uses a dedicated November 2025 nighttime front photograph with its actual warm architectural lights and dark stone relief. Visible upper and middle stonework is retained from the source, while moving vehicles and foreground visitors in the lowest strip are excluded and locally filled using earlier daytime architecture. No. 26 uses a coarse warm illumination estimate from the April 2026 river image applied to the detailed daytime photo; it is not a direct full night reconstruction. Six offline before/after views passed. See docs/SURFEL_EXPERIMENT.md for the separate dense-point experiment that was not shipped because it did not improve realism.

## Checkpoint 0.56 — more stable local photograph-based plaza
**Local photographic plaza** opens the full-resolution 8192×4096 CC0 2018 panorama in an approximately 7 m diameter bounded local walk. 238,423 depth-map pixels use an analytic ground plane at an estimated 1.65 m camera height. A further 22,553 pixels in the railing/lamp and visitor bands use approximate vertical radial surfaces based on manually marked ground contacts. Distant background depth remains estimated, and selected sharp discontinuities have a fallback panorama, so disocclusion cannot be guaranteed. The constrained result has 261,170 mesh triangles and provides more stable translated views than the old neural-depth-only view. It remains one captured viewpoint with inferred depth and frozen historical visitors, not a reconstruction of the entire shoreline. Twelve offline comparison views and a bounded local-movement check passed. The original 1.5 m-radius study is still available from within the plaza.

## Checkpoint 0.57 — compact, offline playable distribution
Run npm run preview:portable to generate dist/shanghai-bund-preview.html. Unlike the full standalone build (npm run portable), the compact preview excludes the independent experimental reconstruction datasets and their calibration-only controls. It retains the actual photographic skyline and real moving vessel modes, all main mapped landmarks, the 490 m shoreline, 122 m north plaza, the full-resolution local photographic plaza and the mapped bronze-lion close-up. Extract the ZIP and open the HTML in a WebGL-capable browser; no server or internet asset download is necessary. Six distinct offline browser views passed, including day/night, northern deck, southern row, the captured lions and 3 m translated local photo plaza.

## Checkpoint 0.58 — real central and northern night lighting
The AIA/North China Daily News building, Chartered Bank (Bund 18), and Yokohama Specie Bank (ICBC) now have individually rectified CC0 May 2025 night photographs on the existing three-dimensional façades. Areas not visible in the source photographs use the corresponding daytime masonry with estimated lighting. The AIA upper pavilion has its own photographed texture; No. 26 also gains a closer night photograph for the illuminated main wall. Six offline comparisons passed. The night historic row is much more recognizable, but incomplete coverage means some neighboring walls and roofs remain authored.

## Checkpoint 0.59 — locally overlapping multi-view photographic surfaces
**Multi-view photographic blend** opens the corrected street-capture corridor with six additional closely spaced stereo reconstructions around the former Bangkok Bank/Commercial Bank façades. The existing selected 3D surface can receive two neighboring calibrated color photographs only where their projected depths, masks and surface orientations agree. The new source spacing substantially increases supported color blending in the comparison views. Manually traced sky silhouettes remove false sky plates from the main Gothic views. Geometry overlap and incomplete occluded areas remain: the mode is intentionally experimental, not a replacement for the whole promenade.

## Checkpoint 0.60 — iconic historic night architecture
The Customs House and HSBC body façades use rectified 2014 CC0 night photography, including the actual clock face and shaft lighting. Peace Hotel's east body, visible south side and crown use licensed 2019 night photography. The clock dial image is scaled to its documented 5.4 m diameter; the 3D tower geometry remains. Some photographed colors are projected onto the authored façade relief instead of replacing the building with a single unlit sheet. The upper tiers, missing lower details, and unobserved walls remain estimates. Historic lighting is not claimed to be the current nightly program. Six offline before/after views passed.

## Checkpoint 0.61 — photographed local railing and wet-night reflections
The northwest edge of the photographed north plaza now has approximately 35 m of modeled west-facing railing, two stone parapet blocks and two flat-sided lamp posts. Positions and dimensions are inferred from the original 2018 photograph's ground-contact rays using the estimated camera height and bearing; the stone face texture is directly rectified from the source. The 122 m deck and 490 m route remain unchanged. Optional **Wet night pavement** provides one actual blurred planar reflection of the rendered city, blended over the original surface rather than using painted reflection sprites. It is inspired by the photographed wet boardwalk and does not claim actual present weather. See docs/REALISM_STATUS.md for the remaining full-scene realism gaps.

## v0.62 — photograph-informed river-edge details
Best realism preview replaces the dense generic piers with fewer, wider intervals, adds inclined supports with round steel rods and piers carrying tapered lanterns, and uses the actual granite pavement appearance from an attributed 2015 photo. The tile size, band spacing and geometry are approximately scaled; these are stable 3D fixtures, not embedded photograph billboards. Add `photoWaterfront=off` to compare the earlier rail and floor. The 490 m path is unchanged.

## v0.63 — first connected waterfront photograph depth network
Ten geotagged CC BY-SA photos taken from the promenade on 14 September 2015 provided nine registered camera views (1,596 points, 0.312 px reprojection). Approximate roof-tip anchors place them across a 374 m north/central span; GPS median residual is 22.0 m and AIA held-out rough point residual is 5.8 m. Five wide-baseline plane sweeps agree with two spatially distinct source views, recovering 42.1–60.4% of masked static wall pixels, and 0.54–0.95% same-source sparse median relative depth differences. The Bank of China upper mass uses its measured northeast wall intersection instead of the previous proxy, and actual 2015 upper side photographs, with inferred depth and unobserved sides. Peace Hotel north side and roof color have real photo material. Add `promenadeArchitecture=off` to compare. This is not an independently surveyed or complete 3D scene.

## v0.64 — walkable deck stairs and Bund Center landmark
The 2015 promenade photos show an elevated northern deck with seven granite stair risers and recurring dividers. The 116 m reproduced edge now has 1.05 m estimated elevation and .36 m treads, an actual navigable staircase, and matching raised deck railing and planting. Seven individual step heights, ascent/descent and eight divider-block checks pass. The estimate is not a survey; the main 490 m route remains unchanged. Use `flatDeck=1` for the previous flat north plaza. The background Bund Center's mapped OSM footprint now carries a 198.9 m tiered 3D tower with 16 openwork lotus petal outlines and real photographed shaft material rather than the former generic block; use `bundCenter=off` for comparison.

The overcast background now blends actual sky-only source crops into a seamless approximate cloud environment. Add `photoClouds=off` for the earlier backdrop; no measurement of weather or current conditions is claimed.

## v0.65 — genuinely moving pedestrians and local photo-ground mapping
The scene now includes fully rigged generic walking characters in two directions across the 490 m path. The compact build uses 1,799/1,800-triangle LOD2 rigs with embedded decoder support, full application uses LOD1. The walk clips animate actual joint rotations, not translated static figures. Player-proximity lane adjustment keeps the character away from the current viewpoint. Add `walkingCrowd=off` to disable them. Optional `groundCapture=1` enables ten static, georeferenced appearance patches (245.8 m² with >50% alpha), from the licensed 2015 photo series; excluded from the default since alignment remains approximate and seams are visible. These are ground surfaces, not a surveyed pavement map.

## v0.66 — photo-informed continuous planter belt
The central promenade has the low stone edging, trimmed green mounds, rear dark metal guards, and grass inserts seen in the 2015 waterfront photographs. Rectified and tiled stone, foliage and grass from the actual source are applied to 3D fixtures. Twelve segments contain 79 shrubs; dimensions, spacing and any unobserved portions are estimates. Clearance excludes narrow sections from the modeled belt and the plaza navigation collides with occupied planter segments. Use `photoPlanters=off` for the earlier appearance.

## v0.67 — 2022 waterfront fixtures and signal tower
Six licensed 2022 photographs were evaluated; three forward-facing views registered into a 309-point reconstruction (0.180 px mean reprojection). The rough geographic fit produced impossible camera elevations and was rejected, so no dense 2022 geometry is claimed. The high-resolution photos nevertheless supply clearly recognizable materials and geometry references: the southern walk has modeled double trimmed hedges and timber-topped stone seats; railing lights have a more accurate larger tapered lantern profile. The originally flat signal station now has individual podium masonry, the banded 36.8 m observation shaft, balconies and a modeled signal mast at its mapped footprint. Mast height and details are estimated; the signal tower is a background landmark outside the 490 m walking route. Photo-covered source surfaces remain CC BY-SA 4.0.

## v0.68 — daylight architecture detail
The daytime Customs House uses separate rectified actual 2022 dial photos on 5.4 m circular 3D clock faces, plus distinct shaft-face materials from the same source. Unobserved sides reuse the better-covered surface. The HSBC dome now has a modeled octagonal drum with photographed masonry and window surfaces, fine rib relief and a finial at 54.86 m, following the contemporary 1925 Architects' Journal height of 180 feet. Remaining widths and ornaments are estimates. Older daytime geometry remains available via `dayLandmark2022=off`. The clock belfry now includes modeled dark openings and bronze upper masonry; two proxy masses were recessed to avoid covering the real facade photograph. The Gutzlaff materials were cropped more conservatively to exclude the previous sky/foreground contamination, and the southern clipped hedges gained small irregular 3D foliage tufts.

**2026 optimized Gaussian sector:** a narrow 35 m experimental walking
strip, with a western-facing sector of actual view-dependent trained 3D
Gaussians. Toggle the previous 36k model and refined 58k model, inspect
three withheld camera locations, or switch to walking eye height and
translate freely within the bounded strip. Gray denotes missing coverage;
the east-facing skyline/ground are not reconstructed in this experiment.
Return to the coherent pilot or the main mapped experience for those
regions. See the held-out validation in docs/REALISM_STATUS.md.

**2026 trained 360° pilot:** one shared trained 100,000-Gaussian static
field in all four viewing directions within the 35 m pilot. The default
hybrid combines the learned radiance field with coherent ground/fixtures
and separate photo fallback. Compare previous coherent mode and show
the learned geometry alone. Gray in learned-only view is unsupported.

**2026 connected 81 m capture:** a continuous extension of the pilot
northward. Twenty-three training captures share one coordinate frame
and a 1,064 m² independently supported pavement atlas. The player can
move continuously within the bounded corridor; the local source cache
holds no more than six nodes. Measured-only mode omits the appearance
fallback and inferred ground completion. This longer version is still a
partial reconstruction, not a full lifelike 490 m environment.

The connected 81 m route now also includes a separately optimized,
65,000-Gaussian long-baseline Pudong skyline. Toggle it off to compare
the original photographic fallback or select learned-skyline-only to
inspect its actual partial 3D coverage. The same skyline is available in
the 35 m trained hybrid. This is not full 360-degree coverage of Pudong
building backs; it reconstructs the visible eastern sector over the
captured corridor.

### 2026 connected capture (v0.122)
In **2026 connected 81 m capture**, choose **Show trained 81 m foreground**
to compare the shared trained 155,116-Gaussian field against measured
photo meshes. **Inspect learned foreground only** displays actual
partial radiance coverage against gray. The dedicated 65,000-Gaussian
skyline still handles the eastern city independently.

Choose **Explore extended 127 m capture** within the connected route
to walk the additional southern block; 37 training cameras and nine
whole-photo holdouts, approximately 127.4 m continuous calibrated
coverage, merged measured pavement of 2,062 m². The extended region
uses measured stereo geometry and separate appearance fallback; neither
learned field is claimed as trained on the new south block. The rail,
unobserved parts and dynamic population still need further reconstruction.

### 2026 extended connected capture (v0.134)
From the connected route, **Explore trained 127 m capture** opens the
shared 245,116-Gaussian foreground and independent trained 105,000-Gaussian
skyline. Toggle the learned foreground to compare it against measured
meshes, or inspect either learned model alone.
**Explore extended 208 m capture** opens 59 streaming training source nodes
and three merged ground regions. Only the earlier 127 m interval contains
the jointly trained fields. The extra 81 m uses measured static stereo
and a separate inferred appearance layer, with an approximate lamp-guided
rail. It is not yet fully photorealistic; the full 490 m mapped walkthrough
remains distinct.

### Connected 286 m photographic capture (checkpoint 148)
In the standalone HTML choose **2026 connected 81 m capture** → **Explore
trained 127 m capture** → **Explore trained 208 m capture** → **Explore
extended 286 m capture**. The 286.5 m capture has 84 training nodes and a
bounded six-node source cache. The optional 365,116-Gaussian foreground
and default 155,000-Gaussian skyline cover the first 208.2 m; the newer
southern 78 m is untrained measured stereo plus explicitly inferred fallback.
The 490 m mapped experience remains separate. None of these modes is yet a
complete lifelike reconstruction.

### Connected 384 m photographic capture (checkpoint 159)
Select the 81 m capture, then the 127 m, 208 m and trained 286 m routes,
then **Explore extended 384 m capture**. The connected capture now contains
111 training nodes with 22 independently held-out panoramas. The trained
465,116-Gaussian foreground and 205,000-Gaussian skyline cover the original
286 m interval; the additional northern 97 m is untrained measured stereo.
The river appearance samples corroborating photographic reflections, not a
dynamic water reconstruction. Full-route lifelike realism remains incomplete.
