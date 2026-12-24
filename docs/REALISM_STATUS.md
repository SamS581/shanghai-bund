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
1. **Continuous source coverage:** checkpoint 93 discovered a November 2026 360° camera network covering the complete target longitude/latitude interval. Original-resolution acquisition is in progress; visibility, cross-sequence registration, moving-object removal and dense surface coverage remain unvalidated.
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

### Checkpoint 69 — local waterfront elevation study (experimental)
The existing y=0 promenade does not reproduce the raised riverfront. Shanghai's
[2008 waterfront plan](https://ghzyj.sh.gov.cn/ghgs/20191231/0032-174998.html)
explicitly separates the sidewalk, intermediate plazas and upper waterfront. Liu
Yuanyuan, *A Study on Agent-Based Modeling and Simulation for Analyzing
Pedestrian Urban Spatial Safety* (Nagoya Institute of Technology, 2021),
[printed pp. 75–76 / Fig. 17](https://nitech.repo.nii.ac.jp/record/6844/files/ko1223_f.pdf#page=78)
reports nominal 3.5, 4.7 and 6.9 m levels and shows the separate surfaces at
Chen Yi Square. The [Shanghai Water Authority](https://swj.sh.gov.cn/shsdfbzssglc-tpxw/20220812/6d901149299e4c529e1ef115ff84fbaf.html)
also confirms the 6.90 m historical floodwall crest.

The optional **Waterfront elevation study** uses those relative differences,
not an absolute geodetic datum. It has a 245 m local envelope, with an 85 m
full-height portion proximate to Chen Yi Square and estimated 80 m longitudinal
transitions. Lateral widths and ramps are provisional. They are not a measured
terrain survey or an assertion about the real locations of individual ramps.
Road, buildings and the river/vessel waterline are unchanged. The analytical
floor, retaining face, camera, rail, planted areas and pedestrian positions
are coordinated. Legacy deck, island overlays and wet planar reflector are
disabled inside this experiment to prevent intersecting surfaces. The usual
mapped experience remains unchanged. The floor precision test checks 102,440
cross-section samples and 3,744 ray intersections (max error 0.020 m), with
max river-edge longitudinal slope 4.25%. The comparison photographs do not
yet validate all lateral widths; add local staircase access and better
photographic material before switching the default.

### Checkpoint 70 — photographic retaining face
Actual river-facing concrete, drainage apertures, water staining and blue
night illumination replace the earlier uniform sandstone. The geometry now
includes a tapered face, lower toe and 80 short coping sections in the local
elevation study. The night texture is emissive and participates in the existing
real water reflection; river level and vessel geometry remain unchanged.
The materials are repeating samples of licensed 2016/2026 photography, not a
surveyed panel schedule. Nine checkpoint 69 offline renders passed, and both
day/night photographic wall renders were verified.

### Checkpoint 71 — coherent recorded 2019 night fronts
A reviewed 44,421 × 6,636 panoramic photograph by David Zhang now supplies the
upper facade illumination for Communications, Russo-Chinese Bank and Palace
Hotel. Visible upper wall support after conservative masks is approximately
58%, 34%, and roughly half of their respective cropped maps. Occluded lower
walls use color-scaled detail from existing daytime photographs; these estimates
are not actual recorded light measurements. The three new textures are attached to
the existing geographically positioned 3D walls and relief. Turn off with
`panoramaNight=off` for the previous three-texture night baseline.

### Checkpoint 72 — actual navigable local stair connections
The 2021 field study confirms stairs on both sides of Chen Yi Square; the new
experimental layout contains two estimated eight-metre-wide gate intervals
and 14 risers per connection based on the nominal 2.2 m middle-to-upper
difference (0.157 m per rise). These dimensions/locations are invented
working hypotheses, not a survey or reconstruction of individual real steps.
The paths through the previously blocked OSM landscape band are constrained to
the two openings, with side dividers and cleared planter geometry. Height
and movement use the same stair profile as the rendered treads.
Four full ascents/descents passed the navigation test, and 3,730 non-edge
ray hits agreed to 0.020 m; the 14 exact stair-edge samples have inherent
one-riser ambiguity. Browser checks rendered both gates and verified a real
first-person keypress rose the expected 0.157 m.

### Checkpoint 73 — planted terraces and removal of misleading roof proxies
The elevation study's central planting band now has 25 textured slope sections
and modeled foliage with individual leaf cards, with the two stair openings
kept clear. The non-stair slope is excluded from walkable space; collision and
both offline stair views and the browser keypress test passed. The 2015 grass
and leaf textures already in the ledger are reused; this is still authored
vegetation, not a captured scan. Four arbitrary elevated Customs House roof
blocks are omitted when the detailed photographed Customs House is loaded,
rather than placing generic window masses on top of its roof.

### Checkpoint 74 — measured southern flower-wall surface
The public 2017 KartaView sequence registered 21/22 images in one component,
4,545 sparse points, 1.043 px mean reprojection error. The all-camera GPS fit
was explicitly rejected (27.3 m held-out median, unphysical camera heights).
After rejecting the three bad boundary views, the contiguous 040–057
interior spans 219.5 m with median held-out GPS discrepancy 2.20 m (max 4.20 m).
The 1.65 m road-camera height is assumed, not externally surveyed.

Near-wall stereo from frame 050 supported 3,728 selected pixels (38.5%;
median relative depth disagreement 0.39% against 140 triangulated features
from the same dataset). Frame 048 is lower-confidence (5.7% disagreement);
055 and 056 were rejected as unreliable despite matching many pixels. A
vertical-plane fit of 2,309 inliers has 0.130 m median plane residual and a
0.240 m median offset from the independently mapped upper walkway edge.
This is local internal consistency, not proof of 13 cm absolute accuracy.
The supported z span (5th–95th percentiles) is 156.1–177.9 m, supported
surface y range 1.46–3.78 m. Tracing the wall's top image edge projects to
median y≈4.73 m, but this has additional datum/registration uncertainty.

The lower flower walkway mode now replaces a 21.7 m section's arbitrary wall
alignment with that fitted plane and rectified observed imagery wherever
supported (54.5% of the rectangular map). The upper ledge height is a
conservative local estimate of 4.1 m, smoothly returning to its prior
2.94 m outside the fitted segment; the raised rail and retaining body
follow the same heights. The texture is from 2017 and the missing parts
retain the attributed 2019 flower pattern. No entire-route survey is implied.
The mode can disable the local fit with `kartaWall=off`.

### Checkpoint 75 — regularized measured relief and coherent appearance
The local flower-wall patch now uses a 64×12 grid of constrained relative
depth inferred from frame 050's stereo-supported plane inliers. 1,803 points
within the rectangular study, 365 cells with measurements, and a surface
offset bounded to approximately −0.24 to +0.14 m. On 361 interleaved held-out
pixels, median discrepancy relative to the dense stereo depth fell from
0.108 m for a flat plane to 0.0068 m with regularized relief. These pixels
are correlated and from the same stereo result, so this checks agreement
with the depth estimate, **not** independent 7 mm scene accuracy. 12,291
surface samples and the >1 m walkway clearance check passed.

The initial texture overlay revealed a mismatch between the dark 2017
photograph and bright 2019 floral treatment. The fitted local sub-section
now has a coherent exposure-adjusted 2017 appearance, using the observed
static photo where supported, plus mirrored material and lower fascia fill
from the same survey. The full-height surface is ~32% directly observed;
remaining appearance is explicitly estimated. Disable only the measured
relief using `kartaRelief=off` for a direct planar comparison.

Session five's important progress: a physically raised three-level local
waterfront, genuine navigable stairs and camera-height coupling, photographed
retaining wall illumination, expanded recorded night architecture, and
a geographically anchored 219 m side-facing KartaView photo sequence with
a measured 21.7 m wall study. It still does not establish continuous upper
promenade imagery or a lifelike 490 m experience. The public source coverage
found here is road-side, not a replacement for dense upper-promenade capture.

The production build, two close translated relief renders, and final compact
day/wet-night/full-resolution photographic-plaza checks passed without external
asset requests. The standalone HTML archive was verified byte-for-byte after
ZIP extraction. The direct calibrated source-camera comparison is available
through `scripts/verify_kartaview_reference.mjs`.

### Checkpoint 76 — final session compact release
The **Measured lower promenade** control is now directly visible in the
compact offline build, not hidden behind excluded reconstruction experiments.
An actual browser click loaded the 100 m lower walk, verified all 365 measured
relief cells, and presented the return control without any external requests.
Production build passed; `Shanghai-Bund-v076.zip` was CRC checked and the
extracted HTML byte-matched the tested source. SHA-256 of the delivered ZIP:
`21f1f54faee0600dd5660c02cf2f54ef55491309f01e645fcda55561e10afa76`.

### Checkpoint 77 — connected raised waterfront hypothesis
The new optional **Connected raised waterfront** mode joins the northern
3.4 m relative crest from published research with the southern conservative
4.1 m stereo-assisted crest estimate (z=156–178 m). Between these anchors the
grade is interpolated, not surveyed; the middle tier preserves the original
cross-section proportions. The longitudinal crest grade within the playable
490 m route is at most 0.53%. Rail, retaining face and eye height share the
same profile. The prior local elevation and separately measured flower-wall
modes remain available and unchanged. This is a terrain continuity study;
it does not establish that the full waterfront has been captured.

The full-route numerical checks passed 9,810 triangle intersections (maximum
7.64 mm agreement with the modeled floor, excluding exact stair-edge samples),
2,131 navigation steps over all 490 m, and four staircase traversals.
The legacy elevation checks also passed; exact tread edges may disagree by
one riser (15.7 cm). These are implementation consistency checks, not survey
accuracy.

### Checkpoint 78 — reconstructed roadside planter forms
Five views from the registered 2017 KartaView sequence provide nine
visible planter foot-contact ray estimates. Four adjacent pair distances
have median 3.26 m (3.19–3.60 m); the sidewalk datum is assumed and camera
alignment is uncertain by metres. The connected terrain now has a 54.4 m
row of 17 repeated 3D planters based on the observed curved ribs, cream
fluted corner piers, dark chains and flowers. A small actual stone crop
provides the surface material. Position/size estimates are explicit in the
manifest, rather than a claim that each planter has been surveyed. The
numerical test passed 680 collision approaches across all 17 elements and
verified clearance along the upper route.

### Checkpoint 79 — integrate the measured flower wall into connected terrain
The same accepted 2017 fitted wall is now used by the shared connected terrain
cross-section, rather than placed as a detached overlay in a separate mode.
For its observed 21.74 m extent the near-vertical 0.36 m-wide cross-section
straddles the fitted geographic plane, with a local middle terrace at the
conservative 0.8 m height and crest at 4.1 m. Both are estimates from the
previous single-network fit, not a surveyed elevation. The shape blends
back over 12 m approaches. The texture reuses the earlier CC BY-SA composite
(only ~32% directly observed). An outward-only portion of the 365-cell
regularized relief is applied to avoid embedding the photographic surface
through the supporting terrain; the crest planting and coping are modeled.

The broad steps at the base are **photo-informed estimates**: five 16 cm
rises over a 3 m run. We attempted independent known-pose sparse stereo
with eight 2017 views and 13 camera pairs, 22 candidate terrace points under
1.8 px reprojection, but zero had cross-pair support within 0.65 m, so
none is used as measured stair geometry. The rejection report and matching
script are preserved for reproducibility. The two new lower stair crossings
passed at the intended 0.16 m step size, while the steep wall is blocked.
Full 490 m navigation, the 17 roadside planter collision checks, and the
9,810-sample mesh-height consistency check passed.

### Checkpoint 80 — geographically anchored skyline diagnostic
The wide-baseline photographic appearance LOD previously compressed the
skyline onto an approximately 1 km plane. At the southern end this can
misplace landmarks by hundreds of metres and change effective heights.
The new optional **Geographically anchored skyline** diagnostic places
three separately segmented landmark silhouettes at their mapped centers
and nominal tops: Oriental Pearl 468 m, SWFC 492 m, Shanghai Tower 632 m.
The Jin Mao source label also contains a foreground glass building, so is
not treated as an isolated tower. Mixed surrounding labels keep partial
depth. Six offline views passed, but they reveal unacceptable disocclusion
holes: surfaces hidden from the source photo become exposed after movement.
Consequently this is optional and **not** the default appearance mode.
It is an informative geometric correction rather than a visual upgrade.

### Checkpoint 81 — verified November 2026 pedestrian-level capture
Mapillary contributor andreymaznyak published a continuous 360° promenade
capture on 20 November 2026, capture key WS85oqDfABQcTmxRhGF0uv. The public
viewer shows the actual elevated waterfront, rail, paving, visitors and
both banks at dusk. Five individual images were obtained through the
provider's own **Download image** control under its displayed CC BY-SA 4.0
license; the delivered renditions are 2048×1024, not the advertised
7680×3840 origination resolution. The exact URLs (public image pages),
time, coordinates and source SHA-256 hashes are recorded in the manifest.
No bulk access token has been obtained or used.

Calibrating from three recognized Pudong tower tips, the five orientations
have fitting residuals of roughly 0.1–0.7°; leave-one-out errors reach 4.1°,
so the orientations and assumed 6 m absolute camera height are provisional.
The original three widely spaced views (43–54 m intervals) did not yield
reliable three-view static correspondences. Two additional nearby images
created a 11.8 m capture group with ~6 m spacing. The known-pose spherical
triangulation recovered 59 three-view feature tracks on the historic row,
with 0.464° median maximum angular disagreement. Repeated detector
orientations may represent the same feature; these are not dense surveyed
points. Source images are preserved in an attributed source archive in
addition to the reproducible manifest and scripts; raw photos are not
embedded in the compact playable build. The relevant image license is
https://creativecommons.org/licenses/by-sa/4.0/.

### Checkpoint 82 — owner's December 2025 source collection and skyline stereo
All 75 originals (74 HEIC photographs and one 7.13 s MOV) were downloaded
and byte-count checked. All photographs contain GPS and compass direction.
The images use the iPhone 16 Pro main and ultrawide lenses and nine
lens/equivalent-focal-length/orientation combinations (14, 16, 18, 20, 23,
24 mm equivalent); the preparation code preserves separate intrinsics
rather than treating all images as identical. The sensitive original media
and complete EXIF inventory are not committed.

Five owner-authorized sunny skyline views span ~429 m by their GPS positions.
Manually marked tower tips and Pearl shaft axis jointly calibrated rotation,
focal length and radial term using a 35 mm equivalent focal prior. The
sphere vertical coordinates, not used in that fit, differed by roughly
10–28 pixels at an 800-pixel image width, so initial camera fits are
approximate. Reciprocal static feature matching across the five images,
known-pose triangulation and robust orientation-only bundle adjustment
yielded 40 tracks observed in at least three frames with maximum
reprojection errors under five pixels (median maximum 1.275 px).
Orientation adjustments were 0.34–0.84°. For small manually associated
clusters, median horizontal distance to the map tower axis/center was
7.9 m (Pearl, four tracks), 23.8 m (SWFC, four), 18.3 m (Shanghai Tower,
two). These are not errors against surveyed image feature positions.
They show geographically meaningful skyline depth and establish a stronger
multi-view basis for subsequent appearance rendering.

An additional group-aware SfM pipeline is prepared for 69 relevant
land-side images (484 candidate pairs); exact registration results will
be reported only when the run finishes. The full 490 m scene is still
not photorealistic.

### Checkpoint 83 — owner-photo roadside and northern flower wall
The original 2025 photos confirm the distinctive ornamental roadside planter
style remains present, and supply a substantially sharper stone material.
The modeled planters now include white fluted stone, the dark square plinth
and raised central foot visible in the close-up. A second inferred northern
row joins the previous 2017-based southern row (31 total, ~98.6 m combined
row lengths). The northern row is based on visible 2025 placement, not an
individually surveyed inventory. All 1,240 collision approaches passed.

The owner's 2025 north-facing-river photograph also shows a real dark floral
display above the lower plaza. Its static, unobstructed surface crop informs
a dedicated 24 m local steep wall in the connected north terrain. The
relative tier heights remain 1.2 and 3.4 m; placement is an inferred
map-guided proxy, not a dense scan. 9,640 local profile checks and four
northern stair crossings passed, along with the original 9,810 route-floor
samples, 2,131-step 490 m route and southern wall stairs. The previous
standalone local studies remain unchanged.
The connected north approach also replaces its previously untextured
roadside foreground with the existing licensed granite/cobble material
and removes obstructing generic planters from the observed open terrace.
This is a photo-informed layout correction, not a surveyed inventory.

### Checkpoint 84 — grouped iPhone SfM and geographic alignment
The 69 selected photographs registered into eight separate SfM components;
do not add their image counts as unique coverage because some overlap.
The strongest connected component has 27 camera views, 4,810 reconstructed
points and 0.860 pixel mean reprojection error. A robust horizontal map fit
retains 21 GPS inliers with 3.90 m median leave-one-out error and a
1,034 m capture-center span. Camera heading disagreement is 5.76° median.
Two other components with 9 and 7 registered views respectively also
passed the provisional alignment criteria (3.72 m and 2.59 m median
held-out GPS discrepancy; 258 m and 181 m spans). Vertical datum is not
estimated, and far-away skyline features, relative camera drift and
duplicate models remain limitations. The aggregate diagnostic and
alignment script are checked in; the original images and private
reconstruction work products stay private. Further dense matching,
view-dependent appearance and explicit collision geometry are still
required for a lifelike freely walkable full route.

### Checkpoint 85 — relative spherical camera refinement
Three overlapping pedestrian-level Mapillary panoramas from November 2026
now have locally refined relative poses. A robust bundle adjustment used 47
static architectural tracks, held back 12 tracks completely, and constrained
GPS offsets and rotations while fixing the first pose. Median worst-view
angular discrepancy on the held-out features fell from 2.51 to 0.275 pixels
at the downloaded 2048-pixel panorama width. The maximum camera shift was
0.60 m; the vertical datum and common geographic orientation remain
approximate. This independently tests relative pose rather than claiming
absolute ground-truth calibration.

### Checkpoint 86 — spherical dense multi-view architecture
Three independent spherical depth sweeps use two overlapping photographs
per reference, with a second independently swept depth map required to
agree. Static architectural masks are manually selected, with foreground
crowds/trees and the sky omitted. Direct support is 42.9%, 44.4% and 50.1%
of the selected masks. This recovers the Customs House and adjacent
historic walls, but the map-edge distances remain several metres, so
these surfaces are not silently merged with surveyed geometry.
The browser reconstructs 18,102 independent support-limited triangles
across the three views, with depth-discontinuity rejection and no filled
holes. All four offline WebGL views passed, including a 2 m lateral,
3 m longitudinal translation from the final camera. The new architecture
study is deliberately separate: it does not claim the whole waterfront
is recovered, and the dark gaps are real unobserved regions.

### Checkpoint 87 — three-view experimental photographic corridor
The actual November panoramic captures are mapped into RGB-D meshes, with
cross-supported static architecture preserved bit-for-bit. Other depths
are explicitly inferred from Depth Anything V2 Small and local
photograph-informed plane constraints, including the river and paving.
The revised camera uses the source panorama's approximate vertical
axis and visually levels the horizon. Three independently rendered
depth buffers are composited only at compatible depth/color; unsupported
regions fall back to a connected nearest-view mesh. The corridor is
bounded to 11.5 m longitudinal capture span and approximately 3 m lateral
movement, with 242k–245k strict triangles in each source. Eleven actual
offline views passed, including four translated directions and an
appearance holdout with the middle photograph withheld. Static-band
MAE is 0.080 west, 0.023 east and 0.040 north (normalized RGB);
the target pose and source contributed to geometric calibration, not
the render. The near people, trees, rails and water still warp and
disocclusion gaps remain; the study is not a fully reconstructed place.
No full-route realism claim.

### Checkpoint 88 — interleaved 2-second capture refinement
The official download provided two additional frames taken at 17:09:50
and 17:09:54 in the same November 20, 2026 sequence. Their independently
withheld 9-feature median pose reprojection discrepancies are 0.282 and
0.510 pixels respectively. The latter has one approximately 15-pixel
outlier, so absolute camera accuracy is still provisional. The five
captures now span 11.6 m with about 3 m adjacent spacing. Independent
spherical sweeps using the three anchor views recovered 2,539 and 2,394
additional cross-supported reference pixels (30.5% and 30.6% of the
conservative projected static regions), not filled geometry. Source
hashes, licenses and exact links are in the new intermediate manifest.

### Checkpoint 89 — five-view depth-tested corridor
Five 360° RGB-D sources now supply the local corridor; only the three
closest eligible cameras render each frame. A panoramic gap fallback
replaces extreme stretched triangles only where no depth-supported
render is available; it is explicitly not geometry. The original
stretched-mesh diagnostic remains selectable. All 13 offline renders
passed, including identical translated positions with and without
the new intermediate sources. The appearance holdout on the same
static-band mask improved normalized RGB MAE from 0.080 to 0.071 west,
0.0234 to 0.0203 east, and 0.0398 to 0.0328 north. Median adjacent camera
spacing is now approximately 2.9 m. This does not validate the moving
crowd, near rails, foliage or full route. A separate ground plane
photometric sweep found only about 5.2% pairwise support under its strict
agreement threshold, so the estimated ground was not promoted to a
measured dense pavement reconstruction.

### Checkpoint 90 — owner skyline dense depth on physical city geometry
Five December 2025 owner-authorized photographs from positions spanning
429 m now support 51,077 cross-checked static skyline pixels. The median
held-out whole-track reprojection disagreement improved from 2.10 to
0.86 pixels at 800-pixel calibration width. Dense points are typically
6.6–7.8 m from mapped building outline edges; map and reconstruction
disagreement is not a surveyed error. The new optional 2025 multi-view
skyline mode applies three nearest source photographs to actual
mapped building surfaces only where source-facing normals and measured
or bounded-interpolated depth agree. The 112 affected meshes preserve
modeled depth and unobserved geometry rather than flattening the
skyline. The current result is still patchy because the proxy shapes
have insufficient accuracy and coverage. All seven offline browser
views passed; the diagnostic exposes projection support on actual
mesh fragments. Only masked static architectural crops are committed,
not source photos or personal metadata.

### Checkpoint 91 — owner multi-view photographic skyline surfaces
Five separately reconstructed static skyline silhouettes now use the
51,077 measured depth samples plus 126,330 explicitly inferred
map/neighbor depth samples. These are textured metric surfaces, not
screen-facing cards. The closest photo surface is selected at each
walkable position; a second view fills a masked uncovered region.
An independently marked river waterline showed a 23–33 m apparent
height error at nominal 800 m distance, so the optional surface
renderer corrects that vertical offset and anchors the Shanghai
Tower tip to 632 m. This is a map/visual registration correction,
not remeasured depth. A connected farther fallback covers remaining
triangle cracks, with the raw measured-only geometry still testable.
Five offline rendered views passed at four route positions, including
raw mode. Distant silhouette edges, source switches, and foreground
remain unresolved. The compact portable build uses the 4096-pixel
2018 panorama instead of the 8192-pixel version to retain the new
studies within the attachment size limit; full assets remain in GitHub.

### Checkpoint 92 — joint near/far calibration and shared pavement
Top-down rectification of the five November panoramas produced 85 candidate
near-ground correspondences. A preliminary plane consensus retained 46;
jointly optimizing 37 ground tracks and 47 far architectural tracks
reduced the **held-out** nine-ground-track median worst-view reprojection
error from 6.57 to 0.47 pixels, with far holdout median 0.26 pixels.
The selection criterion is conditional on preliminary ground-plane
inliers; no absolute survey accuracy is implied. The fitted plane and
camera heights are provisional; source depths were inferred from the
earlier relative camera fit and are not claimed to be newly measured.

With the refined poses a single common photographic paving atlas has
197.3 m² of observed pair-consistent samples at 3.2 cm texel spacing,
98.2 m² supported by at least three agreeing image pairs, and 53.2 m²
of bounded inferred small-hole color fill. A middle-photo appearance
holdout compared against the other four captures had 130,470 mutually
plausible ground pixels, with median absolute RGB difference 0.024
(normalized 0–1). Larger unsupported regions remain transparent.
The new optional stabilized corridor reuses the common physical
plane rather than independently warped paving under the camera.
It remains local to the five-view 12 m capture area, and near people,
thin railing and vegetation are still substantially distorted. The
490 m mapped route remains the baseline. No claim of lifelike realism
from all angles or positions is made.
The final compact build successfully opened the actual 2026 photographic
corridor menu control from the connected 490 m mode, with 93,295
source-mesh vertices classified as stable shared ground. Three translated
offline views and six pre-fill comparison views passed. This replaces many
torn independent ground triangles with one observed world-plane texture,
while remaining foreground people/rail disocclusions are obvious.
The new build ZIP passed CRC and byte-for-byte HTML extraction checks.


### Checkpoint 93 — official original-resolution promenade catalog
A dedicated read-only Mapillary application token authorized by the project
owner successfully retrieved image `1888609395834269` as a **decoded
7680 × 3840 JPEG**, not the earlier 2048 × 1024 export. The official
image resource also returned the computed rotation/GPS and actual mesh
(47,464 bytes) and zlib SfM cluster (806,004 bytes); the decoded cluster
contains 49 shots and 19,644 sparse points. This is a provider reconstruction,
not our own dense mesh or a verified full surface. Its redistribution license
is separate from the image license, so provider mesh/cluster binaries remain
outside the repository and playable build.

The documented public image-search endpoint returned 331 spherical image
records across eight temporally and spatially adjacent Nov 20, 2026 sequences,
all reporting 7680 × 3840. Their computed camera path lengths sum to 989 m,
171 centers lie in the target -200 to +290 m latitude band, and 199 are selected
including a buffer. At 1 m longitudinal samples, the farthest nearest camera
is 2.054 m away longitudinally. This demonstrates capture **center**
coverage, not full surface visibility, verified ground height or successful
dense reconstruction. The first full-resolution JPEG was decoded and verified;
the remaining images are being acquired in a resumable cache.
See `data/reconstruction/mapillary-api-route.json` and
`scripts/acquire_mapillary_route.py`. The catalog contains public image IDs
and coordinates, not tokens, secrets, signed URLs or private owner media.

Source: [Mapillary official API fields](https://mapillary.github.io/mapillary-python-sdk/docs/mapillary.config.api/mapillary.config.api.entities/),
[image license](https://help.mapillary.com/hc/en-us/articles/115001770409-CC-BY-SA-license-for-open-data),
[first verified panorama](https://www.mapillary.com/app/?pKey=1888609395834269)
by andreymaznyak, CC BY-SA 4.0. Confirm individual attributions before
distributing derivative imagery. Original-resolution frames and provider
mesh/cluster data are not included in this commit. Next: integrate confirmed
camera geometry, remove dynamic people from static surfaces, and compare
held-out novel views. The current playable build is unchanged.

### Checkpoint 94 — verified original image cache and six connected pose clusters
The complete buffered acquisition is now local: 199/199 original 7680 × 3840
JPEGs, each fully decoded and SHA-256 verified (426,124,675 image bytes).
The API returned six official SfM clusters spanning the target, which align
243 of the catalog cameras and contain 109,920 aggregate sparse point records
(not necessarily unique across clusters). The creator was verified for all six
target sequences as andreymaznyak. Forty-nine original per-image provider meshes
decode as 74,407 vertices and 145,120 triangles. For the specific sample
1888609395834269, only 25.65% of non-corner mesh vertices fall within 1 cm of a
sparse point, indicating that the per-image mesh is substantially interpolated,
not a dense, survey-quality volumetric scan.

Conversion of the provider poses into a single WGS84 ENU frame reproduces the
published computed GPS center values (a consistency check, not independent
location accuracy). Independently identified 59 historical project three-view
architecture tracks give 0.254 px median maximum angular disagreement at a
2048-pixel reference panorama; all triangulate in front of all three cameras.
Five cross-sequence boundary image pairs independently yield 2,493 reciprocal
feature matches passing positive-depth and <1.5 px angular agreement; their
median positive-depth angular disagreements are 0.081–0.302 px at 2K.
This establishes an unusually useful common starting frame, but it does not
demonstrate complete surface reconstruction or independent absolute survey
accuracy. Vertical origin and individual surfaces still require validation.
The original-resolution frames and provider cluster/mesh binaries remain
outside Git; this commit includes reproducible validation scripts, aggregate
metrics, and image checksums. No token is stored in the repository or build.

### Checkpoint 95 — seam pilot and entire held-out image positions
A 35.3 m segment of the November 2026 panorama route crosses the validated
boundary between WS85oqDfABQcTmxRhGF0uv and aQPvSjIhoViJLgMOdcxnEp. Thirteen
original camera positions are selected; ten train and three are reserved
entirely for appearance evaluation (z approximately -31.1, -40.7, -52.8 m).
The frozen official computed camera poses are a shared prior; the provider
could have used the entire survey to estimate them, so this is not an
independently calibrated ground-truth pose benchmark. The original image
capture is 7680 x 3840, processed textures are 3840 x 1920. SegFormer b0
Cityscapes masks are generated from ten overlapping rectified perspectives
per camera. Dynamic-object classes are excluded conservatively; segmentation
misses remain possible. Candidate terrain labels alone do not establish
ground geometry (water or sky can be mislabeled; downward direction, matching,
and support checks are required). The withheld image colors, depth and
features must not enter the fitted reconstruction. The two-source depth
sweep and shared-pavement fitter run on the training split only. This is
preparation for the actual reconstruction; no visual realism claim yet.

### Checkpoint 96 — independently cross-supported spherical stereo and ground
The ten training panoramas were compared over 145 radial depth hypotheses,
with two or more photometric source matches required, dynamic pixels masked
and independently swept neighboring depth required to agree. At 640 x 320,
115,572 cross-supported static depth samples survive (48,799 below 20 m).
Unvalidated regions are black in the depth diagnostic; no filling is counted.
The existing corridor used mostly inferred near depth, so this establishes
actual multiview near-field measurements on a longer seam-crossing segment.

Ground fitting initially failed at plane height 0 m in the provider datum.
A same-source photometric height sweep identified about -2 m as the
well-supported candidate; ground feature matching and robust plane fitting
then accepted 194 triangulated correspondences. The 38 withheld *matched
features* yield 2.28 cm median plane residual (8.75 cm P90); the fitted plane
implies a high capture viewpoint approximately 3.8–4 m above the floor.
This is not an independent survey or human eye-height claim. The 35 mm atlas
contains 506.76 m² of mutually consistent candidate ground texture (357.89 m²
supported by at least three source cameras), with clear holes and occasional
semantic misclassification/shadows. Three entirely withheld photo positions
evaluate the two-or-more-source texture: supported ground-candidate pixels
94.2%, 91.4%, 79.5%; median common-view RGB error versus closest projected
single source improves 8.3%, 0%, 7.7%. These scores compare shared geometry
and image colors; no held-out image contributed to the reconstruction.
The atlas and derived diagnostics are modifications of andreymaznyak's
November 2026 Mapillary imagery (CC BY-SA 4.0). Higher-resolution depth
refinement and a browser-based, fully held-out novel-view test are next.

### Checkpoint 97 — ten-view static/inferred 35 m walk, first render
A higher-resolution local stereo refinement at 1280 × 640 retains 327,440
samples that agree with a separately refined neighboring view (120,431 nearer
than 20 m). Coarse and fine measurements feed ten separately colored 3D
surfaces; measured, static-but-inferred, common-ground and excluded pixels
are distinguished in the depth flag. The observed ground atlas is preserved
with 105.85 m² single-source texture and 6.06 m² bounded hole fill added as
explicitly inferred overlays, plus a physically flat repeating pavement
fallback. The map-derived ground texture remains a patchy photographic
reconstruction rather than survey precision.

The new portable mode loads all ten **training** views; it has no color or
depth asset from the three held-out photos. Browser proof: six renders at
the middle held-out pose (three directions, appearance and support), two
1.68 m walking-eye-height probes, and 560 route/ground-height checks.
The photorealism result is inadequate: inferred near-field depth and
segmentation misses still create broken people, foliage, and warped light
fixtures. A support view identifies the large inferred regions. A coherent
static-scene ablation (multi-source fused vegetation, real stable fixture
positions, and geometric rail) is intended to remove these distortions.
All adapted panoramas, masks, depth and pavement/fallback textures in
`public/mapillaryPilot/` are CC BY-SA 4.0, credited to andreymaznyak /
Mapillary, November 20 2026; exact training IDs and source links are in
`data/reconstruction/mapillary-pilot-split.json` (image URLs:
https://www.mapillary.com/app/?pKey=IMAGE_ID).

### Checkpoint 98 — coherent geometry ablation, complete holdout comparison
Raw RGB-D merging remains available in the pilot, but the default is now a
coherent static study. Instead of broken inferred foreground patches, it uses
55,051 geographically anchored colored surfels (4,434 voxels observed in
multiple training-source depth maps; the rest have multiple neighbor-depth
checks), 8.5 cm voxel grouping, and 4–15 cm inferred display radii. These are
not optimized Gaussian splats or complete solid geometry. The measured
photo-textured facade/landscape pieces are preserved with tighter continuity
tests. Three east-edge pole clusters are found in stereo (495, 301 and 359
point samples across >=4 distinct views for each). Two luminous lamp
centers fit 6 and 5 training image views (3.22 and 3.18 px median at 3840);
the three entire heldout sets give approximate centroid disagreements of
6.2–12.7 px. Rail cross-section, piers, pole and two further positions
are modeled estimates; the first position uses a dense pole seed.
The shade-fit width is conservative because of bright bloom.

The same boardwalk camera plane is preserved, with eight dark band curves
fitted from observed material; grout and regularized stone are explicit
appearance estimates. The observed-only mode retains the unmodified
multi-view ground. The ground regularization fills the observed gaps but
does not improve held-out pixel similarity consistently. The water surface
and coherent wide background are inferred appearance/geometry: far photo
details are maintained at 3840 px, near objects masked, neighboring colors
reprojected on approximate distances, and residual holes filled with
blurred nearby colors. Far scenery is not a full 3D model.

Verified: production build, offline standalone, 45 browser renders
(3 fully heldout positions × 3 directions × 5 modes), six eye-height/lateral
probes, 560 boundary and ground-height checks. Existing connected 490 m
mapped route, actual new mode menu, and raw/coherent button tested. No
network requests in offline verification. 
**Appearance tradeoff:** mean of the nine static-region per-view median
absolute RGB errors: coherent 0.0562, raw 0.0453, nearest coherent 0.0581,
nearest flat panorama plus ground 0.0595. For architecture alone coherent
0.0408 vs raw 0.0378, nearest 0.0442 and panorama 0.0619. Lower errors are
better; coherent has visibly less tearing at walking height but does not
beat raw RGB-D in heldout high-capture-camera similarity. There is no
independent low-eye-height photo truth. Actual comparison is in the user
delivery and aggregate numeric table in mapillary-pilot-heldout-browser.json.
The 35 m pilot is not a photorealistic final scene and should not be
blindly expanded to the full route. Improving view-independent foliage,
foreground coverage/occlusion, physically accurate thin rails, lighting,
and a proper learned radiance representation are next.

### Checkpoint 99 — motion consistency and final standalone verification
Across seven actual 1.68 m-eye-height positions at 1 m intervals through the
seam, 14 offline renders compare raw RGB-D and the coherent material. The
same fitted world-floor points are reprojected between each successive
camera pose (93,185 common pixels per step, six translations). The mean
pairwise absolute RGB change is 0.009095 raw vs 0.002771 coherent (69.5%
lower); mean of the six median changes is 0.001743 vs 0.001307. This tests
motion consistency of the same known geometry; it is not photographic
accuracy or independent survey validation. In particular, the coherent
material's higher heldout-view pixel error is still reported in checkpoint
98. The result validates using stable common geometry for walking, not
declaring the scene lifelike or automatically scaling this ablation.

Latest v0.98 offline HTML includes the new **2026 coherent 35 m pilot** and
all previous compact playable modes. Build and actual mapped-route menu
test passed; no network requests were observed in offline tests. The
verified ZIP sha256 is
06621c8c4586be31ddd99d0bef15cde93da0543ec41b9524a69bf4429a002b93
(35,406,776 bytes; no token, raw provider mesh/cluster binaries, or original
holdout images included). The original HTML within the ZIP matched the
tested file exactly. The ZIP and real render comparisons were prepared for
the project owner rather than committing a redundant embedded build to Git.

Next gate: train a view-dependent representation on the short captured
segment with exactly the same whole-image holdouts, using substantially
better near-field static fusion and sufficient compute (a practical GPU).
Preserve separate collision geometry, remove moving people from training,
and score at both source-level holdouts and low/offset novel-view stress
tests before expanding across all 199 buffered cameras.

### Checkpoint 100 — calibrated Gaussian optimization training set
The same 35 m pilot is reduced to a western 88° perspective sector at
384 px (ten training positions and three entire holdout positions). 118,877
training-only accepted voxel seeds were reduced to 36,000 anisotropic
Gaussian primitives with local PCA axes and initial scale estimates.
Thirty-four to forty-four thousand pixels per heldout/training view have
projected seed support; training depth supervision is actual cross-checked
stereo. The heldout photos and their features are not packaged for training.
Camera poses remain the shared provider prior.

The trainer implements differentiable projected covariance and sorted,
front-to-back alpha compositing in ordinary PyTorch, with geometry, scale,
opacity, DC RGB and first-order view-direction coefficients optimized.
This is inspired by [Kerbl et al., 2023](https://arxiv.org/abs/2308.04079)
but uses its own bounded-kernel renderer rather than the official CUDA
rasterizer or density-control algorithm. A dedicated user-approved 4 GiB
NVIDIA RTX 500 Ada GPU experiment is being set up; no optimized result
has yet been claimed. Full-image holdout reference colors remain on the
evaluation computer.

### Checkpoint 101 — first actual optimized view-dependent Gaussians
A 36,000-primitive CPU experiment at 320 px ran 300 gradient steps while
the dedicated GPU was being prepared. It is the same western-sector
calibrated split, with 3 complete photographs withheld; the saved model
renders the heldout camera poses without accessing their pixels. On the
predeclared static seed-supported mask the mean heldout MAE decreased
0.11669 → 0.08026 (31.2% reduction), mean PSNR 15.47 → 18.01 dB, and
alpha coverage >.35 increased 86.3% → 97.1%. On all eligible static
pixels (including unsupported holes), MAE decreased 0.15840 → 0.13100
and alpha coverage increased 60.5% → 69.2%. This is the first measured
trained view-dependent improvement with genuine whole-photo holdouts;
large gray gaps remain and the model is not a complete scene. Ground,
water, moving people and sky are not trained in this sector.

The same dataset is now running on the owner-approved RTX 500 Ada
laptop GPU through isolated Python 3.11.9 and PyTorch 2.7.1 CUDA 12.8.
Actual CUDA matrix multiplication verified. No full original holdouts
are transferred to the training computer. Official installation source:
https://pytorch.org/get-started/previous-versions/ and Python NuGet package
https://www.nuget.org/packages/python/3.11.9.

### Checkpoint 102 — 1,200 GPU optimization steps and withheld-view validation
The first 36,000-primitive GPU model trained at 384 × 384 in 157 seconds
(peak torch GPU allocation approximately 380 MiB; driver overhead separate).
Mean training fit MAE decreased 0.12757 → 0.05312. Mean of three wholly
heldout, predefined static seed-supported regions: MAE 0.12283 → 0.08165
(33.5% reduction), PSNR 15.07 → 17.64 dB, alpha above .35 86.6% → 98.6%.
Across all static pixels, including those lacking initial measured coverage,
MAE 0.16520 → 0.13180 and alpha coverage 60.7% → 72.5%. These are actual
optimized radiance renders, not projected original heldout photos. The
near vegetation and upper historic architecture are improved, while
the modeled western scene remains incomplete and sky halos remain visible.
GPU is idle following the first run. A second, 512-pixel training-only
dataset is prepared with 85,000 candidate measured seeds, residual-guided
density increase and a sky-alpha silhouette constraint. Its results are
not yet known.

### Checkpoint 103 — residual-guided densification
Selected 22,000 additional measured seeds from training residuals and
visibility, bringing the prior 36,000 trained primitives to 58,000. The
512 × 512 refinement used 900 gradient steps in 143.6 s (peak torch
allocation 652 MiB), with a sky-alpha penalty. The three whole-image
holdouts remain excluded from training. Compared with the **prior trained**
model at the same resolution, seed-supported MAE improved 0.09432 → 0.08114
(14.0%), PSNR 16.94 → 17.63 dB, and alpha coverage above .35 94.1% → 98.2%.
All-static MAE improved 0.14384 → 0.13292 (7.6%), with alpha coverage
67.2% → 71.7%. This is additional independently measured progress;
large gray regions and missing near foreground remain. No ongoing GPU
process remains on the owner's laptop.

### Checkpoint 104 — real browser Gaussian renderer
Packed the exact learned parameters (prior 36k and refined 58k) into
losslessly compressed chunks. The offline WebGL renderer projects each
anisotropic covariance into a screen-space ellipse, applies first-order
directional RGB and depth-sorted alpha compositing. Six heldout browser
renders (both models at all three poses) agreed with the training renderer
to within 0.00567 mean absolute normalized RGB; three additional lateral
and eye-height visual probes rendered without errors or external network
requests. These are full 3D parameters, not a sequence of still frames.
No heldout photo is embedded. The strip is bounded to 35 m; the western
sector excludes incomplete ground/sky and the east-facing city. Gray is
deliberate unsupported coverage. The previous coherent and 490 m mapped
walk remain available. The next priority is training complementary
sectors and integrating static near-field geometry with the learned
radiance model; only then should the pilot be expanded in length.

### Checkpoint 105 — offline mode navigation
The read-only status overlay no longer intercepts lower mode buttons on
shorter desktop displays. The actual compact HTML main menu opened the
Gaussian renderer, toggled 36k/58k models, entered eye-height inspection,
and returned to the coherent pilot at 896 × 560, with no network requests
or JS errors. The mapped 490 m scene also loaded and connected terrain
was verified. The release ZIP contains the same fixed offline HTML.

### Checkpoint 106 — whole-panorama split and shared 360-degree seeds
The 35 m pilot now prepares four heading crops (west, north, east, south)
from each of ten original training panoramas. Three original panoramas are
still held out in their entirety (12 evaluation crops). 218,401 accepted
static stereo samples produce 118,610 filtered voxels, with 42,000 novel
measured seeds selected for a single shared model. These extend the
prior 58,000 trained western splats: 5,282 near railing/fixture seeds,
681 conservatively stereo-supported distant eastern skyline seeds, and
36,037 western/longitudinal seeds. The dense construction preserves
whole-image holdout and admits no unobserved sky, moving crowds, or water.
The actual eastern skyline coverage remains sparse; a continuous
photographic background and physical water/ground are distinct from the
learned 3D reconstruction. Training is the next step; no optimized result
has yet been claimed.

### Checkpoint 107 — contiguous northern capture acquisition
Retrieved and decoded all 16 original 7680 × 3840 panoramas from z=-61.8
to -104.9 m in the same November 2026 Mapillary sequence as the previous
pilot's north end. Each original has a checksum; the acquisition report
contains IDs, byte counts and hashes only, not access tokens or source
images. The processing window includes four shared previously calibrated
positions (one prior holdout); three new whole-photo holdouts are
predeclared at about -66, -83 and -98 m. Both blocks use the same local ENU
frame and existing provider cluster. The new images are not yet a
reconstructed surface. This is a material step toward a contiguous
~80 m rather than isolated 35 m experience.

### Checkpoint 108 — unified 81 m ground and whole-photo evaluation
All 20 northern-block poses registered in the same ENU coordinate frame;
four exact shared positions agree numerically with the earlier block.
The union is 29 photos (23 training, six whole holdouts) spanning about
82 m. One robust shared plane fitted from 164 training ground feature
matches has 2.7 cm median and 8.4 cm P90 residual on forty withheld
matched features. The 5.5 cm texel atlas has 1,064.2 m² of mutually
supported photographic pavement, including 747.0 m² with three or more
supporting observations. On all six whole withheld photos, median RGB
error on mutually evaluable ground pixels is lower than a single nearest
photo projection. This does not establish independently surveyed height;
atlas holes remain transparent. The northern dense surface reconstruction
is still processing.

### Checkpoint 109 — actual four-heading GPU optimization
The 100,000-primitive shared geographic model completed 1,600 gradient
steps on the owner-approved RTX 500 Ada in 132.4 s; peak PyTorch allocation
846 MiB. Final mean training fit MAE 0.06187. Across 12 crops from three
whole withheld panoramas, mean seed-supported MAE improved 0.1610 (prior
western model) → 0.1327 (new measured seeds) → 0.0970 (trained shared model)
and all-static MAE 0.1900 → 0.1828 → 0.1660. All-static alpha coverage
33.8% → 41.1% → 47.6%. Per-heading all-static coverage: west 79.1%,
north 41.4%, east 14.1%, south 55.8%. These percentages explicitly include
static portions outside measured coverage, and the east skyline is still
very incomplete. The previous west alone improved on held-out all-static
MAE from 0.1283 to 0.1207. The new model does not include sky, water,
pavement or moving people. One shared model, not separately blended
directional images. GPU verified idle after completion.

### Checkpoint 110 — long-baseline measured eastern skyline
A dedicated rectified east-facing plane sweep used the enlarged 81 m
camera network, six reference positions and independent comparisons with
~21.7–46.0 m selected baselines (allowed range 15–66 m). At 1024×512,
213,037 architectural depth samples passed cross-reference consistency,
155,936 with two or more agreeing reference views. The genuine depth
maps now separate the Oriental Pearl Tower, Shanghai Tower and multiple
intervening buildings. Whole panorama holdouts remain excluded; no
monocular or geographic depth fill has been labeled measured. This is
still partial and has internal rather than independent survey validation,
but it is a large improvement over the 681 sparse eastern seeds.

### Checkpoint 111 — streamed connected 81 m route and trained 360° hybrid
Northern 1280×640 refinement yielded 408,602 cross-supported samples
across 13 new training cameras. The packed 1024×512 observed-depth
surfaces contain 412,641 measured pixels after combining fine/coarse
support. Twenty-three source nodes are in a single metric corridor
81.23 m long, with a six-node LRU cache; measured-only mode excludes
fallback and ground completion. The inferred rail fit has 244 static
fence/pole samples from seven views and 33.5 cm median residual; the
longer rail is approximate. The route test crossed 813 sampled steps
with maximum spatial step 11.4 cm, loaded and evicted source
neighborhoods, and rendered six locations and a measured-only probe
without network requests. The display floor feathers measured texture
edges into an explicitly inferred repeat stone completion.
The trained 100k four-heading model is also playable in the 35 m hybrid
with actual learned-only mode and depth-aware compositing against fixed
physical ground and fixtures; the prior coherent scene remains exposed
as a comparison. These separate experiments do not claim a complete
photolike walk or a trained northern Gaussian field.

### Checkpoint 112 — trained long-baseline 3D skyline
The 213k cross-supported measurements were voxel-fused to initialize
65,000 Gaussian primitives. Twenty-three training panoramas supply actual
640×640 east-facing crops; six complete original panoramas are withheld.
The owner-approved RTX 500 Ada completed 1,300 gradient steps (about
three minutes, peak 822 MiB, then verified idle). Heldout seed-supported
mean MAE 0.11062 → 0.05369 (51.5% reduction), PSNR 16.00 → 21.65 dB,
coverage 81.1% → 99.5%. Across all eligible static pixels (including
previously unsupported areas), MAE 0.16449 → 0.12274 (25.4%) and coverage
50.0% → 64.8%. The skyline now forms a coherent recognizable learned
radiance field at independent viewpoints over the longer corridor.
Remaining silhouette halos, hidden building sides, incomplete shoreline
and foreground remain unresolved. Water and sky are not learned.

### Checkpoint 113 — integrated learned skyline and offline navigation
The independently trained 65,000-splat skyline is now composited into
the connected 81.2 m route and 35 m hybrid, using near-depth occlusion
and confidence-weighted opacity. All six actual heldout WebGL renders
match the training renderer within 0.00450 normalized mean RGB error.
Six integrated before/after real browser renders across three positions
passed, without external requests or JavaScript errors. The connected
viewer retains the six-node source cache. Isolated learned-skyline and
measured-surface modes expose missing coverage rather than hiding it.
The nearest rail and ground retain estimated physical completion; several
floating lamp fragments are replaced by complete approximate fixtures
informed by the previously fitted lamp locations and extrapolated spacing.
The full 490 m mapped walk remains available, and the full photolike
goal is explicitly unfinished.

### Checkpoint 114 — measured lamp positions across the connected route
Reproject the published B=255 stereo depth for all 23 training panoramas,
without using inferred depth or any held-out geometry. Seven elevated point
clusters are found near the river rail; six lamp shade centers triangulate
from 5–10 original training photographs, with median per-fixture residuals
0.49–3.93 pixels at 3840×1920. The -103 m candidate did not pass the
cross-view fit, and the wide interval around -64 to -84 m has no validated
lamp center. Do not invent uniform spacing through this interval. The
fit is a provider-relative 3D measurement; the shade sizes include bright
glow and the heights depend on the fitted floor datum. Automatic holdout
centroid matches are a diagnostic, not manually labeled ground truth.

### Checkpoint 115 — visible-depth compositor and measured lamp placement
Integrate the six fitted lamp shade locations. Remove the arbitrary
repeating lamp lattice, use tapered 3D shades with glow and reduced
solid dimensions (the apparent photograph includes optical bloom).
The rail and remaining pier placements are still estimates. Resolve the
depth of the same surface selected by the streamed 3-source compositor,
preferring multi-camera agreement while preserving high-confidence
near occluders. This resolves a mismatch where the Gaussian overlay
previously used a different depth texture from the displayed surface.
The verified 81 m route, 813 sampled steps, bounded six-node cache,
six station screenshots and measured-only offline render passed.

### Checkpoint 116 — the entire connected route training dataset
Restore the 29 verified original panorama files and frozen provider-relative
camera poses. Decode only the published direct-stereo flag from saved depth
images; no inferred depth, shared floor or holdout depths enter training.
Re-segment source photos and train across four sectors of 23 training
panoramas, with six complete photos (24 sector crops) excluded. From
485,011 static direct-stereo input samples, select 55,116 additional
anisotropic seeds, 42,004 supported by multiple distinct captures.
Warm-start from the prior trained 100,000-point 35 m model; avoid adding
far skyline duplicates (already independently trained). Total 155,116
Gaussians, 92 training crops. Novel-view results pending actual optimization.
The data restoration script makes this repeatable from GitHub geometry.

### Checkpoint 117 — next southward capture block
Acquire and checksum 22 original panoramas (17 new, 5 overlapping).
Recover the official shared provider-relative poses using the same ENU
frame. Five exact overlap poses and their train/holdout assignments agree
with the earlier 81 m capture. The combined camera network now covers
approximately 127 m longitudinally, with 37 training cameras, nine
whole-photo holdouts. The three new holdouts were frozen before fitting;
no image pixels were used to choose them. This is acquisition/calibration,
not yet an extension of the playable route.

### Checkpoint 118 — shared 81 m Gaussian field trained
2200 steps, 384-pixel four-heading training, 155,116 anisotropic Gaussians.
RTX 500 Ada Generation Laptop GPU, 1410.7 MiB peak allocated, 267.5 s at
last optimizer step. Evaluation on six entirely withheld panoramas
(24 rectified crops): supported static MAE 0.1545 → 0.1055 (31.7%),
all-eligible static MAE 0.1932 → 0.1627 (15.8%), alpha coverage 36.4% →
52.6%. Northern three panoramas improved 0.1995 → 0.1113 supported MAE
(44.2%) and 24.9% → 51.6% all-static coverage. West static coverage
83.4%. East remains sparse in this near field (18.5%); the dedicated
long-baseline skyline model is separate. Prior is the previous 35 m
shared field; initial is prior plus 55,116 measured seeds; optimized
is actual trained radiance. Missing geometry and dynamic people remain
excluded; this is not the full photorealistic scene.

### Checkpoint 119 — combined south/north photographic pavement
The independent south ground fit uses 18 training panoramas and four whole
holdouts. Matched-feature held-out median vertical residual 3.82 cm;
all four whole-photo ground appearance comparisons beat projecting the
nearest source alone on common supported pixels. The two independently
fitted planes differ by roughly 4–5 cm in the overlap near the walking
center. Resample at 5.5 cm, combine only observed supported texture,
and blend the plane over 10 m. Total directly observed union 2061.9 m²
(229.3 m² overlapping support). No texture is called observed in missing
areas; separate display-only completion fills them. New connected
walkthrough integration follows after the stereo images are ready.

### Checkpoint 120 — measured static depth for 46 m south extension
Fourteen new training panorama positions produce 256,535 coarse
cross-validated depth samples and 753,603 refined samples, including
436,802 at less than 20 m and 509,019 cross-supported by at least two
neighbor depth maps. The four overlap training cameras are processed
for validation but their existing runtime assets remain unchanged.
All nine combined whole-photo holdouts remain excluded. These are
per-camera samples (not unique vertices, not ground-truth survey).
Pack only observed depth into the streamed source blocks; dynamic
subjects, sky, unsupported holes and common ground are handled apart.

### Checkpoint 121 — trained 81 m foreground running offline in WebGL
Pack the actual 155,116 Gaussian field losslessly, render it in the
connected walk and optionally inspect the learned coverage alone.
Nine withheld WebGL renders match the training renderer with maximum
mean absolute RGB disagreement 0.00606 on [0,1]. Eight translated
walking-height integrated comparison renders, six-node cache and
offline request checks passed. Use the same selected visible depth for
occlusion; keep the separate far skyline field, clipping duplicate far
points from the near field only when compositing. Learned foreground
is optional because halo, blur, missing lower architecture and
floating fragments remain; photographic mesh detail can be sharper.

### Checkpoint 122 — 127.4 m connected route playable
The 37 training-camera source cache now includes 14 new measured-only
south RGB-D layers with 490,387 packed observed depth pixels. Existing
north objects and all nine whole-photo holdouts retain their identities.
The merged ground uses continuous interpolation between the independently
fitted planes. The connected route passed 1,275 walking samples, a
maximum sampled displacement of 0.1141 m, seven actual eye-height
browser views, measured-only mode, maximum six resident source nodes
and 19 cache evictions, with no external network requests or browser
errors. The 81 m learned field remains optional and is applied only
inside its original trained interval; the new south block is untrained
stereo, approximate physical geometry and explicitly inferred appearance
fallback. The 490 m mapped walk remains playable separately.

### Checkpoint 123 — actual menu and resumable training checkpoint
The actual mapped scene menu opened the trained 81 m route; learned
foreground, learned-only, north-end and measured-only controls passed.
The actual extension button opened the 127 m route, with 37 training
IDs and no browser errors or external network requests. The private
prepared-data checkpoint was independently restored: 46 calibrated
panoramas and 1,433,844 directly supported depth samples; all validity
masks and agreement counts identical, maximum float32 depth repacking
error below 0.061 mm. No holdout depth included. The next session can
resume true reconstruction without re-downloading or segmenting these
images. This does not meet the final lifelike target yet.

### Checkpoint 124 — additional southern capture network
Acquire 32 original-resolution 360-degree panoramas, including 26 new
ones in the same Mapillary sequence and six exact overlap poses. Preserve
all previous train/holdout assignments and predeclare four new whole
holdouts. The calibrated network covers about 208 m longitudinally with
59 training panoramas and 13 whole-photo holdouts. This is capture
coverage, not yet completed reconstruction; the prior 127 m route is unchanged.

### Checkpoint 125 — route-aware 127 m foreground training dataset
Use the restored 46-panorama checkpoint, retain the 155,116 previous
learned Gaussians and select 90,000 additional measured seeds from
814,163 static stereo input samples. Local voxel density follows distance
to the actual meandering camera corridor rather than a single old center.
9,019 added seeds are near the river railing/fixtures; 80,981 cover
western and longitudinal geometry. 29,147 of the added seeds correspond
to multiple distinct source cameras. The merged piecewise pavement
height removes ground points and the busy walking lane is conservatively
masked. Four 448-pixel headings from 37 training panoramas; nine whole
holdouts (36 crops) excluded from the training package. CPU-resident
training images avoid loading the full larger corpus into GPU memory.

### Checkpoint 126 — 127 m long-baseline skyline stereo
Use nine reference positions selected across 37 training panoramas and
15–66 m baseline comparisons, with all nine holdout panoramas excluded.
Recover 364,375 cross-supported far-city samples (282,855 supported by
at least two independently reconstructed reference depth maps), up from
213,037 in the 81 m experiment. Actual skyline depth separation is
preserved, not a panoramic background. Training and novel-view
evaluation of the extension remain pending.

### Checkpoint 127 — expanded skyline radiance training dataset
Warm-start the earlier trained 65,000-Gaussian far-city field with
40,000 newly selected measured seeds from the longer baseline geometry.
Prepare 37 training views at 640 pixels and nine complete withheld
views (excluded from fitting). The far skyline is still separated
from the shared near field. Comparing prior, added-seed initial and
optimized render at identical holdout poses will quantify the change.

### Checkpoint 128 — three-band measured pavement
The independently fitted far-south ground plane has 2.93 cm median
held-out matched-feature vertical residual. Merge the observed atlas
with the existing two bands over a ten-metre overlap, retaining both
prior plane transitions rather than replacing the existing ground.
4,238.8 m² directly observed union; 361.7 m² new overlap support.
The display-only completion is separate and unsupported holes remain
explicitly unobserved. Geometry and static source packing follow.

### Checkpoint 129 — 127 m shared field trained and independently checked
245,116 Gaussians, 2,024 optimizer steps at 448 pixels, 7-minute training
cap, 1,518.4 MiB peak allocated. Nine whole-photo holdouts (36 crops):
supported MAE 0.1387 to 0.1077; all-static MAE 0.1789 to 0.1584;
all-static coverage 45.5% to 55.2%. The three newly added southern
holdouts improve supported MAE 0.1800 to 0.0999 (44.5% reduction),
all-static MAE 0.2039 to 0.1513, and coverage 35.7% to 56.2%.
Previous six holdouts also improve rather than regress in aggregate.
Nearby incomplete foliage, silhouette halos, and omitted moving people
remain; separate skyline optimization improves the far east sector.

### Checkpoint 130 — indexed Gaussian rendering
A single immutable float texture stores Gaussian parameters, and a
sorted instance index is the only attribute re-uploaded on a heading
change. Four actual WebGL reference comparisons on the same 155,116
Gaussians yielded byte-identical framebuffers with the previous
attribute renderer. The sort upload changes from 15,511,600 to
620,464 bytes (96% reduction); this is a byte-count reduction, not
a measured frame-rate claim. New larger fields use this option.

### Checkpoint 131 — dense stereo over the next 81 m
The 22 new training positions yield 1,387,774 refined mutually supported
static depth samples, including 950,510 within 20 m of a source camera,
and 939,406 supported by at least two neighboring depth maps. These are
per-view depth observations, not unique vertices or independently
surveyed positions. The tentative river-side fence fit found insufficient
multi-camera fence support, so its path-relative rail is explicitly
approximate and constrained outside the walking corridor.
Ten actual illuminated lamp shades were independently triangulated
across six to fourteen distinct training photographs, with per-fixture
median reprojection errors 1.18–4.76 px at 3840×1920. The added
approximate rail follows these actual lamp positions rather than an
invented straight extrapolation; proximity of a lamp to a fence is a
modeling assumption, not a measured fence centerline.

### Checkpoint 132 — 105,000-Gaussian skyline trained
At 640 pixels and 1,161 steps, the 127 m warm-start skyline improves
supported-region MAE across nine wholly withheld views from 0.0808
to 0.0592 (26.7%) and all-static coverage from 68.9% to 78.1%.
The three newly added southern views improve supported MAE
0.1015 to 0.0596 (41.3%) and all-static coverage 76.8% to 88.0%.
Previous six views also improve in aggregate. The physically separated
far field is still incomplete; no river, sky or unobserved buildings
are claimed reconstructed. Both bounded GPU runs are complete.

### Checkpoint 133 — 127 m foreground runtime verified
The 245,116-point near field runs using the indexed WebGL path.
Six wholly withheld camera render comparisons agree with the training
renderer at small mean absolute RGB error, and six walking-height
before/after comparisons, source cache and no-external-network checks
passed. The learned foreground remains optional: it improves the
recognizable architecture and foliage but has incomplete lower surfaces
and halo/floating artifacts. The longer skyline and route extension
are integrated separately.

### Checkpoint 134 — the connected 208.2 m walkway is playable
The 59 training-camera cache includes 22 newly packed far-south measured
RGB-D layers, 742,882 directly supported depth pixels, and the third
observed pavement band. The 127 m learned foreground and skyline are
available together; both are restricted to their original trained
interval when compositing into the expanded route. Ten triangulated
southern lamp shades guide the approximate physical rail, maintaining
at least 1.92 m sampled rail clearance. 2,082 route navigation samples
passed (maximum displacement 0.1141 m), seven walking-height WebGL
views and measured-only mode passed, maximum six resident source
nodes and 19 evictions, no browser errors or external requests.
Three newly added skyline holdout WebGL renders agree with the
training renderer within 0.00460 mean RGB error. The 208 m route
has not yet been jointly trained for its new 81 m section.

### Checkpoint 135 — actual extension menu and prepared-data recovery
Actual 127 m route menu opened the new 208 m capture; trained foreground
control, 59 training IDs and offline navigation passed with no errors or
external requests. Private resumable capture archive validates 72
calibrated panoramas, 59 training and 13 wholly withheld, and 2,821,618
direct measured depth samples with exact masks, agreement counts and
float32 depth values. No holdout depth is present. This allows continuing
training without re-downloading and re-segmenting source photographs.

### Checkpoint 136 — next 208 m learned field dataset prepared
The prepared 208 m network now has 236 four-heading training crops at
448 pixels and 52 evaluation crops from 13 wholly withheld panoramas.
Warm-start the optimized 245,116-point 127 m field with 120,000 new
measured seeds selected from 1,376,243 static stereo samples. This
gives 365,116 candidate Gaussians, with 36,083 of the new seeds
supported by multiple source captures. The route-aware seed filter
uses all three continuously joined measured ground bands. Training
package excludes all heldout colors. This checkpoint prepares the
next optimization, not an already optimized 208 m model.

### Checkpoint 146 — the 208 m learned foreground browser integration
Joint 365,116-Gaussian optimization: 1,552 steps, 448 px. In four new
whole-photo holdouts, supported-region RGB MAE 0.1893 → 0.0932, all-static
coverage 33.48% → 56.12%. All thirteen holdouts improve in aggregate.
Six offline WebGL withheld renders match training-renderer images within
0.00466 mean RGB, and six walking-height comparisons render. The learned
foreground remains optional: nearby foliage, occlusion holes and halos
are visible. The western stone seating strip is an estimated profile
supported by 20 low wall/vegetation stereo clusters over 76 m.

### Checkpoint 148 — 286.5 m playable capture; learned 208 m skyline
The fourth dense block adds 25 training nodes, 1,407,765 supported refined
depth samples (806,958 within 20 m), and 869,799 packed source depth pixels.
Four joined fitted pavement regions contain 6,172.6 m² observed texture.
The 155,000-splat skyline trained 887 steps at 640 px. Four new full-photo
holdouts have 37.3% lower supported-region RGB error and 91.65% all-static
coverage; prior nine photos improve slightly. Three offline heldout
skyline renders agree with the training renderer within 0.00463 mean RGB.
Seven eye-height stations and 2,866 navigation samples passed; the
source cache stayed bounded to six, with 19 evictions, minimum approximate
rail clearance 1.79 m. The additional 78 m is not trained. Both models
are restricted to the earlier 208 m interval.

Conservative view-frustum instance culling gives identical framebuffer
bytes on four tests, saving 25.6–98.0% of instances depending on heading.
The final coherent mode filters torn near-river fragments against the
approximate physical rail, while measured-only preserves validated
triangles. It is a stability tradeoff, not evidence of more measured
geometry. Crowds, fine near foliage, water, disocclusion and higher
resolution remain the main visual limitations.

### Checkpoint 159 — connected northern 383.7 m capture
Thirty-two additional original panoramas, four exact overlap poses and
five new whole-photo holdouts yield 111 training cameras and 22 holdouts.
The 27 new training sources recovered 843,888 supported stereo samples
(353,338 within 20 m) and 782,372 packed measured pixels. Five joined
pavement bands cover 7,582.7 m² directly observed area. Nine independently
fitted northern lamp shade centers guide the provisional railing.

Joint 286 m foreground: 465,116 Gaussians, 1,548 steps at 448 px.
In four newly held-out photos, supported-region RGB MAE 0.1957 → 0.1073,
all-static coverage 22.53% → 47.07%. Six actual WebGL holdout renders
agree with training renderer within 0.00463 mean RGB. Six translated
views passed, and the learned foreground remains optional.
Joint 286 m skyline: 205,000 Gaussians, 674 steps at 640 px. New whole
holdouts supported-region MAE 0.1527 → 0.08635, all-static coverage
85.57% → 90.20%. Both learned fields remain bounded to the original
286 m interval.
The cross-view water appearance uses actual corroborated nearby source
photographs over an approximate river plane. Three completely withheld
source photos have approximately 71.8% lower mean RGB error in the
predefined water-only region. Reflections are appearance samples, not
dynamically simulated or reconstructed surfaces.

A local northern warm-start tile selects 97,312 exact prior Gaussian
indices plus measured new seeds, allowing 640 px optimization while
retaining the remaining global field unchanged. Future merge replaces
these retained indices and appends new points after independent validation.
This is a preparation for higher-resolution training, not yet a trained tile.

### Checkpoints 161–168 — entire target interval captured and playable
The verified November 2026 camera network now spans 495.78 m, exceeding
our intended 490 m longitudinal extent. There are 144 training panoramas
and 28 fully withheld panoramas. Two nearly stationary low camera centers
were excluded at a sequence junction. The 33 new training sources recover
1,406,829 supported refined depth samples (702,766 within 20 m). Six
pavement regions contribute 10,798.9 m² observed area; the new plane
agrees within 3.5–4.7 cm across the predecessor overlap. Twelve new lamp
shade locations triangulate with ten extending the approximate rail path.
The full route has a direct menu entry; 4,958 navigation samples and seven
walking-height views passed, along with learned and measured-only renders.

The independently trained 640 px northern tile replaces exact indices in
the existing global field and adds 95,000 points. The combined field has
560,116 Gaussians over the previous 384 m; browser delta streaming keeps
unchanged global assets in place. Three new west-facing whole-photo views
show substantial RGB error improvements; two overlap views are nearly
unchanged, and two earlier southern views were byte-identical. The
205,000-Gaussian skyline remains trained over 286 m. New full-length
skyline stereo recovers 746,017 points, with 593,976 multi-reference.

**Quality is not yet near-lifelike.** Close ground patches are visibly
blurred, rail details are estimated, many trees and disocclusions tear,
and crowds remain missing. Prioritize high-resolution local pavement tiles
and geometry/appearance fusion, avoiding the current blurry semantic
fallback. There is a single continuous *dusk* capture; the day and night
appearance goals are not equivalent to changing the global brightness.

For a future cross-lighting pilot, the official Mapillary catalog yielded
an actual April 2025 daytime pedestrian plaza sequence (24 views, about
14 m longitudinal span) and November 2025 illuminated night pedestrian
sequence (37 views, about 10 m) in a nearby central/southern plaza area.
Their source images show the actual skyline and paving; pose alignment
remains unverified. No additional full-route spherical day/night sequence
was found in the queried footprint. The owner-authorized iPhone media and
older licensed photographs remain useful supplemental appearance sources.

### Checkpoint 170 — pivot to a native-resolution quality pilot
A 36.8 m southern segment now has 110 rectified 1536×1536 training
views from 11 complete original panoramas, and 20 independently withheld
views from two different panoramas. Source images are the original
7680×3840 privacy-blurred captures, not the 3840×1920 prepared copies.
252,026 deduplicated measured near/mid-field seeds initialize a standard
COLMAP-format dataset. PyCOLMAP loads both reconstruction files with
110 and 20 registered camera poses, respectively; the coordinate
round-trip error is below 2e-14 m. These are supplied camera poses and
stereo seed points with empty feature tracks, not a new COLMAP solve.
The earlier trainer explicitly caps projected covariance and fragment
kernel sizes, fixes 3D axes, and does not adaptively split or duplicate
Gaussians. It is an experimental bounded PyTorch implementation, not the
production tiled 3DGS rasterizer. It now needs a full adaptive-densification
training experiment at native resolution before scaling further. Keep
training and evaluation archives separate; compare all eligible static
pixels and near-zone performance on original heldout photos, then inspect
translated eye-height camera motion with fallback disabled. Assess actual
foreground coverage, holes, halos and parallax, not a single best screenshot.
No GPU training of this new pilot was attempted after the owner closed
the laptop. Photorealism is not guaranteed by geographic coverage alone.

### Adaptive native CPU reconstruction (overnight preparation)
The previous fragment renderer remains available but is not the quality target. The
new `scripts/train_photoreal_adaptive.py` uses oriented anisotropic Gaussian
covariance, perspective EWA, depth-sorted alpha compositing, degree-2 spherical
harmonics, masked RGB and coarse structural loss, and adaptive splitting/cloning
and pruning with per-parameter Adam moment preservation. A native OpenMP tiled
CPU rasterizer provides analytic gradients without a CUDA dependency; the
optional gsplat adapter uses the same parameter convention. The native CPU
backend is a reference implementation, not a claim of equal throughput or
quality to optimized CUDA kernels. Interior finite-difference checks across
18 parameters have maximum normalized disagreement 0.00816; direct compositing
agrees within 3e-8, and optimizer-state surgery passed. The actual 252,026-seed,
110-view pilot is training at 512 px on cloud CPU. The twenty independently
withheld crops are not loaded by the training command. Fixed gray background
indicates incomplete reconstruction, not inferred photography. The full
native-resolution data remain available (quality pilot, checkpoint 170).
The released Brush 0.3.0 binary provides an additional practical native GPU
alternative; Linux CLI help worked, but the cloud has no Vulkan adapter, so
GPU optimization remains untested. Windows release archive checksum verified.
See [Brush source and license](https://github.com/ArthurBrussee/brush/tree/v0.3.0)
and [gsplat](https://docs.gsplat.studio/main/).

### Morning GPU-ready portable trainer
The pinned [Brush v0.3.0 official Windows release](https://github.com/ArthurBrussee/brush/releases/tag/v0.3.0)
was downloaded and checked against the release SHA-256. There is no need to
install a second CUDA/Python stack for this alternative. Its source matches
mask filenames by image stem, so the training staging script verifies all
110 image/mask pairs and re-names the mask extension without changing any
pixel. The two complete holdout panoramas (20 crops) remain outside the
training directory. The portable command wrapper limits an initial run to
12 minutes, 1024 px, 600k Gaussians, SH degree 2, and exports every 250 steps;
only complete PLY checkpoints are accepted. An actual GPU forward/training
step remains to be tested on the owner-approved machine; the Linux release
reports no Vulkan adapter on cloud. Standard 3DGS PLY export/import preserved
all 252,026 test model positions, scales, quaternions, opacities and SH
coefficients exactly. The new code is a ready-to-test route, not a claim that
the GPU-trained result already exists.

### Better seeds, before higher-resolution training
The original 37 m near-field seed cloud has incomplete pavement and no far
skyline. On twenty previously frozen whole-photo holdout crops, we rendered
both the original initialization and a new initialization with 89,358
cross-observed pavement color samples on the fitted ground plane, 70,000
new measured far skyline seeds, 60,000 earlier train-only optimized skyline
centers and 8,746 directional sky appearance seeds at an explicit 3 km
assumed shell. The resulting 480,130 starting points improve all-static
mean RGB error from 0.18857 to 0.12100 (35.8%) and opacity coverage from
22.2% to 77.3%. Neither seed model has been adaptively trained for this
comparison; skyline prior centers were previously optimized. Sky is not
measured depth and the pavement plane is not survey data. All 28 global
holdout IDs were excluded from source selection. The displayed images
remain very blurred, but filling genuine observed support before training
is a material improvement. The augmented 1536-pixel train-only package
and exact initialization are ready for the next bounded training runs.

### Standard Gaussian browser viewer, independent of the old hybrid
`quality-viewer.html` and `src/photorealViewer.js` use Spark 2.4.0 / Three.js
for a proper anisotropic SH PLY viewer. `node scripts/build_photoreal_viewer.mjs`
produces a self-contained HTML with a local PLY file picker. Five actual
offline 512-pixel browser views passed, including the 252,026-point 100-step
CPU model, four calibrated headings at a withheld camera, a translated view,
and keyboard movement (0.307 m). No network requests or browser errors.
The 12k-point subset smoke test also passed. Initial CPU/WebGL mean RGB
difference was 0.1205; limiting off-axis projection and center visibility
to the corresponding bounds reduced it to 0.0575. The two renderers are
not pixel-identical, and large nearby splats remain a defect; the new CPU
training run also limits scale based on distance to training cameras.
This viewer is an optional diagnostic, not a replacement for the full
shoreline build or evidence of photorealism.

### Actual alternate lighting capture and geographic tile plan
The Mapillary archive has two original 4032×3024 perspective walks by
[filipb](https://www.mapillary.com/app/user/filipb), CC BY-SA 4.0, around
the same plaza (day April 24, 2025, and night November 15, 2025). All
24 daylight and 37 night files decoded at original resolution, with
separate frozen whole-image holdouts (19/5 and 30/7 train/test). The
provider camera parameters include radial distortion; rectification to
1536×1152 preserves calibrated focal length. Training-only multi-view SIFT
triangulation, filtering by positive depth and reprojection, recovered
1,401 day tracks (367 three or more views; median 0.295 px at 1024 width)
and 846 night tracks (260 three or more views; median 0.744 px). Neither
provider sparse point colors nor withheld RGB were used for those tracks.
Provider geographic/compass consistency is not independent accuracy.
There is genuine local coverage (approximately 19.3 m and 13.6 m
camera-center spans), but not full-route day/night coverage. Cross-time
registration to the dusk surface and dense reconstruction remain necessary.

A 13-tile core ownership plan spans all 172 calibrated dusk camera centers,
with ~38 m cores and 10 m training overlap on either side. Every camera
has exactly one core owner; each tile has at least one independently
held-out panorama. The entire row of globally frozen roles stays fixed.
Tile 08 covers the alternate-lighting plaza and is the next preparation
priority. Far skyline/sky should be shared once in the final scene, not
duplicated across overlapping local fields.

The second native-resolution tile (08, z93.35–151.48 m training overlap)
was exported from 22 original 7680×3840 captures: 200 calibrated 1536-square
training crops from 20 panoramas, with 20 crops from 2 whole-photo holdouts.
711,675 measured seeds were recovered; a 380,000-seed near-field-prioritized
voxel budget retains 173,543 points within 8 m for the low-VRAM trainer.
All 200 Brush masks and both archive split memberships were checked.
This is a GPU-ready input, not a trained tile. Ten separate cross-time
day/night-to-dusk PnP diagnostics were all rejected due to insufficient
depth-supported feature matches. No unvalidated cross-time correction
was adopted. More robust ground/skyline landmark alignment is needed.

### Native adaptive CPU training at 768 pixels
The cloud-only 14-minute run grew the augmented 480,130 seeds to 528,143
and completed 158 Adam steps. At step 150, all twenty frozen held-out
crops were evaluated at 768 pixels, with baseline and evaluation using the
same bounded projection. Mean eligible-static RGB error fell from 0.12204
to 0.07807 (36.0%); mean PSNR improved by 2.10 dB. However opacity coverage
fell from 75.4% to 68.5% and masked SSIM barely changed (0.6095 to 0.6120).
The actual renders show bright sky ringing and colorful floor artifacts,
even as far architectural appearance improves. The result is **not** accepted
as photorealistic or a default playable scene. Its value is a recovered
CPU checkpoint, real adaptive growth and a reproducible benchmark.
The next native run lowers SH learning rate, begins with DC colors, progressively
enables higher-order SH, isolates the directional sky prior from geometric
optimization, and uses a masked local SSIM term. The structural loss has
passed identity and excluded-region invariance checks. Retain the original
augmented seed package as a production GPU control; do not assume an early
CPU model is a better GPU warm-start until independently compared.

### Production GPU training works
The official Brush v0.3.0 Windows binary completed a real one-step
preflight using the RTX 500 Ada's Vulkan adapter, 110 verified training
images, 0 evaluation images and 480,130 augmented starting splats.
The exported PLY has finite parameters and coordinate ranges matching
the input. The 1024 px, 650k-budget optimization reached 1,000 steps.
On the same twenty wholly withheld crops, rendered at 768 px using the
same bounded standard-Gaussian CPU evaluator, mean all-static RGB error
decreased from 0.17457 at Brush step 1 to 0.06726 at step 1000 (61.5%);
eligible opacity coverage rose from 14.6% to 98.3%, and mean SSIM increased
from 0.566 to 0.655. This is a real learned radiance field, with substantially
better sky, real pavement pattern and architecture than the former CPU
experiment. Rail and horizon geometry are still visibly smeared and
people are excluded. It is not yet photorealistic; further optimization,
higher-resolution detail and translated eye-height checks are necessary.

### Tiled quality viewer and true walking height
The Spark viewer can now read a local folder containing a tile manifest
and disjoint PLY files. One renderer sorts the near and one shared far
layer together; a bounded three-near-tile cache evicts distant tiles.
A real 12,000-splat subset of the GPU-trained field was partitioned into
two near tiles with different local origins plus a shared far layer.
Actual offline WebGL comparisons loaded exactly 12,000 records in both
the single and tiled view; mean framebuffer difference 0.002565, not
pixel-identical. A four-near-tile test retained three adjacent tiles,
evicted near-00 across the route, loaded near-03 and preserved the shared
far layer. No browser errors or external requests. Actual keyboard
movement was 0.30 m horizontal; walking height is now estimated 1.7 m
above the photograph-derived common pavement rather than the elevated
survey camera. The far clipping plane is extended to 6.5 km for the
measured skyline and inferred far sky. This is tested streaming and
navigation infrastructure, not a claim of seamless independently
trained tile appearance.

The GPU wrapper now supports a resume iteration and periodic WDDM GPU
telemetry with a sustained 85°C cap. The exact PLY byte-completeness
validator accepted the real Brush preflight and 1000-step exports.
Selective restore of only requested tile depth records was tested on
38 training and 5 held-out images from tiles 07 and 09; whole-photo
holdout depth remains absent.

The neighboring native-resolution tile 07 has 18 training and 2 wholly
withheld panoramas (180/20 rectified 1536 crops) and 587,734 measured
initial points. A 380,000-point budget retains 167,656 within 8 m.
Verified all train masks and archive memberships. Complete original
panoramas for tiles 07 and 09 were acquired (43 unique original-resolution
photos). The parallel export path was exercised on a 4-panorama subset:
107,918 seeds, all 92 generated files exactly byte-identical to serial
export (manifest explanatory text excepted). The packaging fixture also
verified a separate train-only/holdout archive pair. This is a queue of
real capture to use as higher-quality optimization becomes validated,
not newly trained geometry.
