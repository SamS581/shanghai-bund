# Moving from an authored city to captured realism

The current scene reconstructs map footprints and public dimensions, and uses both local photo maps and optional projective textures. Its largest remaining error is missing real surface geometry and appearance from different viewing directions. Adding more procedural detail may improve visual appeal but cannot prove geographic fidelity.

## Imagery feasibility check (December 2026)
- [Nikolamikovic82, 4 August 2024 series](https://commons.wikimedia.org/wiki/File:The_Bund,_Shanghai,_1.jpg), CC0, files numbered 1–6: retrieved and visually inspected all six originals. Pictures 1 and 3 show the main east-bank skyline, 2 the Customs House and HSBC, 4 a different east-bank segment, 5 a monument, 6 another skyline angle with the monument. GPS EXIF absent in all six. Two similar distant skyline pictures and one detailed west-side picture do not constitute a continuous multi-view ground capture. Useful for landmarks, not a dense shoreline reconstruction.
- [Botev's July 2026 view](https://commons.wikimedia.org/wiki/File:Lujiazui_from_the_Bund_(1).jpg), CC BY 3.0 Poland: GPS-bearing independent comparison; see REFERENCE_VIEWS.md.
- [KartaView open imagery terms](https://kartaview.org/landing/open-imagery) describe CC BY-SA street imagery. Attempts to query the documented public Photo endpoint received HTTP 500 / a restricted-access response. No local coverage established; this is an access result, not proof that the route has no imagery.
- [UrbanScene3D](https://vcc.tech/UrbanScene3D): distribution and alteration restrictions plus noncommercial terms make the published data unsuitable for inclusion in this public repository. No data copied.
- [Horizon-GS](https://city-super.github.io/horizon-gs/) provides research precedent for combining aerial and ground views in city-scale reconstruction, not verified imagery of this route.

## Proposed captured-asset pipeline
1. Acquire a rights-cleared, overlapping walking capture of the 400 m route: multiple passes with views of pavement, rail, both street directions and facades; no capture of private areas. Use 360° or overlapping ordinary frames, with capture pose/EXIF where available, and record per-session license and attribution. Keep a distinct held-out pass. Verify local access and capture rules before commissioning work.
2. Register images and recover poses using [COLMAP SfM](https://colmap.github.io/tutorial.html) with sequence matching for video frames and optional retrieval matching across passes; inspect camera registration percentage, reprojection residuals and pose coverage. Ignore transient people, vehicles, water and sky as geometry.
3. Use the mapped coordinate frame and independently verified control points to fit a metric similarity transform. Report residuals for field control points excluded from fitting. Keep explicit walk surface and collision proxies in meters (not splat bounding boxes).
4. Train static-area Gaussian splats in overlapping chunks only if there is sufficient registered imagery and compute. Benchmark against dense multi-view stereo texture-mapped mesh, especially where repeated windows cause registration failures. Keep procedural water, sky, people and traffic dynamic.
5. Evaluate a Three.js-native [Spark renderer](https://sparkjs.dev/docs/overview/) for local mixed mesh/splat objects and [paged level-of-detail](https://sparkjs.dev/docs/lod-getting-started/) for large areas. Align chunks to the existing local coordinate frame; test occlusions at boundaries. Prototype with licensed actual data rather than calling synthetic geometry a scan.
6. Compare held-out camera views along the route. Measure landmark alignment, facade texture stability while walking, disocclusion artifacts and frame-time/memory on actual desktop hardware. Incrementally replace authored geometry only where the captured result beats it.

The existing renderer and offline version remain usable while capture quality is evaluated. No commercial imagery was purchased, no capture was commissioned, and no claim of a real Bund Gaussian splat is made.

## v0.21 — actual two-view feature and sparse geometry experiment

A quantitative test uses CC0 photos by Nikolamikovic82 from 4 August 2024: [photo 1](https://commons.wikimedia.org/wiki/File:The_Bund,_Shanghai,_1.jpg), [photo 3](https://commons.wikimedia.org/wiki/File:The_Bund,_Shanghai,_3.jpg), [photo 6](https://commons.wikimedia.org/wiki/File:The_Bund,_Shanghai,_6.jpg). EXIF timestamps 17:08:51, 17:12:02 and 17:25:33; all lack GPS. Original SHA256s respectively `cf6bdde159dcca338028d96a8dbf618b1d9065924db391dfede11508bd62cfc0`, `80bd40104f22711ac9fa865bb5c5085ee691f0d43e78598575a22d5b3f3b6052`, and `36ccdfb048fa154514dc47786431a33bb6e24a47435a81c8c29c2bf7413d02af`.

The reproducible `scripts/check_multiview_overlap.py` downsizes images to 1600 px, finds SIFT features, uses mutual 0.75-ratio matching, compares robust fundamental and planar homography models, estimates intrinsics from EXIF 35-mm equivalent focal length and centered principal point, and tests relative pose and triangulation. OpenCV 5.1.0, NumPy 2.5.5 and Pillow 13.0.0:

| Photos | Mutual matches | Fundamental inliers | Homography inliers | Approx. positive-depth sparse points | Median ray angle |
|---|---:|---:|---:|---:|---:|
| 1, 3 | 391 | 279 | 62 | 203 | 7.17° |
| 1, 6 | 45 | 25 | 19 | 17 | 1.40° |
| 3, 6 | 43 | 24 | 18 | 25 | 33.18° |

The first pair has promising overlap across distant facades; the other pairs have weak connectivity. The large ray angle for pair 3,6 is especially questionable given few matches and approximate intrinsics. EXIF equivalent focal lengths (35, 29, 28 mm) differ despite a shared 3.99 mm lens; crop, principal point, and distortion are unresolved. Repetitive facade features can produce geometric outliers. This is not an absolute position, scale, or density validation.

`data/reconstruction/pudong-sparse-pair-1-3.ply` is the actual unscaled 203-vertex two-view output (camera 1 coordinates, unit inter-camera translation, y down). Colors sample the CC0 source image. It is a diagnostic point set, not a registered metric cloud or Gaussian splat, and is not included in the viewer. Companion JSON records the run. No raw photos stored in repo. Neither image pair contains continuous near-field promenade coverage.

Reproduce: download three originals using the Commons filenames with underscores, install OpenCV, NumPy and Pillow, then run `python scripts/check_multiview_overlap.py INPUT_DIR OUTPUT_DIR`. Outputs include match visualizations, pairwise PLYs and stats. Next gate is additional overlapping views with measured poses or robust joint adjustment and reliable control points. Do not train a dense splat from these three photos alone.

### Reprojection diagnostic (same observations, not independent validation)
The triangulated pair 1,3 reprojects to its own observed keypoints with 0.468 px median error and 0.971 px 90th percentile at the resized input dimensions. This is a self-consistency check of the pairwise fit, not a measure of geographic or novel-view accuracy. Pair 1,6: 0.055/0.415 px; pair 3,6: 0.219/0.857 px. These low in-sample errors do not remove the limited baseline, weak matches and intrinsics ambiguities. Rerunning the experiment produced byte-identical PLY for pair 1,3.

## v0.25 — first locally registered actual facade surface

A Commons geographic search over the route vicinity returned 389 indexed files; 250 records' metadata were retrieved before rate limiting. A same-session group by Chainwit. shows the Great Northern Telegraph (Bangkok Bank) building from slightly different positions on 24 April 2024. The first four originals are self-published under CC BY 4.0: [01](https://commons.wikimedia.org/wiki/File:Bangkok_Bank_Building_in_Shanghai_(Former_Great_Northern_Telegraph_Building)_(2024)_-_img_01.jpg), [02](https://commons.wikimedia.org/wiki/File:Bangkok_Bank_Building_in_Shanghai_(Former_Great_Northern_Telegraph_Building)_(2024)_-_img_02.jpg), [03](https://commons.wikimedia.org/wiki/File:Bangkok_Bank_Building_in_Shanghai_(Former_Great_Northern_Telegraph_Building)_(2024)_-_img_03.jpg), [04](https://commons.wikimedia.org/wiki/File:Bangkok_Bank_Building_in_Shanghai_(Former_Great_Northern_Telegraph_Building)_(2024)_-_img_04.jpg). Other photos in the series were not downloaded after HTTP 429 and are not asserted to be registered.

### Measured reconstruction

CPU COLMAP 4.2.1, shared SIMPLE_RADIAL intrinsics (iPhone XR), masked transient foreground, exhaustive SIFT, incremental mapping and joint bundle adjustment. Initialization threshold relaxed to 3° to accommodate the limited baseline; no GPS position constraints used. All four registered, 4,631 sparse points, 16,769 observations, mean track length 3.62, mean fitted reprojection error 0.478 px. This is an in-sample error, not a metric accuracy guarantee. See `telegraph-sfm.json` for input hashes, final camera intrinsics and poses.

A similarity alignment uses photo-selected frontage spans and the **29.29 m mapped east-facing edge**, camera vertical vanishing points, an approximate ground anchor and a robust median façade depth. 4,583 points retained after spatial filtration. The GPS horizontal check (not used to fit) differed by 2.69–3.54 m at photos 02–04 (reported EXIF accuracies 5.65–6.77 m) and 19.84 m at photo 01 (reported accuracy 37 m). Manual anchor residuals are 0.62–21.86 px, so this is only approximate registration, not a geographic survey; the original camera paths are primarily forward motion with several almost identical positions.

A sparse 2.5D surface is triangulated in the façade plane with max 1.15 m edges, max 0.70 m depth span and at least three-image tracks. 3,348 retained vertices, 5,821 triangles, 432.48 m² sum of triangle areas. Texture from registered photo 02 with foreground masks. Gaps are deliberately not invented. This is actual captured triangulation, not dense MVS or Gaussian splatting. Scene's authored frontage is recessed 2.25 m **only in experimental capture mode** so the incomplete patch remains visible; normal daytime and night modes are unchanged. Captured illumination is baked, so this patch is night-only.

### Reproduce / inspect

Download originals as `01.jpg`–`04.jpg` (hashes in `data/reconstruction/telegraph-sfm.json`); Python environment with PyCOLMAP 4.2.1, NumPy, SciPy, Pillow. From project root:

```sh
python scripts/reconstruct_telegraph.py INPUT_DIR OUTPUT_DIR
python scripts/align_telegraph_capture.py OUTPUT_DIR/sparse/0 INPUT_DIR data/reconstruction
python scripts/build_telegraph_surface.py OUTPUT_DIR/sparse/0 INPUT_DIR data/reconstruction
npm run portable
CHROMIUM_PATH=/path/to/chromium node scripts/verify_captured_facade.mjs
```

In the viewer select **Captured night facade** or use `?weather=night&capturedFacade=1&captureView=1`. Optional `capturePoints=1` draws a diagnostic through-depth point overlay. All derived capture data/texture is CC BY 4.0, attributed to Chainwit. in the app and here. No raw photographs are shipped. The offline test rendered original, surface and point overlay through WebGL without external requests or page errors.

## v0.26 — coherent photo-derived relief surface
Raw sparse triangulation has visible gaps and discontinuities. A separate repeatable 2.5D regularization fits a low-frequency robust plane to the captured points, interpolates nearby residual depth on a ~20 cm grid, and fades unsupported regions to that estimated plane. It then projects the same registered frame 02 into the pre-detrended reconstructed surface to obtain UVs. The output is 16,280 grid vertices, 32,046 triangles; 73.1% of grid samples have heuristic evidence confidence greater than 0.3. Displayed residual depth range −0.630 to +0.452 m. This confidence is a neighbor support heuristic, not a calibrated probability or accuracy guarantee. The other 26.9% of samples have weaker support or planar fallback. The front geometry is largely captured-informed relief over a planar proxy, not a dense surface scan or Gaussian splat.

Reproduce after the sparse alignment using:
```sh
python scripts/build_telegraph_relief.py OUTPUT_DIR/sparse/0 data/reconstruction
```
The grid stores quantized residual depths, projected UVs and confidence as compact little-endian base64 arrays. In the experimental captured night mode it is now the default surface. `captureRaw=1` restores the original sparse triangles; `capturePoints=1` shows the diagnostic points. The test renders authored baseline, raw surface, regularized surface and points from the same walkable camera.

## v0.28 local single-view photo-depth experiment
Rather than relying on sparse, mismatched photographs for facade geometry, this test begins with a complete CC0 8192 × 4096 panorama. CPU inference using the small [Depth Anything V2](https://arxiv.org/abs/2406.09414) model samples eight 105° overlapping rectilinear views. Each predicted disparity is fit to expected inverse camera-z depth on the lower, mostly clear pavement assuming a 1.65 m camera height; ground-plane median inverse-depth fit residuals were 0.0011–0.0078 m⁻¹. These are calibration residuals, **not** independent geometry accuracy. The fused radial depth map uses a conservative photographic-sector distance prior for the distant east-bank skyline (roughly 650–1609 m), an explicit lower ground-plane blend, and a 2000 m upper sky proxy.

The browser converts the depth into 131,841 vertices and 262,144 triangles textured by the real photo. The camera can move within a 1.5 m radius; at 1 m offset the ground shows parallax but people, poles, railings and depth boundaries visibly stretch. The source's approximate geographic camera location is outside the first-person corridor, so this capture remains intentionally separate. Verified both viewing directions at the anchor and 1 m translation in the offline browser, plus walking radius and zero browser errors/network requests. This is a proof of image-based appearance, not a multi-view reconstruction or a solved 490 m experience.

Reproduce:
```sh
pip install numpy Pillow opencv-python-headless scipy onnxruntime
python scripts/reconstruct_panorama_depth.py shanghai_bund.jpg model.onnx
npm run portable
CHROMIUM_PATH=/path/to/chromium node scripts/verify_panorama_study.mjs
```
Use the exact model revision and original source in the manifest. The dataset audit also found UrbanScene3D's Shanghai simulator explicitly forbids redistributing the data or derivatives, so it is not a suitable source for this public repo. Horizon-GS demonstrates how real overlapping aerial/street images can produce city-scale reconstructions, but we have not found a licensed Bund-specific capture set. This remains the key acquisition target.

## v0.29 actual multi-view plane sweep
The same four registered night frames are projected into a 588 × 438 facade-oriented grid at 81 depths from -1.2 to +1.2 m relative to the fitted plane. Locally normalized luminance and 7 × 7 patch costs compare frame 02 to frames 01, 03 and 04. The larger-baseline frame 01 receives the greatest weight. A confidence score combines depth-cost separation, texture variation and photometric residual; 50.3% of grid cells exceed 0.2. The high-confidence estimates agree with the same-source sparse points (2,494 points) to 0.070 m median absolute difference, versus 0.089 m over all 4,034 comparison points. This is consistency evidence, not independent accuracy. Windows, columns and stonework are visible in the estimated relief. Confidence-guided filtering blends unsupported pixels with the previous sparse-relief grid.

The 294 × 219 render grid contains 64,386 vertices and 127,748 triangles (approximately 0.10 m spacing). Retains registered frame 02 photographic texture, existing license and approximate geographic alignment. Use `?weather=night&capturedFacade=1&captureDense=1&captureView=1&plaza=1`. The closer sidewalk viewpoint is within the additional modeled walkable intervals; it is not the original precise surveyed camera. Both density modes render offline without errors. See `scripts/dense_telegraph_sweep.py` for reproduction and `data/reconstruction/telegraph-capture-dense.json` for the actual packed depth and confidence.

## v0.30 geospatial photographic skyline LOD
For a very distant scene, a photographic proxy can preserve substantially more real surface detail than the authored city. Horizontal calibration fits three visible tower locations to geographic bearings (residuals −0.016°, +0.072°, −0.057° **on those same landmarks**). A ground-aligned vertical scale is estimated separately; building heights and image camera orientation are therefore not survey-verified. The raw depth proxy uses ray intersections with the existing map-derived building footprints/heights; 83.5% of the masked photo pixels intersect a proxy, and the remaining pixels use nearby depth estimates. An earlier per-ray mesh distorted buildings during wide-baseline movement. It is retained as `?skylineCapture=1&skylineWarp=1` to reproduce the failure.

The default optional photographic mode segments 21 visible building/foreground image regions, uses rigid planes at approximate geographic distances near the photo position, and smoothly reduces their independent depths toward a common 1000 m plane according to `w = 1/(1+(displacement/35 m)^4)`. That prevents disconnected foreground fragments at the far ends of the route. It sacrifices true individual-building parallax outside the source neighborhood, and unphotographed sides remain unknown. This is a **photographic level-of-detail technique**, tested at three playable points (z = −185, 0, 190 m) in the offline browser. The original 3D skyline remains available. The next acquisition target is same-condition overlapping photographs at intermediate and southern viewpoints. Panoramax's public federated API returned zero nearby records for the targeted Bund bounding box.

Reproduce:
```sh
node scripts/export_skyline_proxy_buildings.mjs > buildings.json
python scripts/skyline_proxy_depth.py pudong-original.jpg buildings.json
npm run portable
CHROMIUM_PATH=/path/to/chromium node scripts/verify_skyline_proxy.mjs
```

## v0.32 night skyline proxy
An independent April 2026 night photograph replaces the day appearance in the optional photographic skyline mode. Manual vertical-vanishing-point correction is performed before fitting azimuths to three identifiable towers; the final horizontal-fit residual is documented in `data/reconstruction/pudong-night-proxy.json`. The 18 layers are source-visible masks with approximate geographic distances, not recovered volumetric geometry. The sky color is sampled from open areas of the source. The same proximity-dependent flattening avoids large disocclusion gaps at wide-baseline translations. The actual moving river shader reflects the lit surfaces; no river photograph is composited into the scene. Tested the original and photo night modes at north, center and south walking positions offline, no browser errors or external requests.

Reproduce using `python scripts/prepare_night_skyline.py SOURCE.jpg` with NumPy, Pillow, OpenCV and SciPy. Build and run `scripts/verify_night_skyline.mjs`.

## v0.35 multi-view neural depth and geographic validation
The Small model ran locally on CPU (five 504 × 504 letterboxed views in 33.0 seconds on the development machine). We use the trained depth head and camera decoder, not ray-pose estimation or a Gaussian head. The six absent ray-head output weights in the official Small checkpoint are unused in this inference; all required parameters matched.

A shared similarity alignment to 27 approximate facade anchors (mapped frontage and estimated heights on Bank of Taiwan, AIA and Chartered Bank) gives 2.49 m RMSE, 1.76 m median residual. The fourth, excluded Palace Hotel, has 19.08 m median mismatch against its approximate mapped anchors. This is a meaningful failure case, not a measured survey. Four selected source-visible depth meshes contain 72,673 triangles. The combined raw views still show registration seams and unreliable hidden surfaces, so the independent study defaults to one selected camera mesh. It supports up to 8 m local translation and compares actual source and nearby viewpoints.

A separate constrained wall representation removes broad learned curvature and tapers/limits the residual displacement (−0.24 to +0.32 m) on three mapped facades; its confidence masks exclude unsupported regions. This avoids treating a meter-scale model estimate as exact architectural relief. Both raw depth and constrained facade modes are optional.

On the earlier Telegraph reconstruction, depth scalar calibration using 70% of same-source COLMAP point observations gives held-out median absolute depth differences of 0.62–0.77 m for the four images (90th percentiles 1.48–1.83 m). This is much less precise than the local plane sweep and is same-source consistency rather than independent metric precision.

Reproduce with the pinned model revision and source repo on PYTHONPATH, original photos named in the script:
```sh
python scripts/infer_neural_row.py MODEL_DIR SOURCE_DIR neural-row.npz
node scripts/export_neural_row_edges.mjs > edges.json
python scripts/prepare_neural_row.py neural-row.npz edges.json SOURCE_DIR
python scripts/regularize_neural_fronts.py neural-row.npz edges.json
npm run portable
CHROMIUM_PATH=/path/to/chromium node scripts/verify_neural_row.mjs
CHROMIUM_PATH=/path/to/chromium node scripts/verify_neural_fronts.mjs
```

## v0.36 calibrated stereo across the Huangpu
A trial of learned multi-view depth for the distant skyline produced inconsistent metric depth at the landmark anchors, so it is not deployed. We instead estimate pinhole camera poses from geographically anchored landmarks and 107 mutually matched features from two photographs (April and July 2026). The 91.4 m fitted baseline is approximate. A held-back subset of 27 match entries gives median Sampson residual 0.063 px, p90 0.202 px, compared with initial 4.384 px median (some SIFT locations have multiple orientations; this is not independent ground-truth validation). 101 inverse-depth planes from 450 to 1950 m and normalized local patch comparison provide 63.9% heuristic support. Of 107 same-pair triangulated points, 83 pass the dense support threshold; median depth consistency 2.67 m. This is internal consistency only; camera calibration and true dimensions still require independent validation. Geographic consistency and local filtering reduce directly accepted dense support to 33.6%; remaining regions use nearby consensus or map fallback. Stereo-informed stable layer distances are shipped as an option, with optional raw per-pixel calibrated mesh for near-source examination. This is not a complete volumetric model; the two dates, repetitive windows and occlusions generate bad matches.
 
To reproduce from repo root (Python + OpenCV, NumPy, SciPy, Pillow), download the two exact originals in ASSETS.md to `stereo-input/dvtor-2026/day.jpg` and `stereo-input/skyline-multiview/july1.jpg`, then:
```sh
python scripts/match_skyline_2026.py
python scripts/calibrate_skyline_views.py
python scripts/refine_skyline_stereo.py
python scripts/dense_skyline_stereo.py
python scripts/pack_skyline_stereo.py
npm run portable
CHROMIUM_PATH=/path/to/chromium node scripts/verify_stereo_skyline.mjs
```
The original numerical fit outputs are archived in `data/reconstruction/stereo/`. Feature ordering may vary by OpenCV version. The July view is now a training input, not an independent reference benchmark. A third independently located, calibrated photo and sufficiently dense lateral coverage remain important next steps.

## v0.37 second source depth and color
The April surface is reprojected into the July calibration to form a z-buffer prior. A reverse 101-plane depth sweep in the July camera from 400–2100 m has 56.2% heuristic confidence; after local consistency and first-source plausibility checks, 34.0% of the 112,583 masked pixels are directly accepted. Near the capture, the continuous 3D rays use that per-pixel surface. Because unobserved surfaces cannot be reconstructed from this pair alone, the appearance mode retains silhouette triangles and progressively contracts depth variation at wide baselines. April and July remain separately selectable because mixing their different lighting and sky conditions would introduce ghosting. Sky palette and foreground sunny lighting are approximate. Reverse depth agreement is internal, not independent geographic validation.
 
Reproduce (with original source images set up as in v0.36):
```sh
python scripts/prepare_july_skyline.py
npm run portable
CHROMIUM_PATH=/path/to/chromium node scripts/verify_july_skyline.mjs
```

## v0.38 March 2026 video input and entrance detail
A licensed continuous video source from LOVE SHANGHAI shows the street-side Customs House entrance and nearby sidewalk, providing multiple real viewpoints rather than one distant facade photograph. This checkpoint rectifies unobstructed video samples of the three gate bays, column stone and nearby paving. The actual inscriptions remain photographic; tall fluted columns, gate frames and ceiling coffers have approximate geometry. Local walkable sidewalk boundaries are derived from the mapped frontage and road edges but are not surveyed access routes. 
   
For texture reproduction from the source's Wikimedia WebM, the initial 170 MB range contains the relevant segment. Copy the segment starting near 60 seconds (preceding keyframe is around 58 s) and sample at 2 fps:
```sh
ffmpeg -ss 60 -i first-170mb.webm -t 30 -an -c:v copy segment-60.webm
ffmpeg -i segment-60.webm -an -vf "fps=2,scale=1280:-1" -q:v 3 frames/%03d.jpg
python scripts/prepare_customs_portico.py frames
npm run portable
CHROMIUM_PATH=/path/to/chromium node scripts/verify_customs_portico.mjs
```
The sequential COLMAP study registered 28 of 28 selected frames with 9,449 points, 39,951 observations, and mean reprojection error 0.479 px (training reconstruction, not independent positional accuracy). A robust approximate sidewalk ground fit has 284/478 candidates within 0.035 raw SfM units, with a metric scale estimated by assuming a 1.68 m camera height; the estimated endpoint separation is 26.4 m. The archived sparse PLY and camera manifest document the actual recovered geometry. A nine-frame DA3 Small depth trial was also run; camera holdout discrepancy was several metres, and same-source point depth comparisons were weak, so that learned geometry is **not** used for the portico. Next: calibrated multi-view plane sweep with moving-person and overlay exclusion.
   
Reproduce the sparse fit by copying odd frames 009..063 into a dedicated image directory and running `python scripts/sfm_walk_video.py frames-selected sfm-output` with PyCOLMAP. The manifest records the largest resulting model; its raw PLY has arbitrary coordinate scale. The optional `python scripts/infer_neural_row.py MODEL_DIR frames da3-walk-2026.npz --set walk` and `align_walk_video.py sfm-output sfm-output/sparse/2 da3-walk-2026.npz` compares a DA3 depth run of the listed frames to the camera solution. The archived results retain the numerical ground alignment and neural consistency metrics.

## v0.39 calibrated dense video stereo
Reference frames 29, 41 and 49 are each matched against five nearby calibrated viewpoints; second-best-view robust normalized local patch costs are evaluated over 121 inverse-depth planes at 640 × 360. Static masks exclude overlaid video graphics and moving visitors. Direct support: 49.8%, 41.3%, 49.1%; median depth differences from same-source COLMAP sparse points (558, 524, 500 samples): 0.585, 0.891, 0.233 m, respectively. These are **internal stereo consistency checks, not independent ground truth**. The raw mesh option includes only supported depths and small neighboring-gap fills. For the other option, vertical planes are robustly fitted to the actually matched facade points, then assigned to nearby missing pixels; ground uses the fitted ground plane. Real observed residual depths are retained conservatively. The dense manifest records direct support, plane-added fractions, plane normals and counts. The compressed position arrays are centimetre-quantized and gzip-encoded.
 
Geographic anchor: 256 of 568 observed central gate points agree with a fitted vertical plane within 0.15 approximate metres. The median gate location is translated to the mapped Customs House entrance near (-54,119.2), and the fitted bearing is aligned to the OSM frontage (14.1° adjustment). Scale is estimated using a 1.68 m assumed camera height, not surveyed. The three source cameras land on the modeled west sidewalk. The advance is a partial measured-from-images local surface rather than a complete street reconstruction. Occlusion holes, occasional bad stereo and incomplete capture are still visible.
 
Reproduce after v0.38's sparse fit and ground alignment:
```sh
python scripts/dense_walk_video.py WALK_VIDEO_DIR SFM_MODEL_DIR
python scripts/pack_walk_dense.py WALK_VIDEO_DIR SFM_MODEL_DIR
npm run portable
CHROMIUM_PATH=/path/to/chromium node scripts/verify_video_walk.mjs
```
Here WALK_VIDEO_DIR contains frames/ and the generated alignment.json. The renderer offers the raw and regularized geometry for inspection rather than implying every inferred pixel is a surveyed point.

## v0.40 hybrid mapped context
Captured video surfaces are now optionally rendered alongside the mapped buildings and street, selecting the nearest source patch. Vertex-alpha edge feathering softens the transition to authored context; it does not solve occluded geometry or inconsistent texture placement. The diagnostic still exhibits visible ghosting and is disabled by default. The original isolated stereo inspection remains available. The local sidewalk boundaries extend from z=108 to z=145 with conservative clearance from the modeled building frontage and road. The street-side location is separate from the default shoreline navigation. Actual photographed granite, cobbles and tactile paving improve the modeled context in the central-west frontage. The repeated tile pattern and exact placement of these strips are estimates. Test three geographically anchored video cameras with and without the experimental context via scripts/verify_video_context.mjs.

## v0.41 close-range object reconstruction
The March video contains a camera pass around the northern roaring lion replica. Twelve registered images produced 8,573 COLMAP points and 0.442 px mean reprojection error. Nine manually bounded and GrabCut-refined silhouettes are used for volumetric carving. The robust object-point search bounds exclude the wall behind it. Two calibrated 101-plane depth sweeps of the actual bronze surface have approximately 94.6% heuristic support, with same-source sparse-depth relative median disagreements of 0.775% and 0.476%; these metrics are internal consistency, not independent surveyed accuracy. The supported depth observations carve 74,627 voxels from the initial silhouette hull. Smoothed voxel isosurfacing yields 65,020 triangles, a multi-view photo atlas on 23,143 faces and observed photo colors on about 43.6% of vertices and approximate color on hidden surfaces. The object is closed for inspection but backside volume and concavities remain inferred. Absolute length is assumed at 2.15 m because a reliable measured size was not located. The north-entrance placement and stone pedestal are approximate.
 
Reproduce using the March video segment around 1:55–2:10. The local segment copied near second 89 begins at its previous keyframe; cut the lion pass starting 30 seconds into that segment and sample at 3 fps. Use 010,012,...032 in the COLMAP sequential input. The reconstruction scripts are:
```sh
python scripts/sfm_walk_video.py lion-sfm-input lion-sfm
python scripts/lion_masks.py WALK_VIDEO_DIR
python scripts/lion_object_points.py WALK_VIDEO_DIR lion-sfm/sparse/0
python scripts/lion_stereo.py WALK_VIDEO_DIR lion-sfm/sparse/0
python scripts/reconstruct_lion_hull.py WALK_VIDEO_DIR lion-sfm/sparse/0 output
gzip -n -9 -c output/hsbc-lion.glb > public/models/hsbc-lion.glb.gz
cp output/hsbc-lion.json data/reconstruction/
npm run portable
CHROMIUM_PATH=/path/to/chromium node scripts/verify_lion.mjs
```
Requires CPU OpenCV, PyCOLMAP, SciPy, NumPy and scikit-image. A trained Gaussian splat is not claimed; this is a calibrated silhouette volume refined by measured-from-images stereo depths and actual photo colors.

## v0.42 separate southern lion
A second video segment contains the quiet lion from the front and side. Twelve images registered with 7,351 COLMAP points and mean reprojection error 0.424 px. A dominant wall fit (1,353 sparse background inliers) establishes independent canonical local axes, enabling front-to-side visual-hull reconstruction. Nine silhouettes and the two depth searches at frames 20 and 28 (direct heuristic support on the initial static masks 87.1% and 85.9%; internal same-source relative depth disagreement 0.696% and 0.499%) remove 33,228 foreground voxels. The final volume intersects tighter hand-traced silhouette envelopes and keeps the largest connected mesh to reduce background fragments. The approximate mesh comprises 48,380 triangles, with multi-view photo atlas on 15,533 faces; the hidden rear and fine concavities remain estimates. It is positioned on the opposite side from the separately reconstructed north lion. Both use the same assumed 2.15 m appearance length, not an independently measured statue dimension.
 
Reproduce by extracting the later pass: copy a segment from approximately 58 seconds into the earlier 89-second source clip, then sample 3 fps. Put even frames 012..034 into a separate SFM directory, call scripts/sfm_walk_video.py, scripts/lion2_masks.py, scripts/lion_object_points.py, scripts/lion2_align_wall.py, scripts/lion2_stereo.py and scripts/reconstruct_lion2_hull.py. Folder layout follows v0.41 (lion-frames, lion-masks and lion-points.npz), with lion-axes.json from the wall-fit step. Compress the resulting GLB and store as public/models/hsbc-lion-south.glb.gz; copy resulting metadata as data/reconstruction/hsbc-lion-south.json. The two models are individually textured; neither copies the other. Verify with scripts/verify_lion_pair.mjs.

## Priority after v0.42 — scale the captured coverage, not just detail isolated objects
The major advance is a repeatable calibrated-video workflow demonstrated on the Customs House walk and both HSBC lion replicas. This still falls well short of lifelike realism across the continuous 490 m shoreline route. The first 450 MB of the licensed March 2026 source includes a longer street-side walk; its camera trajectory can be extended by selecting frames every 1–2 seconds and registering overlapping blocks against shared anchors. The river promenade itself requires a compatible, continuously translated, licensed capture; two candidate public walking videos were found but their reuse licenses were not verified, and their footage has not been used. Prioritize static geometry (remove moving visitors and embedded overlays), lens calibration, independent reference views, metric control points and repeatable dense reconstruction. A truly high-fidelity solution would use sufficiently overlapping coverage to train consistent view-dependent appearance (e.g. Gaussian splatting) or fuse a textured mesh; the current CPU geometry studies do not replace that process. Test novel views at multiple distances and directions, evaluate same-source consistency separately from independent accuracy, and preserve the existing 490 m navigation and night/day controls.

## v0.43 — extend a track using common camera poses
Run `scripts/sfm_extended_walk.py PREVIOUS_FRAMES EXTENDED_FRAMES OUT` (original prior 2 fps numbered JPEGs and extended 1 fps 960x540 numbered JPEGs), then `scripts/align_extended_walk.py OUT data/reconstruction/customs-walk-sfm.json data/reconstruction/customs-walk-dense.json data/reconstruction/extended-video-track.json`. One component registered 61/66 frames, including 51 new and 10 shared. Reprojection mean 0.470 px; 17,558 points (17,364 within display region). The new path is 118.2 m at inherited scale. Hold out two shared camera positions while fitting orientation and similarity; median disagreement 0.024 m, maximum 0.037 m, median relative orientation 0.140 degrees. This only checks local same-source consistency, not independent location accuracy. Beyond the common anchor the capture track deviates from the mapped west sidewalk, requiring independent landmark/geographic control before using dense surfaces in the default map. The web inspection renders the actual sparse points and camera track; no dense surface is claimed. Verify with `scripts/verify_extended_track.mjs`.

## v0.44 — dense geometry on the connected street track
Run `scripts/dense_extended_walk.py EXTENDED_SFM OUT` and `scripts/pack_extended_walk.py OUT`. Eight selected source views use six nearby calibrated cameras each; 151 inverse-depth samples span 1.1–55 m at the inherited metric scale. Before the final more restrictive visitor masks, 36–64% of the selected static region passed the matching confidence and spatial consistency criteria. Median same-source sparse-depth disagreement spans 0.112–0.736 m. For each patch the packer fits observed vertical masonry planes, adds ground-plane constraints, and fills only near measured samples; the raw and regularized variants remain selectable. The eight view positions span approximately 87 m; raw 208,421 triangles, regularized 243,807 triangles. Seven real offline WebGL views passed, including a translated and raw-depth comparison, via `scripts/verify_extended_dense.mjs`. These remain incomplete patches, not a fused, full scene. Prioritize cross-view geometry fusion and independent map control; avoid putting drifting surfaces into the default mapped scene.

## v0.45 — aerial capture to guide waterfront layout
Seven-second 4K moving Pexels video 33765200 (changen chan) was sampled at 3 fps and resized to 1536x864. Run `scripts/sfm_aerial.py FRAMES OUT`, then `scripts/align_aerial.py OUT/sparse/0 data/bund-osm.json data/reconstruction/aerial-track.json`. 21/21 cameras registered and 9,308 points; mean reprojection error 0.467 px. Fit a plane to 41/94 manually selected local promenade features, three approximate landmark axes (anchor residuals 3.1–12.1 m) and six shoreline rays. Two other manually traced shoreline rays, withheld from fitting, disagree with the map by 0.45 and 1.16 m. This is same-image map agreement, not surveyed precision. Derived camera height ~111 m and path ~67 m; vertical errors outside the local ground fit are significant and should be refined.
Run `scripts/dense_aerial.py OUT/sparse/0 FRAMES data/reconstruction/aerial-track.json DENSE_OUT`, then `scripts/pack_aerial.py DENSE_OUT FRAME11_4K OUT/sparse/0`. The reference is frame 011; six source cameras and 181 inverse depth levels give 97.1% direct matching support within the selected region, before geographic clipping. Median same-source sparse-depth disagreement 1.575 m (0.587% relative; 4,130 checks). The retained 80,517-triangle textured mesh renders from the reference, three alternative reconstructed cameras, overview and point diagnostic. Verify with `scripts/verify_aerial.mjs`. Occluded and clipped areas are intentionally open; far ground and roof heights should be treated as local-relative estimates due to the plane fit. Use this new capture to improve actual promenade layout, vegetation locations, and roof geometry before more arbitrary modeling.

## v0.46 — apply aerial observations to the default mapped walkthrough
Run `scripts/extract_aerial_canopies.py DENSE_OUT/dense.npz`. Color thresholding and spatial filtering inside the mapped waterfront corridor isolate 2,909 green stereo-supported pixels. Gaussian-smoothed per-metre density and 11 m nonmaximum suppression identify 13 prominent peaks. Local six-metre point neighborhoods estimate crown radii (2.9–5.9 m) and local-ground-relative heights; heights are conservatively capped at 12.8 m for playback due to vertical alignment uncertainty. The centers are approximate canopy groups, not measured trunks; placement is clipped away from roadway and standard walking boundaries. Procedural branches and densely instanced leaf cards form 3D crowns using the existing photo leaf/bark textures. Six offline views and walkway clearance passed using `scripts/verify_aerial_canopies.mjs`; the total leaf-card count was 24,692 with observed crowns versus 12,040 without. The promenade remains 490 m walkable. This is improved layout and scale, not yet a photorealistic whole scene.

## v0.47 — recreate the observed lower-level walkway
Balon Greyjoy's CC0 November 2019 promenade photos show a much more distinctive lower plaza: retaining wall with dense red/pink floral panels, green lower band, brown top plants and stone pavement. Adjacent images are nearly identical exposures/poses, so they do not support reliable multi-view depth. The rectified static source crop instead supplies photographic textures to a modeled 100 m lower-level study, with coarse 2.94 m height, a raised deck, curved mapped border, relief-tessellated 32,480-triangle flower wall and individual small cutout flower/leaf cards. The 2019 appearance is repeated only as a historical sample; current seasonal design and exact surveyed elevation remain unverified. Verify three local translated views, bounded navigation and the unchanged default 490 m route with `scripts/verify_flower_walk.mjs`.

## v0.48 — long connected street capture and map drift correction
Run `scripts/sfm_south_walk.py PREVIOUS_SFM_IMAGES SOUTH_1FPS_FRAMES OUT` (source around 185–330 s, preserving 15 earlier exact b frames), then `scripts/align_south_walk.py OUT PREVIOUS_SFM data/reconstruction/extended-video-track.json data/reconstruction/south-video-track.json`. All 90 frames registered: 75 new and 15 shared, 28,429 points, 0.471 px reprojection. Median same-source held-out shared-camera agreement 0.008 m (4 checks). The inherited single-anchor mapping increasingly drifted east. `scripts/refine_street_alignment.py OUT/sparse/0 data/reconstruction/extended-video-track.json data/reconstruction/south-video-track.json data/reconstruction/corrected-street-track.json` identifies sparse vertical masonry planes in source frames c0011, c0061 and c0091 for No. 9 China Merchants, No. 7 Bangkok Bank and No. 6 Commercial Bank. Fit yaw and scale about prior Customs anchor to mapped OSM front segments; hold out No. 6 (38.38 m median wall distance before, 4.48 m after). Final fit yaw -8.857°, scale 0.91357; final approximate residuals 1.15, 1.95, 2.29 m. The source geometry is only manually identified map correspondence, not survey-grade; vertical drift remains. Combined registered cameras: 136, 45,987 source points across both components before deduplication, 35,994 retained points; cumulative path 338 m. Use the corrected source transformation for new dense southern surfaces and existing captured-geometry context comparisons. Verify with `scripts/verify_corrected_track.mjs`.

## v0.49 — southern dense geometry in corrected map context
Run `scripts/dense_south_walk.py SOUTH_SFM SOUTH_DENSE_OUT data/reconstruction/corrected-street-track.json`. Eight selected southern frames use 3–6 calibrated neighbors over 151 inverse-depth steps. Source static-mask direct depth support varies by capture; same-source sparse depth comparison remains approximate. `scripts/pack_south_walk.py SOUTH_DENSE_OUT HD_REFERENCE_FRAMES SOUTH_SFM/sparse/0` supports 1440×810 rectified color masks from separately extracted matching HD frames (reference filenames ref-21.jpg etc.). The new regularized 345,585 triangles plus earlier corrected overlay total 579,883; closest-source visibility avoids excessive duplicate layers. Navigation follows the reconstructed camera corridor rather than misrepresenting the entire street as measured; no point is farther than 1.25 m from the captured trajectory when walking. Six offline context views and corridor tests passed. Ghosting, imperfect geometric overlap and gaps remain, particularly at No. 6, whose generic bounding mass is not representative of the actual façade. The next best step is to add permanent individually textured architectural geometry for the missing southern buildings rather than rely on partial surface overlays.

## v0.50 — replace generic southern building proxies
Three licensed 2025 frontal photos from Suicasmo allow permanent textured architecture instead of ghosting and overlapping dense patches. Run `scripts/extract_southern_fronts.py SOURCES` on the three ordered original photographs; the rectification and foreground masks are defined in that source. `scripts/extract_gothic_relief.py SOUTH_DENSE_OUT/dense-91.npz` fits the observed dominant No. 6 wall plane to 24,911 supporting points from 58,487 selected dense samples. The relative grid (161×111, 2,282 directly measured cells) is conservatively smoothed and scaled to about ±0.16 m to prevent stereo noise distorting photographed masonry. The remaining roof gables, roof pitches, pinnacles, Nissin pediments and Union chamfer/turret are authored 3D geometry guided by the photos. `scripts/extend_south_buildings.py OSM_QUERY_JSON` added 30 public OpenStreetMap building footprints to the southern context, then `scripts/deduplicate_southern_context.py` removed 29 overlapping Overture polygons. Six verified real offline comparisons via `scripts/verify_southern_landmarks.mjs`; the main route is still 490 m. The permanent southern row is an appearance and architecture improvement, not an independent survey of those buildings.

## v0.51 — assemble the best existing components into one preview
A separate high-quality realism preset enables photographic skyline/stereo-assisted layering, PBR lighting and actual shadow maps. A small-radius 0.85 m screen-space contact-occlusion pass samples depth from the render target and adds bounded local shading. It uses no screen-wide post-process blur or artistic replacement of photographed detail. The preset switches to the matching July sunny skyline when choosing sunny daylight and the actual night skyline when switching to night. The compact controls group diagnostic studies behind a collapsible menu, preserving their parameters and modes. Offline checks: six AO on/off comparisons via `scripts/verify_realism_preview.mjs` and the final sunny/night presets plus compact interaction via `scripts/verify_realism_ui.mjs`. The previous main view remains available. Main outstanding realism gaps are close foreground water/rail/paving, photoreal moving figures, and uncovered facades/back surfaces; the far skyline uses a view-limited hybrid.

## v0.52 — use aerial and panoramic evidence for the north plaza
Run `scripts/extract_deck_material.py PANORAMA` with the 2018 CC0 panorama. Ground-plane rectification creates an approximately 1.6 by 2.4 m photograph-derived material, with an approximate normal map and broad illumination removal. The dark deck boundary is mapped polygon 160033736; four flower-bed positions and five cross bands use manually digitized approximate aerial ground projection. The optional north plaza walk spans z=-317 to -195 m; 1,400 navigation steps and six before/after offline views passed in `scripts/verify_north_deck.mjs`. The skyline-facing walkway remains 490 m. Prioritize replacing missing individual northern facade proxies and improving visible river life.

## v0.53 — recognizable river life
Run scripts/extract_boat_hull.py PHOTO public/models/captain8-night-hull.webp using the 2019 licensed broadside. Mask the original buildings/water and retain only the illuminated ship. The 66 m body, three decks, three masts, rigging, windows and separate 30 m red ferry are authored 3D geometry, not vessel scans. The moving surfaces interact with the existing animated reflective water and generated wake; both use batched rigid geometry. Use realVessels=off to compare old generic vessels. See scripts/verify_vessels.mjs.

## v0.54 — northern buildings match their individual facades
Run scripts/extract_northern_fronts.py SOURCES public/facades with the two CC0 source photos. Their 47.16 m and 18.54 m OSM frontages are individually textured and modeled in the mapped scene. Roof masses, cornices, balcony and column projections follow the source photographs. The actual northern plaza deck now has a recognizable historic building backdrop. Six offline comparisons via scripts/verify_northern_landmarks.mjs. Next: use newly located licensed night photographs to preserve the real architectural illumination rather than uniform glowing windows.

## v0.55 — capture real northern architectural illumination
Run scripts/extract_northern_night.py NIGHT_SOURCES public/facades public/facades with the original November 2025 No. 27 photo and April 2026 DvTor8303 image. No. 27 front now has photograph-baked illumination, excluding the lowest vehicle/visitor strip and filling locally from the daytime stone facade; No. 26 retains the daytime high-frequency detail with coarse color/brightness estimated from its distant night photograph. Both stay in the existing mapped 3D city. Six verified before/after night renders with scripts/verify_northern_night.mjs. The broader north row still has missing night photography. The dense surfel approach was also evaluated but proved less visually coherent than the existing regularized meshes; see SURFEL_EXPERIMENT.md.

## v0.56 — constrain the local photograph to physical surfaces
Run scripts/regularize_panorama.py ORIGINAL_8K public/panorama after the existing depth reconstruction. Mark the visible railing and crowded plaza ground-contact curves; estimated 1.65 m eye height yields analytic ground distances for 238,423 depth-map pixels and approximate vertical radial surfaces for another 22,553 pixels. Near-rail trees and building backgrounds retain conservative inferred distances. Mesh excludes large foreground depth discontinuities, with a far photographic background fallback. At 3 m translation the railing and visitors deform substantially less than the original neural-depth-only warp; unseen sides are not recovered. Twelve offline views via scripts/verify_layered_panorama.mjs and bounded 3.5 m radius check passed. The full-resolution study is now visible in the primary interface; return to the adjacent mapped north plaza. The next priority remains obtaining broader multi-view capture rather than using a single-view patch as a full-route replacement.
The main-interface transition into the local photo plaza and return to the mapped deck was also verified offline, with the return camera at approximately x=-11, z=-220, matching the source GPS position within the walkable map constraints.

## v0.57 — portable main experience below attachment limits
The optional --preview flag for scripts/build_portable.mjs excludes independent bulky diagnostic modules and their associated video/neural textures through the compact entry transform. It keeps the full 8K local panorama and all default scene assets. The full Vite project and full standalone builder are unchanged. npm run preview:portable creates the compact HTML; scripts/verify_compact_preview.mjs verifies all six main modes entirely offline. The user-facing primary controls expose the mapped lion close-up and local photographic plaza rather than the excluded diagnostic menu.

## v0.58 — extend actual architectural night lighting
Run scripts/extract_central_night.py NIGHT_SOURCES public/facades public/facades. Manually matched façade controls rectify the actual 2025 night source. Direct photograph coverage relative to the respective daytime silhouette: Chartered 80.7%, Daily News 78.9%, Yokohama 82.2%, and No. 26 middle detail 82.7%; the remainder uses existing day/night architectural detail with estimated illumination. A separate photographic pavilion panel corrects the AIA rooftop. Six offline comparisons via scripts/verify_central_night.mjs. The source images are CC0. Additional iconic night photography has been identified for the Customs clock tower, HSBC, and Peace Hotel.
