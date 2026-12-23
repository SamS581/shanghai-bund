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
