# Checkpoint 1188 — broad cross-supported distant skyline mesh preparation

Instead of replacing individual rectangular facade proxies in isolation, this experiment reconstructs a larger distant skyline sector from two calibrated training reference images, supported by multiple separated source views. Whole-photo reserve images are excluded from matching and texture generation. Reciprocal depth is sampled at 144 planes with robust source patch color/contrast, at least four agreeing reference images and separation from alternate depth hypotheses. Connected-sky and foreground limitations exclude obvious invalid regions. Each reference's depth is then independently corroborated against the other reference; agreement within 10% is required.

| independent training reference | qualifying depth grid points | cross-supported points | median relative residual |
| --- | ---: | ---: | ---: |
| A | 7,766 | 3,819 | 4.10% |
| B | 8,954 | 3,441 | 4.54% |

The depth samples are still sparse and contain gaps. The stricter surface preparation retains 3,340 directly depth-supported pixels and 7,647 nearby inferred depth points within 6.2 source pixels, confirmed by at least four training views in reprojected source color. Triangles with excessive depth jumps or long edges are excluded: 12,825 physical triangles with fixed source UVs. These are one partial stereo-based scene surface, not a complete watertight building model. No reserve pixels or texture are included. The original city geometry remains unchanged at this stage. Independent actual reserve renders must establish whether the new geometry improves the scene before selection.

Private train/holdout photos, cameras, intermediate depth data, meshes and source textures are excluded from the public repository. Scripts and aggregate metrics only.
