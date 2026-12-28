# CP1000 — native-detail paving without lifting the scene-wide texture budget

A texture audit found that the existing upper-promenade photographic atlas is 640 × 13,506 pixels, with a global Cycles texture cap of 512 pixels. A single unusually tall image is therefore an especially poor fit for the bounded renderer. Sixty-one thousand pavement vertices and 21,582 faces already exist, so replacing accurate geometry is unnecessary.

The new mapper assigns each original polygon to one of 75 bounded overlapping image tiles. Each tile is at most 512 × 512, with its original RGBA texels copied directly from the packed image; the main photographic node uses an additional local UV layer. Existing world geometry, original UVs, fallback material, grain and shading nodes remain intact. All face UV endpoints are inside the tile assigned to them. No new image detail is generated.

On the actual matched 750 × 562 landward camera, with a fixed 132,924-pixel projected pavement mask and neutral source colors:

| Renderer | RGB error | Mean gradient magnitude | Whole-frame RGB error |
|---|---:|---:|---:|
| Prior 512 cap | .07925 | .08127 | .14029 |
| Global 1024 cap | .07457 | .08341 | .13878 |
| Native tiles, 512 cap | .07224 | .10208 | .13795 |
| Reference photograph | — | .12094 | — |

Native tiles reduce fixed-region error by 8.9%, versus the prior render, and better preserve the observed stone surface's local detail. The global 1024 test used peak scene-render memory about 4.34 GB; the native tile trial used about 4.00 GB. Approximate source alignment, occluders and uncertain appearance remain limitations. The source camera was held out from the newest local stair-side extension, but not necessarily from the historical project. The visual comparison directly shows restored pavement texture, while the trees, architecture, figures and rails still need considerable refinement.

The dusk trial was backed up byte-exactly. Day/night and translated walking comparisons are underway, so this checkpoint documents the verified single-view test rather than claiming a fully selected cross-mode scene. The actual source imagery and scene files remain private.
