# Checkpoint 232 — west-facing geometry and static photo-surface candidate

The actual west-facing render showed missing geometry beneath the historical row, especially the terrain and hedge boundary. Frozen training-only survey stereo provided 2,707,277 eligible static world samples and 122 supported boundary profile nodes. The west border is a conservative physical approximation, not surveyed geometry. The secondary lower ground height, stone seat, and hedge profile are inferred.

55 local west-facing photo surfaces were built from the original 7680×3840 privacy-blurred survey, yielding 1,156,514 triangles, 1,830,034 projected measured depth pixels, and 1,428,527 same-class regularized depth pixels. Moving people, vehicles and sky are excluded. The viewer streams at most three source frames, requires depth and mask support, blends nearby consistent observations, uses actual screen-depth geometry, and limits photo rendering to dusk near the captured path. Both layers remain experimental and disabled by default until validated in actual held-out WebGL views. The separate day/night appearance is not measured here.

Source: andreymaznyak / Mapillary CC BY-SA 4.0. No held-out photo colors or depths were used as training input. Standalone bundle built successfully; cloud browser executable was unavailable after environment restart, so actual GPU acceptance tests remain pending.
