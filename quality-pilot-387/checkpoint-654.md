# Checkpoint 654 — the daytime training cameras have the same height error

The 1112 alternative texture/lighting transfer completed four actual physical
renders and OIDN. At the prior (incorrect-height) public reserve cameras,
static-region error increased 1.65% and 1.60%. Its inferred night window
lights appear very speckled and are not source-measured radiance. Retain
the earlier WIP rather than promote it. The fair corrected-camera comparison
1139 remains queued.

I separately audited all six existing public DAY training projector cameras
directly from the active shader graph, not the photometric reserve. All six
have a prior 3.98–4.26 m camera height despite pedestrian-level photographs.
Using two measured lamp anchors with estimated top/cap geometry and a mapped
distant roof, I recovered candidate 1.39–1.56 m heights. The third visible
lamp head, reserved from each geometric fit, improves from 35.5–39.3 px
to 0.8–6.5 px at 512 resolution in all six training photographs. The source
images are closely spaced, and the manual geometry registration is still
approximate; this is not survey data. These new training camera candidates
are stored separately, not yet used in the active scene.

Next: rebuild full source visibility depth/object IDs and conservative
photo-alpha gates in the new camera coordinates, reprojection shader
constants and native atlas. Reusing the old depth/ID cache after camera
changes would be incorrect. Test against the separately registered public
reserve at the new fixed cameras, and exclude geometry control regions from
appearance metrics. No source colors from reserve enter training.
