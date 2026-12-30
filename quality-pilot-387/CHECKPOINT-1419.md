# CP1419 — Directional daylight and aerial perspective

Optional pass after the geometry changes on the private CP1414 scene.
Use daylight_1419.apply(scene) once on a fresh copy. A world-space sky
gradient and brighter sunward sector drive camera and reflection rays.
Distant materials mix towards cool scattered light with an exponential
distance falloff on camera and glossy rays. The coefficients are artistic
approximations for the daylight reference. No measured weather is implied.

Validated the sky orientation in the 26 mm station 0 render. The earlier
sign convention pointed below the horizon. Dusk remains available by
omitting this stage. Existing baked dusk colours and reflections are
still evident on several facades.
