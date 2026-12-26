# Checkpoint 716 — native route dusk palette calibration

Native dusk panorama static ground interiors are now measured directly
for the whole route, using independently qualified physical stripe
geometry. 116 training-role source cameras yielded distinct light and
dark stone classes; 77 fit cameras and 39 geometry-reserve cameras.
Eight of the thirteen route tiles have local source radiance palettes
that transfer to the independent camera split, reducing median-color
prediction error 23–54% versus one global source palette. Crowded
tile03 and four other tiles remain on global/previous color evidence.
This is actual observed source color, not physically measured albedo.

The full-route actual material test is underway. Its first *raw* dusk
pair shows clearer measured bands but a too-dark absolute palette
(pending OIDN and remaining frozen views; not selected). A separate
actual isolated Cycles world/sun dusk swatch calibration for north,
central and south positions is prepared, to derive bounded mode-
specific physical color candidates from the native radiance and verify
the response using eight independent colored swatches per location.
This will follow the frozen route-wide test. Whole-photo appearance
reserve colors never contribute to fitting, no claimed actual scene
improvement until full independent rendered validation.
