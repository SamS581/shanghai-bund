# Checkpoint 972 — hotel facade texture limitation isolated

The three fixed physical hotel wall plates used packed textures only
88×176, 51×176 and 204×176. New native-resolution texture candidates
(206×410, 119×410 and 476×410) were baked from eight independent
original panoramas with physically ray-gated visibility and cross-view
color agreement. The main plane recovered 176,589 corroborated pixels.
Both multi-view chosen pixels and a single coherent source anchor were
tested. The two near whole-photo reserves became worse; a closer
reserve was slightly better. Neither candidate is selected.

Window-feature triangulation then revealed a possible underlying
geometric alignment error. One side wall produced 517 mutual feature
matches and 117 distinct spatial cells. Its median independent held-out
spatial-cell plane residual falls from 3.83 m to 0.60 m for a trial
plane. That trial moves two corners by about five metres, exceeding the
predeclared fit bound; it is explicitly rejected pending independent
architectural-edge and junction measurements. The two other faces do
not pass the geometric acceptance test. Repeated windows can cause
ambiguous matches. The current selected physical scene remains CP971.
This checkpoint isolates the cause of failed texture sharpening; it
does not claim a corrected facade yet.
