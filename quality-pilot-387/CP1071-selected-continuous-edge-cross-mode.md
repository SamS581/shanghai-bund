# CP1071: validated continuous shoreline physical geometry in three modes

The source-constrained 18.58 m shoreline correction is now validated across day, dusk and night. All 13 changed physical objects have byte-identical world geometry and UV fingerprints, including the clipped pavement, local retaining wall, straight and curved guards, right lantern/plinth, inferred end joins, source-rectified sign, and source-fitted tilted lifebuoy. Each mode passed 114 actual central route support samples, retaining the existing deck height. No navigation was modified.

All three actual 1.65 m walking-height views passed. The day and dusk views visibly retain coherent foreground railing and stone surfaces; the night scene is still dark and noisy, with the right lantern shade visible but lacking a strong local pool. The scene remains substantially short of lifelike realism. A separate bounded local night illumination test will be evaluated before selecting any change to lighting.

The three physical scene files were independently regenerated from the previous selected checkpoint; an exact byte replay of each separate delta matched its new file. The private source and model assets remain owner-only; no source imagery or derivative assets are included in this repository. This is a geometry quality checkpoint, not a finished deliverable.
