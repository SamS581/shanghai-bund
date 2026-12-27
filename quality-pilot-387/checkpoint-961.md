# Checkpoint 961 — native day/night transfer and continuous near-field height diagnostic

The selected dusk scene remains CP959, and selected daytime/night scenes remain CP945. No unqualified scene was promoted.

* Actual isolated rail-shape trial: all three whole-photo reserved crops improve mean pixel error (45.69→43.86, 40.99→38.36, 52.47→51.24), but rail discontinuities remain visible. Its earlier wall crest has a measured-to-existing difference that rises from 0.16 m to 0.70 m across the six source-registered posts.
* A new continuous local height-warp trial changes the actual underlying existing measured-region structure, rather than cutting another floor over it. It preserves the lower floor/signs and tapers to adjoining geometry. Two held-out crops improve (45.02→44.11; 39.32→37.56), one worsens slightly (52.06→52.52). The more level crest is visible, but interface seams and incomplete guard shape need further work. Keep CP959.
* The actual selected CP959 Shanghai Tower + World Financial Center physical meshes were appended without changing their world geometry to independent original daytime and night scenes. Native mode-specific UV radiance was baked from two daytime and five night training sources, with inferred unseen regions explicitly retained. The fixed reserve-camera comparisons did not improve: one full day crop 32.09→37.23, two full night crops 36.72→44.40 and 30.86→36.92. Camera pose/appearance mismatch and old source alpha silhouette alignment contribute. Reject both mode candidates; no selected dusk appearance is overwritten.
* Source-only silhouette scanline control fitting recovers genuine alpha boundaries in the day and night training images. New UV lookup correction and alpha-gated color bake are ready for separate tests. Not an independent visual result yet.

Actual source-derived images and replay data are retained privately, not included in public repository.
