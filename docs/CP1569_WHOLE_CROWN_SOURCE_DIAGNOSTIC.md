# CP1569 — whole crown source diagnostic

The CP1568 actual tree render correctly revealed a crescent-shaped partial crown, despite densely modeled leaves. A distinct whole-crown visual hull was tried using four actual source-view manually bounded vegetation silhouettes, depth consistency, source root-relative domain and no dependence on the prior nearest-point support restriction.

The connected trial contains 49,000 inferred voxels at 0.32m. Training precision/recall pairs are 89.51/72.91%, 93.08/59.38%, 85.80/39.43%, and 68.92/58.55%. It fails the frozen minimum 85% precision and 65% recall gate. No new reserve was scored, and no mesh, native scene, or render was created. Preserve this failure rather than expanding or tuning the individual tree's outline.

The actual photographs exhibit several overlapping adjacent crowns with no consistently separable tree-specific boundary. Next test the observed vegetation grouping collectively within the independently measured three-tree root layout, with ground and visual-hull bounds and actual full-scene silhouette checks. Individual branch ownership is inferred, not measured. Assess the combined visible grove rather than forcing artificial separations between touching crowns.
