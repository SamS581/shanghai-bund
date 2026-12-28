# Checkpoint 1190 — select continuous north skyline at dusk

The training-only semantic exclusion removes the duplicated, previously verified tall landmark from the experimental facade surface. Its previous physical geometry remains intact. The remaining 24,411 triangles form bounded, depth-varying scene surfaces (local median stereo depth and silhouette-derived inferred completion, not a complete survey).

Two actual completely withheld source-camera comparisons at 900 by 360, 32 samples:

| test | fixed projected region raw | independently anchor-adjusted | full frame raw |
| --- | --- | --- | --- |
| A | 27.3% lower error | 32.5% lower error | 2.5% lower error |
| B | 12.4% lower error | 24.8% lower error | 0.5% lower error |

The actual images visibly fill much of the former empty city horizon with coherent facades and remove the prominent tall duplicate. Genuine translated 1.65 m walking eye-height dusk view was rendered and inspected. Some silhouettes still have incorrect shapes or alignment and the textures are not close-range photoreal. The existing city geometry remains behind the added surfaces.

The dusk integration passed all 540 local ground/clearance probes across five phase samples, with 14 exact route/river mesh fingerprints unchanged. The saved scene was reconstructed from a compact binary delta and compared byte-for-byte. This is now the selected dusk physical scene. Day and night retain the previous CP1187 physical scene pending appropriate source-based appearance transfer. We are not creating illuminated dusk textures at night. Source and derivative imagery, private reconstruction data and the packed scene remain private.
