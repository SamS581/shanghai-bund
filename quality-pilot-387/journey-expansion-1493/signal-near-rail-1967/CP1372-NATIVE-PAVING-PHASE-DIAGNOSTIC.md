# CP1372 — exact native paving material and source-only phase diagnostic

Read-only Blender 4.3.2 cache inspection completed successfully, exit zero; no scene mutation or render. Exact fourth-region deck 6,045 vertices matches the recovered source mesh within 2.03 µm (representation discrepancy, not measurement accuracy). Local patch has 1,440 faces and six original material slots, each 123 nodes. Existing native measured slab metric UV and source-ground granite library already provide 0.61 × 1.20 m procedural tile rhythm, base color, roughness and microheight textures, modeled grout transition 2–13 mm, plus the source atlas weighted up to 78%. The CP1371 measured longitudinal spacing 1.191 m broadly agrees. No added duplicate grout or material/geometry replacement indicated.

Native procedural seam phase nevertheless differs from CP1371 source-observed seam centerlines: median absolute distance 0.139 m, P90 0.238 m. A source-only proposed **rephase of the existing longitudinal Y coordinate**, leaving transverse X, all textures/atlas, existing width/bump/roughness, bands, lighting, and geometry unchanged, was qualified numerically before any shader edit. Train-only common world coordinate scale 1.0075, max proposed local shift 0.263 m, exactly zero outside the bounded feather. The 190 fully weighted training points on four observed grout lines improve median center residual 0.1368 → 0.0090 m (93.42%), P90 0.0598 m.

Independent whole-photo dark center checks retained unchanged frozen two-held/70% relative improvement gate:
- q85: 64 usable points, median 0.0561 → 0.0215 m (61.61%, **fails** 70% gate); P90 0.0550 m.
- q92: 213 usable points, median 0.1827 → 0.0112 m (93.84%, passes); P90 0.0473 m.
- q95: zero usable points.

Therefore the candidate is rejected without shader build, actual render, or threshold adjustment. Source evidence shows physical approximate rhythm, but the selected native material and directly observed atlas remain stronger choice than an inadequately independently validated rephase. No physical width/depth/roughness or new global realism claim. Private source arrays, exact material graph/UV and archive identifiers excluded from publication.
