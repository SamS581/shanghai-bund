# CP1006 — corroborated distant road paint

The actual roadway behind the northern plaza is now sampled against the current physical surface. An 85,475-cell ground-only BVH scan finds 13,373 existing road cells within at least two manually scoped training photo road polygons (342.35 m²), of which 4,346 are clear in two or more scene camera sightlines. Neutral color and separated-view agreement recover 2,439 supported texels (62.44 m²). Bright narrow components are inspected in the actual source projections; three parallel marks have approximately 2.8 m observed lengths and 1.49–1.54 m center spacing. An isolated fragment with uncertain occlusion is not used.

The trial builds only three bounded partial paint surfaces on actual asphalt, using the existing physically worn marking material. Of 319 supported 10 cm cells, 257 are very near observed samples and 62 bridge tiny gaps within the measured strips. No existing paint is duplicated. Total modeled paint area is 3.19 m²; this is not an invented complete crossing or a navigation change.

A separate local source view not used in the road fit has only 178 eligible projected pixels because the road is distant. Their fixed-region color error falls .16559→.12573 (24.1%); median display luma moves .250→.361, closer to source .381. The source contains different vehicles and foliage, and the markings are small in the actual walk. This is a verified static contextual detail improvement, not a scene-wide realism claim.

The exact candidate scene delta was verified and retained privately. Source photos, masks, positions and scene assets remain owner-only. Cross-mode integration with the separately tested sign is next.
