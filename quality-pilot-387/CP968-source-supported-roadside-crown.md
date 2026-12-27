# Checkpoint 968 — fill one missing actual roadside crown

The prior physical scene left a broad patch of building exposed where
the actual source photographs instead show a large mature tree. Six
training panoramas support a bounded 0.30 m visual hull of 27,386
voxels; the two wholly independent photo masks show 92.2% and 100%
silhouette precision, but only 57.6% and 48.0% recall (partial crown).
The new scene skips 9,775 voxels with existing foliage, adds 65,160
physical curved leaves (390,960 triangles) and a connected inferred
branch network. Leaf pigments use bounded physical olive reflectances
from the relative observed source palette, not emissive photograph
color; individual leaf/branch details are inferred.

The independent fixed-crop error improves 18.8% and 30.1%. Actual
walking-eye-height rendering shows the additional tree volume,
but the canopy remains too thin and stylized. This is a measured
coverage improvement, not lifelike completion. More adjacent crowns
and higher-quality branch/leaf materials are still needed. Three
actual warm road light centers were separately triangulated, but
their first physical dusk render offered negligible improvement;
that trial remains unselected.
