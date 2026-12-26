# Checkpoint 700 — actual refined fixtures and a calibrated 17-camera daytime candidate

The refined physical frame, lantern glass, maintenance panel and neutral
stone sides were rendered in four new actual frames: two independent native
source crops and two walking-eye views. The fixed head-region absolute RGB
errors decrease 16.6% and 23.4% versus the original scene; pier-region errors
decrease **45.5% in both**. The improvement over the interim lower head is
smaller but positive in each case. The source still shows finer stone grain,
a different glazing highlight and more realistic surroundings. The refined
combination now has a runtime day/dusk/night restoration test prepared.
The previous 1335 lower-lantern and 1347 world sky already passed their
actual runtime mode-state checks. Actual day grain comparison is running.

The daytime capture audit inspected 35 public previews. Most of the modern
2026 sequence is car-mounted windshield imagery, not promenade-level; not
selected for pedestrian reconstruction. Two April 2025 actual pedestrian
sequences qualify: 18 new original images (all 4032×3024) were downloaded and
verified, 14 training candidates and four reserved complete photos. Three
new training views face **south along the actual Bund**, a missing daylight
heading. The other sequence expands the two existing camera stations into
multiple angles. Prior six training images and four public reserve IDs are
excluded from the new acquisition. No new reserve photo is used for training.

CPU COLMAP with two calibrated radial intrinsics groups registers all 20
training images in two models: the north/east model has 17 cameras, 447
sparse points, 0.737 px mean reprojection; separate south has three cameras,
265 points, 0.683 px. Unconstrained geometry collapses the two stations
and fails metric alignment (5.91 m median leave-one-out center error), so
it is not used. Refit the north/east scene with geographic position and
previous landmark pose priors, plus 153 cross-station tracks. 903 training
features and 132 separately reserved feature observations; reserved median
half-native reprojection drops **4.70→0.89 px**, old independent third-lamp
median is 2.31 px at 512, all depths positive. This qualifies only as a
metric *candidate* camera network, not dense 3D or final realism. The south
model still needs a separate physical registration. Next priority: use this
calibrated wider heading network for depth-consistent static surface and
direct lighting reconstruction, and actual whole-photo reserve renders.

Original photos, exact models, masks, and comparison images are privately
retained. Only code, source metadata and aggregate reports are committed.
