# Near-Jinling source-measured lamp and rail panel candidate

Reproduce with python build.py (NumPy and existing earlier mesh helper).
Public aggregate stores world points and disjoint fitting/check residuals.
Raw observations, source crops and proof are private. To regenerate source
measurements use python inspect-private.py and python freeze-observations-private.py
with authorized panorama training set and corrected 1559 camera poses.

Both lamp top and shaft foot anchors are candidate source measurements.
Lamp1 shade neck is separately fitted; Lamp2's attempted neck is rejected
due to outlying view disagreement. Actual tapered shade shapes, section
widths, metal surfaces and footplates are approximations.
The lamps are independently positioned at stone-pier cap interfaces,
not ground-level posts; do not move the anchors to fit a centerline profile.
Different illumination states are visible during the survey; use
runtime lighting variants rather than claiming fixed output.

The rail's pier join and post top/base are independently fitted; only the
1.41 m intervening interval is modeled. The post's local height is
0.808 m, horizontal lean 0.130 m. Rod spacing and thickness approximations
are visually informed, not measured. Neighboring post attempts and uncertain
north join failed reserve consistency and are not extrapolated. The
visible stone pier front edge point is retained but the full pier body
remains unselected.

Comparisons with the 1570 smoothed ground profile are at ~7 m lateral distance
from its centerline samples: not surveyed local pavement height. No geometry
is forced to match that approximate centerline. No full shoreline reconstruction,
engine collision validation, rendering or photorealism claim. The point
reserve marks are excluded from fitting but explored during development;
not independently withheld full panoramas.
