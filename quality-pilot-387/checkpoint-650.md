# Checkpoint 650 — source visibility restored, park context and strict atlas validated structurally

The cloud renderer reconnected with its existing workspace intact; background render jobs continued during the connection failures. The full Python synthetic test suite (six tests, including baseline, actual selected color, duplicate station, invalid samples and bilinear edge/occlusion cases) now passed. Both 1118 and 1121 atlas preflights passed on all 43 corrected quads and actual RGBA textures.

**Corrected geometry + exact rebuilt source visibility (1103):** three unchanged whole-photo reserve renders completed. Against the earlier physical WIP, aggregate fixed sky+building RGB MAE decreased 7.39% (per view 9.59%, 3.89%, 8.82%); aggregate fixed building error decreased 4.96%; whole image error decreased 2.28%, with modest improvement in each view. The newer geometry and rebuilt matching source visibility restore much of the photographic facade detail lost by geometry-only updates. Large warped or generic facade areas remain obvious. Keep this as the current promising dusk geometry/visibility baseline, pending integrated walking-height and all-mode scene validation.

The experimental seven-source native projector (1102) better removes the incorrectly projected bright lamp in the first reserve (fixed artifact ROI 63.7% lower error versus old base) but all three whole frames worsen. Do not select it by itself. Fixed atlas candidates are evaluated separately.

**Park and monument context (1097):** actual withheld endpoint and translated walking-eye views completed. 85 estimated trees and 10 mapped park/wood/grass surfaces give the distant memorial a continuous planted context; 153,000 leaf quads are physical geometry. The whole-frame reserve error decreases 2.63%; fixed ground/static error is almost unchanged. Park geometry is WIP dusk context only, not a new walkable extension or a surveyed model of each tree.

**Strict texture support (1121):** the newer bake retains 560,177 texels with the chosen real source bracketed by two source-color-matching cameras at least 5 m on each side and the four bilinear taps checking object identity, radial depth and alpha. Of these, 81,227 occur in formerly low-alpha areas (versus 88,870 in the provisional 1118 bake). All 43 face images and corrected vertices passed preflight. This is source evidence; visual comparison is pending.

All original images, direct photo derivatives, and full actual render comparisons are stored in owner-only backups. Public code and aggregate reports only.
