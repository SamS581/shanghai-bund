# Checkpoint 656 — actual corrected daytime comparisons and geometric paving evidence

Six actual corrected-camera renders (1139 base, jointday, jointmode) and
OIDN passes completed. The older training-pose variants now have small
positive static-region reductions, with jointday 1.64/0.50% and jointmode
2.44/1.18%, at the corrected registered source positions. They remain
unselected pending genuine corrected-training-map 1142/1144 comparisons.
The source appearance is excluded from fitting but camera geometry controls
are not entirely untouched holdout geometry.

The six recalibrated public DAY training photos include an unusually useful
roughly 9 m sideways baseline. I separately masked the real ground and
moving people, orthorectified them onto the measured pavement plane and
fit small within-station ground transforms. The three A station images and
two B station images pass their respective reserved feature checks; source
5 and a cross-station bridge fail. The resulting two local same-station
consensus ground patches cover 108.77 m² with conflicting overlap removed.
A direct projection diagnostic (not a Blender render) on the public day
reserve is mixed: combined patch improves the first source 47.5% but
worsens the second 73.2%. Station B alone improves its 7,129 supported
pixels in the second source 16.7%, with no first-source support. Do not
promote either texture or force a cross-station stitch.

I recovered a separate 725.31 m² native dusk ground anchor from nine
original panorama training cameras, with 2+ views and RGB agreement.
Cross-date SIFT registration to these day patches did not qualify (12 and
5 spatial matches, insufficient robust support), so no fabricated match.

A more useful result from that anchored geometry: the actual nearby dark
stone pattern is not the prior 5.5 m repeating equal-width band. Four
bands alternate approximate 1.575 / 0.675 / 1.575 / 0.75 m widths,
and the measured slope dz/dx is -0.1856 versus the prior -0.2700.
Fixed reserved spatial strips separate dark/light color by 0.1775 versus
0.0867 with prior model, and unfit extension strips at x21–25 m also
support the new direction. The trial shader changes only the physical
stripe mix factor locally, retaining the existing physical stone grain,
normal/roughness and colors. Fade toward the old pattern outside measured
region. No claim of surveyed geometry or lifelike appearance before actual
1152 render comparisons. Corrected DAY source-map renders are underway.
