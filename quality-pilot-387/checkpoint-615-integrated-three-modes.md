# Checkpoint 615 — real integrated day/dusk/night observations
The current selected physical scene has now rendered three geographically
distinct walking-height camera positions (north-facing-east daylight,
southern-facing-west dusk, southern-facing-east night). All are actual
Blender outputs from a common scene and camera world, not generated
screenshots or source-camera reconstructions. The saved composed state
is undergoing a fresh reload equivalence test. No matching source
photograph exists at these walking-eye positions.

Visible: coherent rail, promenade and recognizable city, improved
historical context silhouettes and separate nighttime appearance. Still
not near-lifelike: foreground feels sterile, generic building blocks remain,
distant facade textures are distorted, and the night water is too smooth
and vertically smeared. Daytime water is too grainy and lacks the
distinct horizontal wave strokes in actual photographs.

The new wider April 2026 night source was investigated with a GPS-constrained
pose trial. Even with corrected front/north clock assignments, the largest
reserved landmark error is 36.15 pixels (1800 wide) and GPS disagreement
92.91 m, so it is rejected as a global texture projection. Previously
validated local facade texture registration remains a separate candidate.

Image-space water diagnostics across 20 dusk TRAIN patches and eight
2026 night patches give median horizontal-to-vertical high-pass correlation
ratios of 4.03 and 3.83 respectively. These are not world-wave wavelengths
or absolute photometry. They motivate testing anisotropic physical waves
and longer coherent specular strokes from independently translated views.
