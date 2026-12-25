# Checkpoint 566 — actual daytime/nighttime façade sources
The white Public Service Center façade now has separate actual daytime
(2012) and night (2024) photograph-based material on the same measured
physical building, rather than uniformly inferred wall/window lighting.
The 2024 original was checksum-matched; the four reserved window feature
residuals have 0.95px median and 2.15px maximum at native resolution.
380,588 rectified texels have nonzero author-source-supported coverage.
Native source width is about 359px; the lower tree/lamp occlusions are
excluded. Sources are J. Patrick Fischer and Lloyd Tudor (CC BY-SA 4.0).
Actual matched 640px day and night render tests completed. The night scene
now shows the historically illuminated façade rather than a nearly blank
dark rectangle. The west night sky also uses a smooth source-derived haze,
fitted from 41,542 unobstructed sky samples (13,290 separately reserved
spatial blocks, MAE .00669). East haze comes from earlier observations.
Neither atmospheric nor façade exposures are measured simultaneously,
nor are these source images present-day whole-photo ground truth.
The day version can project blurry source edges onto modeled stone;
a class-separated candidate 787 is prepared, preserving sharp geometry.

Six licensed standing scan templates were added, reassigning 23 of the 46
optional central standing instances without moving the positions. The
crowd remains anonymous simulated people. A BVH source-view audit showed
the 2025 night source has visible model hits for the two generic bright
western context buildings but their silhouettes are not sufficiently
aligned for direct texture transfer; geometry/lighting must improve first.
A three-view training fit recovered five upper window axes on the adjacent
Russo-Chinese Bank, 2.85px median fit, 5.89px median leave-one-view-out,
without altering the current scene yet. A new 171,974-leaf volumetric
candidate samples inside the previously bounded northern foliage core,
rather than only at the surface, awaiting a new independent actual test.
No scene is claimed finished or photorealistic.
