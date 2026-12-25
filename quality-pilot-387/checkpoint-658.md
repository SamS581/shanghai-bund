# Checkpoint 658 — fixed daytime atlas comparison

All three 1144 actual physical renders and OIDN passes completed. At the
same corrected registered source positions, the directly baked 43-face
atlas reduces the fixed static-region error 13.75% and 3.07% versus the
original physical baseline. Corrected projection 1142 scored 13.49% and
3.36%; the two differences are tiny and trade off. The translated eye-height
views are visually almost identical. Retain the simpler corrected 1142
projection as provisional WIP; do not claim the fixed atlas improves overall
realism or add duplicate data to the deliverable.

The physical Magnolia night queue now tests each station independently
(base, measured-style LED crown/body, and additionally corrected northern
haze). A station-by-station proof and descriptive framebuffer photometry
does not claim matched nighttime accuracy. Physical daylight glass material
1156 and local measured stripe pattern 1151 have separate actual render
runners. They are not selected without actual tests. 
