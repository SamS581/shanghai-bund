# Checkpoint 701 — recovered calibrated south-facing daylight cameras

The newly acquired three TRAIN south-facing promenade camera views initially
failed source geometry registration. Their provider-normalized focal length
0.51048 is inconsistent with the angle between the physical Bund Center and
south finance crown landmarks. A shared focal fit of 0.39142 across all three
training views, constrained by actual lamp axes and two distant crowns, now
qualifies all three. Median control residuals are 1.38, 1.69, 2.35 pixels at
768 width, independent finance parapet/crown tip reserves remain mostly
within 1–8 pixels, and eye heights are 1.55–1.58 m. One complete south-facing
appearance reserve remains untouched. The result supports a new fixed
daytime-photo geometry candidate, not a surveyed pose or actual finished
render.

The initial rectified SGBM stereo failed on the rotation-heavy north/east
network, providing only 5 sampled bidirectional pixels and zero disjoint-pair
voxels. Do not use it. Direct unrectified 4-reference plane sweeps with
two-target NCC, winner margin and cross-reference depth checks recovered 743
corroborated points, only 29 within 35m. This is too sparse to address
foreground realism alone, and not a complete reconstruction.

Broader, manually inspected static ground masks from the 17 registered
TRAIN cameras increased candidate coverage from 122.5 to 504.6 m², including
143.1 m² projected cross-station overlap (81.5 m² within the current
walkable envelope). SIFT in the ground plane produced nine qualified
same-station edges, global reserved median 2.93 cm, but no cross-station
edge. No ground texture is promoted. A separate bounded photometric
structure registration now tests both grout and band detail against
reserved spatial cells. Existing physical scene stays untouched until
independent actual appearance checks pass.

No private inputs or derivatives are committed; verified private recovery
and proof images retained outside Git.
