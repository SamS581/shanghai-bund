# CP1404 — Reflections at promenade height

Run river_slope_1404.py on the private CP1401 sector. Arguments after --
are the private frame, new output directory, Cycles sample count and one
or more station indices (tested with 6 0 24 48). This runs the rail study
and gives the Huangpu two bands of directional slopes in world space.
The finer band rolls off from 12 to 100 m and roughness increases with
distance. These are artistic settings for the dusk test. The surface
remains a static plane without waves displacing the silhouette.

In the 864×512 renders, compare the open river at x=[95,585), y=[305,330).
Average the RGB channels over each 10×25 column block, then take the
standard deviation across the 49 blocks. At the start, middle and end it
changes from 20.2/20.3/20.9 to 23.4/24.6/24.4 on an 8-bit scale. This is
stronger broad contrast. Mean horizontal neighbour differences are still
around 20 at six samples, so this does not establish a noise reduction.
The reflected bank still inherits gaps and invented detail from the buildings.
