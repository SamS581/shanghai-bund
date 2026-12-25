# Checkpoint 649 — dense texture qualification and render preflight

The render computer became unavailable during the queued park test. Two reconnection attempts failed. No additional scene render or held-out score is claimed.

A source-level review found two concrete correctness problems in the checkpoint 648 dense facade candidate:

1. The 1119 Blender wrapper selected the 1118 texture directory but attempted to read the **1105** report there. That would stop the queued candidate before rendering. The wrapper now reads the actual 1118 report, leaving the candidate scene unchanged otherwise.
2. The 1118 bake established its longitudinal baseline from all geometrically valid source cameras, then counted color agreement separately. A geometrically valid but color-inconsistent distant camera could therefore make a nearby cluster look sufficiently separated. The reported 88,870 newly covered low-alpha texels remain a **provisional source-candidate count**, not strictly independently spaced color-corroborated texels or a rendered improvement.

The opt-in 1121 bake makes the agreement gate stricter: one actual source photo is selected as the color anchor; it must be bracketed by two matching training sources each at least 5 m away along the captured route. It checks all four bilinear sampling taps for the same source-visible object identity, comparable radial depth and alpha support, preventing sky/foreground contamination from a neighboring image pixel. It preserves exact prior RGBA bytes outside newly qualified regions. A fixed primary source per face and one qualified alternate preserve photographic detail without averaging multiple misaligned views. These changes can reduce coverage; it is important to measure the tradeoff rather than promote by expectation.

The 1122 wrapper and preflight check are ready for independent test. Preflight checks atlas version, manifest, 43 expected unique faces, corrected quad geometry, exact source texture dimensions/PNG mode, and aggregate count consistency before costly Blender rendering. The candidate stays optional until actual 1118 and 1121 comparisons at the same three whole-photo reserves and translated eye-height positions. No new geometry, private source or held-out color used.

Testing: a scalar reference to the camera-source selection and bilinear-tap logic passed seven camera cases and six border/occlusion cases in the available JavaScript runtime. The vectorized NumPy unit tests are included but not executed because the render computer is unavailable. These tests are synthetic logic tests only.

When the cloud computer reconnects, restore the exact checkpoint 648 inputs if necessary, synchronize the four candidate scripts plus test/preflight (not a full fresh reconstruction), rerun the stricter bake, run its Python synthetic tests and both atlas preflights. Render the original 1118 candidate and compare the stricter alternative using identical corrected geometry, frozen reference positions, and unchanged evaluation masks. Do not mark either render stage complete until actual raw and OIDN images exist. Continue the earlier park, day/night and foliage queue without a duplicate Blender process.

README now distinguishes the last verified browser preview from the newer offline physical quality scene; historical instructions remain available below. This is not a new playable release.
