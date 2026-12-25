# Checkpoint 567 — class-separated façade and next measured building
Two complete 640x640 actual daytime and nighttime matched walking-height
tests now render the white frontage using separate photo stone/glass
classes and the physically modeled recess/edge geometry. Photo window
silhouettes are no longer painted onto the stone. This improves sharpness
visually but is not a matched whole-photo daylight/nighttime quality
benchmark. Keep this as the physical WIP candidate; date/exposure
differences remain. The class separation uses explicitly inferred narrow
same-material edge fill, not a claim of more observed texels.

The adjacent Russo-Chinese Bank front now has a candidate 32.87m measured
upright frontage, five measured upper axes, nine+ physical architectural
features including the lower arcs, window recesses, round columns, deep
cornice and roof pediments. We recovered 242,946 corroborated native dusk
material texels from three training crops, 393,893 candidate daylight
texels from the 2012 reference, and 210,484 candidate night texels from
Siyuwj 2019 (CC BY-SA 4.0). Night calibration still has 13px median
reserved landmark error at native 4798px, so select only after independent
actual tests. Two full-photo crop holdouts, never used in training, have
fixed building-only semantic regions. The explicit physical geometry is
prepared, not yet rendered or selected.

A useful new source: Supanut Arunoprayote's 27 Nov 2025 photograph
(9733x5474, CC BY 4.0) covers the Pudong city in daylight, very close to
the original late-November route capture date. Its original checksum
matches Wikimedia. Camera feature registration against independent owner
training views is under way; no texture transfer yet.
The northern volume foliage and Russo actual comparisons are queued.
