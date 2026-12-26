# Signal Plaza near moored excursion vessel and dock — visual-only candidate

A white two-level excursion boat, its roof, mast, strong red fascia marker
and a nearby floating dock appear in the Nov 20 2026 Signal Plaza
east-looking panorama sequence. Camera positions 63/65/67/69 were used for
the approximate 3D feature fits; 62/70 were reserved. The source sequence
spans 30 seconds, with a 22.3m training camera baseline, and the same
near-vessel and adjoining dock elements remain present. Stable parallax
supports a stationary or moored visual candidate, not a precise survey of
sub-meter motion. Exact named vessel, hidden surfaces, structural dimensions,
current tide and future vessel presence are not established.

The source-implied waterline is approximately **Y = −10.44**, not the
current scene's nominal **Y = −5.56**. This **must not be selected at the
current water datum**. Two vessel contact landmarks have large enough depth
or matching uncertainty to preclude a surveyed water level. Nevertheless,
several independently fitted dry dock landmarks are below the currently
modeled water:
- first white canopy truss bottom Y −6.25 (4 train, 2 reserve),
- dry white service-box base Y −8.13 (mixed train, one good reserve),
- dry canopy eave Y −4.52, consistent structure above these.
The lower gray rim and candidate outer dock contact are too ambiguous to
establish precise independent water-contact triangulations. Do not claim
these as evidence of an exact new water plane. Source camera vertical or
scale drift may be part of the discrepancy. A forced-water rigid size/pose
compromise compressed vertical scale to 31% and worsened reserve errors.

The two NPZ files contain V/F/M/UV only (geometry, material indices,
arbitrary UV placeholders), in the established X-east/Y-up/Z-south project
frame. Geometry is independently authored: measured marker-constrained
overall placement and visually informed shape, 25.7m length candidate,
inferred 7m beam, level/slope details not surveyed. The exterior model
includes a rounded broad white hull, dark navy waterline, blue side strips,
window divisions, red fascia color abstraction, warm trim, open deck,
mast, sloped green canopy and flag. A separate bounded dock strip with
visible red/picket and gray panels and canopy stub is not a terminal,
boarding sequence, public route or walkable model.

- source-geometry-public.json: 12 vessel and 8 dock feature coordinates,
  train/holdout fit metrics, sensitivity estimates, negative findings.
- water-compromise-public.json: rejected forced scene-water fit result.
- geometry-public.json: candidate extents, triangle counts and limits.
- candidate-projection-public.json: rough projected visible bbox
  comparison. Occlusion/clipping confound these simple extents.
- materials-public.json: independently authored physically based material
  parameters, no copied photos, advertising logos or textures.
- build_visual.py: reproducible generator using source-geometry-public.json.
- crop.py, fit.py, refine.py, dock_fit.py, source_audit.py: evidence
  pipeline; access to authorized original capture and private fit files
  required. Generated photographic crops and proof files are private only;
  do not publish raw photo pixels or proof files. No external licensed
  imagery used. The approximate red geometric heart/blocks are not an
  actual boat identity or reproduction of the photographed advertisement.

Run python build_visual.py to regenerate both candidate meshes. Vessel
and dock status remains isolated until scene-water and foreground datum
conflict is separately resolved. No GitHub commit, scene editing, route,
visitor flow, ferry crossing, navigation or heavy rendering performed.
