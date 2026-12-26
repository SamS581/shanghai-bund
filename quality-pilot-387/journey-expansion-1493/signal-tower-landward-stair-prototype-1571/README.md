# Actual Signal Tower landward stair candidate

Reproduce guard geometry with `python build.py`. The prior generic mesh
helper is used from the sibling ferry-boarding prototype; no Blender required.
Source provenance and numeric fit are frozen in stair-anchors-aggregate-public.json.
Recreate the manual training-image evidence (authorized private panoramas only)
with `python triangulate-private.py && python freeze-observations-private.py`.
The raw image crops, observation pixel positions, and proof contact sheet are
**private** and not intended for repository publication.

The November 2026 source images show an actual railed stair opening into the
lower street plaza near the Signal Tower. The measured near guard length and
south end width constrain its upper outline. The corrected model preserves the
actual source-fit near/south guard-top endpoints. Nominal curb cross-section,
bar and post sizes/spacing are independently authored approximate appearance.
The fourth corner is inferred, not measured. No exterior current station
doorway has been registered.

Geometry groups/files:

- source-constrained-guard.obj: measured near and south top rail anchors;
  north curb base measured; remaining section sizes approximate.
- upper-notch-context-inferred.obj: small contextual patch showing upper
  walkway and north access around the guard end. Do not layer on top of an
  existing deck; cut existing overlapping surface before integration.
- unselected-descent-proxy.obj: **disabled** parametric stair/landing shape
  illustrating the observed north-to-lower-plaza descent topology; actual
  steps and exact lower level are unresolved. Do not claim its count or
  dimensions as measured.

The route validation applies only to the candidate plan footprint and its
north opening. It confirms no proxy flight surfaces cross the retained
near/south upper guard boundaries. It is not collision certification against
external geometry, and does not establish the public ferry entrance or lower
street connector. No render or claim of photorealism.
