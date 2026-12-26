# Dongjin terminal entrance physical candidates

Run `python build.py` from this directory (NumPy, Pillow). Existing public
OSM extract, previous ferry-berth prototype, validated two CC BY-SA 4.0
reference metadata/images and Noto Sans CJK font are required. The licensed
images are only visually examined and hash-checked. The generated OBJ surfaces
and signage are independent geometry; no photographic texture is embedded.
Noto Sans CJK glyph geometry uses the SIL Open Font License; venue names are
independent text, and historic pandemic/tenant/logo artwork is omitted.
OSM plan geometry © OpenStreetMap contributors (ODbL).

Use the X-east/Y-up/Z-south origin in report.json. The two buildings share
the earlier berth prototype's provisional Y=2 shore hinge datum. East mapped
building way 10639412 is a 527.75m² footprint; upper height and facade portal
location remain approximate. West is an under-promenade entrance facade only,
not a mapped building footprint. **Do not directly place the west candidate
at the upper promenade**: actual November 2026 photography establishes that
the approximate west hinge projects onto the promenade railing, not a
verified public ferry door. Actual under-promenade elevation and public
passenger entrance/exit approach must be registered separately.

Source-private manual training-view triangulation is in
`triangulate_west_roof.py`; roof-candidates-public.json has only numerical
candidate roof observations. It does not establish which canopy belongs to
Dongjin. No source-view images or observations are intended for repository
publication. The white canopy may be an adjacent cruise gangway.

The generated geometry passed sampled centerline and ±0.675m lateral
box/rail proxy clearance; no engine collision certification, actual current
interior layout survey, 2026 structural or photorealism claims.
