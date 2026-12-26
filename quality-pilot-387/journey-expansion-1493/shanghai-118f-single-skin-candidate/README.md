# Shanghai Tower 118F single-skin observation-deck candidate

Experimental separate improvement to the previous 1555 candidate. No full-scene render or as-built survey claim. World coordinates [east, up, south], Blender [east, north, up].

## Evidence and defect
The prior actual 1555 view is almost entirely blocked by blue opaque polygons, and its audit identifies measured upperLandmarks on 22/123 outward rays. The same scene already has a separate open elevated city context with 105,529 mapped buildings. The immediate fix is one properly transmissive glazing skin and scoped host proxy cleanup instead of a photo backdrop.

Gensler's 2011 Shanghai Tower Façade Design Process (https://www.gensler.com/uploads/document/242/file/Shanghai_Tower_Facade_Design_Process_11_10_2011.pdf) gives Zone 9 single skin, 144 curtain-panel units per floor, approximate maximum design pitch of 1.25 m and 250 mm deep metal mullions without glass fins. These are design data, not an exact as-built room survey.
Official operator gives 118F nominal 546m and area above 1000m² (https://en.shanghaitower.com/news_1/7.html). Preserve previous scene floor Y542.57 rather than arbitrarily add height. Ceiling height, pane thickness, sill, rail and core are estimates, informed by historical source views.
The real 2016 north interior (O.S., CC BY-SA4.0, https://commons.wikimedia.org/wiki/File:Shanghai_Tower_Aussichtsplattform.jpg) has pale deep aluminium frames, narrow sill, single horizontal handrail, dark perforated ceiling and reflective stone floor, bilingual north signage and binocular. It is strongly backlit; exterior city/haze should not be a saturated blue polygon. Fredlyfish4 2016 panorama #9 corroborates appearance but isn't a calibrated pinhole image.

## Build and actual tests required
Run build_facade.py and audit_candidate.py. The generated NPZ contains world positions, triangle indices and material IDs; details and actual eye-level camera specifications in shanghai-118f-single-skin-public.json. Floor/ceiling/rail/core independent geometry; glass material 4 has estimated 32mm sealed thickness. Candidate ring 1117.6m², 144 bays pitch 1.234–1.235m. 18,496 nondegenerate triangles, all indexed edges have two incidences. Within candidate only 432/432 floor rays hit material0, 144/144 horizontal and downward representative rays hit material4; ignoring glazing, horizontal rays exit cleanly. Not an actual render of the entire scene.

Integration:
- Replace the prior 1555 transparent Shanghai Tower ring and other old interior-specific objects (not surrounding city); material 4 needs physical transmission, not diffuse blue. PBR values in JSON.
- Inspect remaining old host proxy objects, especially Shanghai Tower physical lower shell and measured upperLandmarks face subsets. Apply scope using host_proxy_filter.py only to known host proxies; synthetic tests passed. Remove/clip host surfaces intersecting room band, not unrelated towers. Compare broad local-host exclusion as a control, documenting missing host exterior below. No shared scene edit done.
- Actual render north, northeast, northwest and southern headings at provided 1.65m eye height; do not infer real city visibility from isolated candidate. Use steeper downward look for Jin Mao/SWFC and translated viewpoints.
- Optional north-118f-sign.png original redrawn teal text, UV plane and JSON. Use transparent alpha for blank regions, not opaque rectangle; Noto Sans CJK SC OFL. No reused photo pixels.

## Historical high-elevation sources and map targeting
acquire_reference.py verified nine originals with Wikimedia API SHA1 and decoded dimensions (including portrait rotation). Raw photos and previews stay in reference-private; do not commit. high-elevation-reference-public.json includes exact source links, credits and licenses. high-elevation-audit-public.json records exact GPS/heading when supplied, tests against envelope, notes image detail and supplies map-derived geometric targets. Five of eight geotagged positions outside approximate envelope; one EXIF altitude contradicts caption; stitched panoramas should not be treated as pinhole. Metadata is initial search, not calibrated pose. CC0 south photo visibly reads 119F/552M despite caption claiming 118F; exclude from 118F calibration. Do not use any as whole-scene panoramas.
- Pearl antenna near 321°, Jin Mao spire near 4° (down ~34°), SWFC roof near 56° (down ~15°); exact source frame alignment requires separate fit.
- SWFC operator gives 100F upper skywalk ~55m long/474m elevation, 97F lower bridge (https://swfc-shanghai.com/pdf/swfc_project_brochure_cn.pdf). Actual #4 shows the glass bridge through aperture; existing tower geometry should be checked, not replaced with a guessed shape.
- #5 shows stepped pale-metallic Jin Mao roof and spire below visitor eye. Streets/parks below have obvious parallax.

## Distant bridge candidates
build_distant_bridges.py makes three independent meshes and report. Exact OSM footprints (3 .osm files) attributed under ODbL. Main spans and tower design dimensions from primary engineering sources in report. Yangpu red inverted-Y pylons/pale fan cables; Nanpu light H pylons with dark red deck girder; Lupu white steel double arch. Verified historical sources in bridge-reference-public.json, raw private. 29,144 nondegenerate triangles, closed indexed edges. Anchored map centers/bearings useful in 118F eastern/southern skyline; actual lower approach roads, aerial visibility, road elevation and night lamps remain approximate. Test only; no close walk/navigation.

## Quality gate
Real render showing correct city/river landmark angles, realistic transparent glass reflections (not opaque old proxy), perforated ceiling, reflective floor, atmospheric distance haze. City roof detail at 546m remains incomplete; not yet lifelike.
