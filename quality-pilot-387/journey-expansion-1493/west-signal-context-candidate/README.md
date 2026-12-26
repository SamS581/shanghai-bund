# Signal Tower neighboring building independent physical candidates

## Integration and usage

- **Kaishi Building (凯石大厦, OSM way 439877626)**: `kaishi-geometry-v1-private.npz` + `kaishi-geometry-v1-public.json`.
- **Bright Financial Mansion / Guangming Building (光明金融大厦, OSM way 1156865543)**: prefer `bright-geometry-v2-private.npz` + `bright-geometry-v2-public.json` (or v1 without the upper-glass source texture).
- Triangles store `V` local X,Y,Z world coordinates, `F` vertex indices, `M` material indices, `UV` triangle-corner UVs. Blender coordinates: (X,-Z,Y). For source-derived atlas materials, alpha is confidence, not physical transparency: use alpha to mix the RGB texture with the opaque fallback color. Material indices are local to each JSON.
- Exact proxy name when present: `solid building 439877626` or `solid building 1156865543`. Do not hide adjacent buildings. Existing scene may not contain the latter.
- Atlas names are relative to this directory. Atlas color is actual 2026 dusk photographic appearance, not optical albedo. Day/night require separate approved material/color handling. Until calibrated day/night surface color exists, do not claim photometric accuracy; source textures can be desaturated/relit experimentally or fallback neutral PBR used.
- No Blender or scene modifying commands were run by this candidate process. No actual render improvement is claimed from these files alone.

## Evidence

- Kaishi source roof cornice about Y16m; dome shell apex Y22.41m, eave center Y19.26m. Five clear, entirely excluded panoramic photos show median 3.15px across 10 manual landmark projections (1080x720 focal800 crop; unrefined registered reserve poses). One sixth dome is occluded by the foreground Signal Tower and not scored.
- Bright actual crown apex Y148.08m, antenna tip Y164.29m and three body front upper corners at Y95–101m. Six reserve panoramas show median 5.67px over 12 antenna/crown manual landmarks (1080x720 focal500 crop; unrefined registered holdout poses, two motion-blurred views). Fitting used five independent training positions. These are geometry reprojections and not entire-render quality evidence.
- After source-only visual contamination gate, Kaishi retains 187.3 m² source-supported frontal wall texture. Bright retains 984.6 m² front/stepped side plus 182.1 m² selected source-supported upper glass in v2. Candidate texture source cameras and refined appearance validation camera rows differ; true whole reserves were not used for either. Whole-photo reserve scores are explicitly geometry-only. No claims of measured roof/back/crown tier shape, exact surface albedo, physical survey, entrance walkability, or complete lifelike rendering.
- Geo base: © OpenStreetMap contributors, ODbL 1.0; local origin from journey map. Direct imagery: Mapillary andreymaznyak, 2026-11-20, CC BY-SA 4.0. Keep raw images, texture derivatives, and reserve crops private until license/asset publication policy is confirmed. Source geometry / text metadata can be committed separately where attribution requirements allow. Building vendor/broker/map references were consulted for identity, number of stories, restoration; images/textures from those webpages were not copied or used.
- Crown geometry is deliberately approximate. Tier bakes were sparse, so only the upper rectangular glass front was selected in Bright v2.

## Reproduction order (no rendering)
1. `crop_context.py`, `tall.py`, `fit_context.py`, `fit_bright.py`
2. `bake_context.py`, `bake_bright.py`, `refine_masks.py`
3. `build_context_geometry.py`
4. Optional `bake_bright_crown.py`, `bright_crown_patch.py`
5. `whole_reserve.py`, `whole_detail.py`, `validate_whole.py`

Run within restored workspace with NumPy/SciPy/OpenCV/Pillow, one BLAS/OpenMP thread. The source masks, camera registration, project map and original panoramas are required. The public validation JSON reports summary provenance/limitations; *private* files contain photo derivatives and reserve data. 
