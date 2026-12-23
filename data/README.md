# Geographic data (ODbL 1.0)

`bund-osm.json` contains a clipped, transformed extract of OpenStreetMap, © OpenStreetMap contributors, licensed under the [Open Database License 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [copyright and attribution](https://www.openstreetmap.org/copyright). The data, including its transformed coordinates and filtered geometries, remains available under ODbL. The procedural application code is separate from this data.

Fetched 2026-12-23 UTC through the OSM API:
- West: [bounding box](https://api.openstreetmap.org/api/0.6/map?bbox=121.4835,31.2365,121.4875,31.2425)
- East: [bounding box](https://api.openstreetmap.org/api/0.6/map?bbox=121.490,31.234,121.504,31.245)

Run `python scripts/process_osm.py west.osm east.osm` from repo root to regenerate from downloaded XML inputs. WGS84 coordinates are projected into a local tangent approximation (x east, y up, z south), origin 31.23970 N, 121.48613 E. The Huangpu boundary (way 71118583) is sampled every 6 m along the local z axis. Building footprints are closed ways or building-relation outer members; inner courtyards are not reconstructed. Heights from OSM are retained where present, otherwise estimates based on floors or a default are explicitly flagged. Oriental Pearl height 468 m: published tower height; source [Shanghai Municipal Government](https://english.shanghai.gov.cn/en-ScenicSpots/20231205/19a5f5184eca45728fd57a4d4c8efc61.html).

This is neither authoritative survey data nor complete city coverage. The navigation corridor is an approximation along the mapped west bank and does not encode the exact pedestrian polygon, elevation, actual railing positions, docks or obstructions. Source data is bundled locally; the viewer makes no runtime requests to OSM.

v0.4 expands the selection to 100 west-bank and 133 east-bank buildings and shoreline samples to ±720 m. East-bank buildings without tagged heights or floor counts use a 12 m default and are marked estimated. The Oriental Pearl tower axis (not its podium centroid) is from [Wikidata Q223207](https://www.wikidata.org/wiki/Q223207), CC0; see `src/geography.js`. The original OSM footprint remains unchanged.

## v0.12 promenade and road extract
`promenade-osm.json` is derived solely from the same west XML extract under ODbL. It includes cross-sections of the [Bund pedestrian multipolygon relation 2142077](https://www.openstreetmap.org/relation/2142077), its outer way 160033684, eight intersecting inner rings, and adjacent named East Zhongshan No. 1 Road centerlines. Recreate using `python scripts/process_promenade.py west.osm`. The road boundaries are estimated from centerlines using approximately 3 × 3.2 m travel lanes on each side, rather than a surveyed curb polygon. The pedestrian outer width varies locally up to about 59 m. The selected river-facing continuous walkable band uses a 0.9 m inner-edge buffer and 2 m river-edge buffer, approximately 13–48 m wide over the 400 m playable route. Inner regions are treated as nonwalkable or visually distinct; actual elevation and individual planter/stair/fixture geometry remain unresolved.

## v0.18 expanded building context (ODbL)
`overture-context.json` is a transformed extract of the [Overture Maps Foundation buildings theme](https://docs.overturemaps.org/guides/buildings/) release 2026-12-16.0, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). See [Overture attribution](https://docs.overturemaps.org/attribution/). The added records comprise 357 OSM-sourced features and 178 satellite-derived features from **Qian Shi et al., A first high-quality vector data of buildings in East Asian countries based on a comprehensive large-scale mapping framework** ([Zenodo 8174931](https://doi.org/10.5281/zenodo.8174931), CC BY 4.0). Records retain original dataset, license and source ID. Attribution appears in the app.

Requested bbox 121.481, 31.232, 121.505, 31.248. Overture's STAC index selects one Parquet shard. A direct HTTP range reader obtained its metadata and intersecting row group 122 of 128 (4.54 MB actually transferred instead of 495 MB full shard), returning 1,034 features; open S3 access through the native CLI did not resolve in the test environment. 535 contextual buildings survived overlap, size, courtyard, land-side, scene-boundary and promenade exclusion checks; 365 west and 170 east. Footprints are simplified by 0.38 m, then rounded to centimeters. Existing OSM landmark and route data take precedence, preventing duplicate skyline structures. The added buildings are a context layer, not survey-quality coverage of individual details. Raster height estimates remain separate.

Reproduce using PyArrow and Shapely:
```sh
python scripts/download_overture_context.py shanghai.geojson
python scripts/process_overture.py shanghai.geojson
```
Or use the Overture command-line client with release 2026-12-16.0 and the same bbox; then run the processing script. The public release is time-limited, according to the provider's [release documentation](https://docs.overturemaps.org/release-calendar/). The transformed database remains distributed under ODbL.

v0.20 comparison against the July 2026 reference exposed two satellite-derived footprints directly west of the Museum of Art Pudong glass frontage (Overture IDs 54b82ebf-9fac-4284-99ae-c799941e92a2 and 6013eccb-2bc0-4b34-8db3-d6858f5c0923) that rendered as obstructions in a visibly unobstructed view. Their source data remains in the context layer, but above-grade massing is omitted pending feature/elevation verification. This does not imply the mapped features are necessarily wrong; the extrusion assumption is unresolved.

### Long-term reproducibility
The release provider retains public release files for up to 60 days. The 1,034-feature geographic source clip is therefore preserved as `data/source/overture-shanghai-2026-12-16.geojson.gz` (95,538 bytes, SHA256 `d5ab04336a991a2c4f87b24d05351790df692493705678e41c1b7e9a2e1a3139`). This is the same downloaded bbox with only the geometric and attribution/height fields required by the filter, licensed ODbL with the source attributions above. It is not included in the portable viewer. Reproduce without the expiring upstream shard:
```sh
python scripts/process_overture.py data/source/overture-shanghai-2026-12-16.geojson.gz
```
Verified byte-identical derived database SHA256 `8346049d0bccd87310c2151d22b8a39c10e3d4219e1044e69c94e615577ffd90` using the committed OSM and promenade inputs.

## v0.27 route extension
The same OSM pedestrian cross-sections support a continuous route from local z=-200 m to z=290 m (490 m total). The new southern extension was checked at quarter-meter intervals, retaining at least 12.54 m of traversable width. The capture inspection position z=275 m lies inside that corridor. No new surveyed elevation or plaza-feature classification is implied.

## v0.29 plaza intervals
The optional plaza mode includes the interpolated pedestrian outer cross-section and the adjacent *modeled* roadside sidewalk between its outer edge and the approximate road. Subtracts mapped inner-ring intersections with a small clearance and enforces the existing z limits. The original river-edge corridor is unchanged by default. The additional close-up position x=19.8 m, z=275 m lies inside the modeled pedestrian interval, not on a verified surveyed sidewalk.

## v0.33 terrace study
`terrace-study.json` contains four OSM inner-ring geometries and inward-buffered nested footprints, ODbL. Eleven estimated low platform levels are based on appearance in the CC0 2019 walkway photo; not an authoritative classification of these inner ways. The source rings remain unchanged, collision continues excluding them in plaza mode, and the original river corridor remains unchanged. Regenerate using Shapely, Pillow and NumPy via `python scripts/prepare_terraces.py SOURCE.jpg`. The regression test verifies the authored rings stay within their mapped source boundaries.
