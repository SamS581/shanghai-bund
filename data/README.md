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
