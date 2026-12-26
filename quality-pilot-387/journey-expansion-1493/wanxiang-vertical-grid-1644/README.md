# Wanxiang Plaza / Wanxiang Tower, Pudong

Source-identified near-foreground landmark shell. No textures or actual render included. Run from the workspace: python quality-pilot-387/journey-expansion-1493/wanxiang-vertical-grid-1644/build_wanxiang.py

The original archived source (Chatterjee.kaushik, 2019, CC BY-SA 4.0, [Commons file](https://commons.wikimedia.org/wiki/File:View_from_the_Shanghai_Tower_observatory_deck.jpg)) remains owner-private in the existing reference directory. Only observed architectural form and manually marked roof corners are used; no pixels are baked/projected onto the mesh.

The architect's [project description](https://www.gmp.de/en/projects/524/wanxiang-plaza-office-building) identifies the building as an approximately 80 m square-plan headquarters, white natural stone cladding, and double-height windows. The [contractor project description](https://qingtai-group.com/index.php?c=show&id=49) identifies 19 storeys with 3-storey podium and levels 4–19 office tower. OpenStreetMap contributor geometry (ODbL1.0) whole way 165166856, podium 520990203 and main part 520990204 gives the rectangular 38.756 × 35.540 m main tower footprint. The map part's incorrect 35-floor attribute is not used.

The fixed archived camera and source image identify 4 roof corners: two used for bounded effective roof top fit, two withheld. The fit reaches the 84 m upper bound around the architect's ~80 m estimate. The held-out median corner error falls from 10.15 to 5.71 px at 1500px width. This effective candidate height is an approximation and may absorb prior camera or footprint uncertainty. It is not a surveyed building height.

Main mesh: 11,822 nondegenerate triangles, physical stone frame, 10 bays per face, 8 two-storey window rows, lower podium, dark roof and circular core-shaped roof structure. Recessed windows, vent count and historical illuminated white frames are interpreted from the single 2019 photograph. Current illumination unknown. Suggested materials provide candidate night emission parameters; a real renderer must evaluate them visually against the source-relative targets. No exact individual appearance/light program claimed.

wanxiang-mesh.npz uses x east, y up, z south and contains vertices, triangles, material_ids. wanxiang-public.json provides source facts, mapped polygons, pose error checks, PBR/night material suggestions and geometry audit. Replace generic whole/part proxies only for the three Wanxiang map IDs; retain adjacent structures.

roof-fit-private.jpg is an owner-private overlay containing source image pixels; DO NOT commit it. Source code and aggregate public JSON carry no raw pixels and may be checkpointed with source attribution.
