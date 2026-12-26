# Independent lower plaza candidate: L bench and optional tree support

## Integration
- bench-geometry-v1-private.npz, bench-geometry-v1-public.json: selected as candidate for actual render, not validated scene result. Source-supported top wood textures bench-{long,short}-manual-dusk-private.png; alpha=0 uses opaque timber fallback. 204 triangles. No proxy hiding is required unless a geometrically matching pre-existing bench is explicitly identified.
- tree-support-geometry-v1-private.npz, matching -public.json: optional trunk and support stake (368 triangles). Enable only if an existing source-supported foliage layer occupies measured center. No broad foliage; must not be shown as a visibly amputated trunk. Stake support feet and radii authored approximations.
- tree-pit-decal-geometry-v1-private.npz, matching -public.json: optional dark circle (188 triangles). Do not import blindly; measured elevation is 0.286m above previously chosen flat lower-terrain patch. Project onto chosen local ground or omit to avoid floating geometry.
- V local X,Y,Z, Blender=(X,-Z,Y), F triangular indices, M per triangle material, UV per triangle corner. JSON material arrays correspond locally to each mesh.
- No Blender, shared scene edits, commit or upload. No walkability/topological extension or full realism claim.

## Evidence
- Bench: measured top corners in seven training views, fitting orthogonal 3.516m long and 1.196m short arms, respective top widths 0.419m / 0.648m; top Y−5.865. 27 manual rays for five corners, median joint residual 2.97 px at 1080×720/focal850. Hidden sixth corner constrained by right angle. Exact dark pedestal sizes, plank spacing and lengths inferred.
- Whole reserve geometry: unrefined registered poses yield raw median errors 33.8,9.9,18.2 px in 3 views, one with only one reliably visible corner. Translation-removed diagnostic 3.08 and1.35px in two multicorners. Camera misregistration remains possible; not proof of independent absolute placement. Fourth reserve rail-occluded and unscored. Candidate not shifted based on holdouts.
- Wood: six training crops manually outline unoccupied timber, cross-view corroboration and camera span; 0.611m² supported color mostly near elbow. Semantic-only texture rejected for excessive overfiltering. Far end excluded because same seated person dominates. Colors are actual dusk appearance, not material albedo.
- Tree pit circle source fit from varying silhouettes (not fixed tangent correspondences): center [190.918,-6.293,547.786] radius0.418m, median absolute bounding-edge residual1.16px, held-out-by-train-view mean edge residuals0.96–4.17px. Tree root direct fit less reliable; measured support tie median3.96px at [191.083,-4.084,547.939]. Trunk radius0.08m approximation. Tripod stake design visually evidenced, feet/length/radii inferred. Pit Y implies bench top about0.427m above nearby local ground (not exact underlying bench ground), versus about0.714m above prior flat patch. Verify contact.
- Second trunk exploratory fit not selected: root median3.76px, tie median11px; matching tip inconsistent and some views obscured. No extrapolated copies.

## Sources
2026-11-20 360° panorama capture, Mapillary / andreymaznyak CC BY-SA 4.0, existing registered camera and masks. No vendor images or unverified external content copied. Source-derived textures and holdout crops stay private pending publication license/attribution handling.

## Reproduce
Run make_planter.py, detail_planter.py, fit_bench.py, fit_regular.py, reserve_bench.py, validate_bench.py, bake_bench.py (rejected semantic-only comparison), bake_bench_manual.py, fit_tree.py, fit_pit.py, build_fixture.py. One OpenMP/BLAS thread. Requires NumPy, SciPy, OpenCV, PIL and shared registered captures. crop_context.py copied from earlier candidate to isolate this work.
