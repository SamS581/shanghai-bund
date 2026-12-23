# Asset register / geographic gate

- [OpenStreetMap](https://www.openstreetmap.org/copyright), ODbL 1.0: local river boundary, west/east building footprints, height/level tags from the bounded XML API extracts. Transformed database included with [provenance, reproducibility and licensing](../data/README.md) and visible attribution. OSM data is not a precision survey.
- Original procedural architecture and textures: landmark outline approximations, facade materials, railings, paving, sky and water. Heights from source tags where available; floor-based or default estimates are labeled. No third-party imagery.
- [Poly Haven Shanghai Bund](https://polyhaven.com/a/shanghai_bund): CC0 nighttime equirectangular HDR photo, not daylight, not a translational 3D scene. Candidate for reference/lighting in a separately labeled night comparison. Not imported.
- UrbanScene3D and other scans: excluded until exact coverage and redistribution rights are established.

Next visual gate: reconstruct landmark-specific facade proportions and detailed physical materials, verify actual pedestrian elevation and geometry, and align eye-level images with legally cleared matched viewpoints. Current scene is mapped massing, not photorealistic.

## 0.3 material and architecture study
- Photographed surface maps from [Poly Haven](https://polyhaven.com), all [CC0](https://polyhaven.com/license): [Granite Tile 04](https://polyhaven.com/a/granite_tile_04), [Asphalt 01](https://polyhaven.com/a/asphalt_01), [Sandstone Blocks 04](https://polyhaven.com/a/sandstone_blocks_04). Local 512 px WebP color, roughness and OpenGL normal maps, reduced from upstream 1K JPG files. Source URLs, source MD5s and derived file SHA-256 checksums are in `public/materials/manifest.json`. These are visually plausible material substitutes, not scans of the actual Bund pavement/stone.
- Architectural reference (viewed only, photographs not distributed): Hermann Luyken's [Bund panorama](https://commons.wikimedia.org/wiki/File:2014.11.16.144807_HSBC_Building_Customs_House_The_Bund_Shanghai.jpg) (CC0), Legolas1024's [Peace Hotel front](https://commons.wikimedia.org/wiki/File:和平饭店北楼·华懋饭店·上海.jpg) (CC BY-SA 4.0), [Shanghai government Customs House description](https://touch.shio.gov.cn/jsp/zfxw_detail.jsp?id=20250929181837586) (79.2 m height, 5.4 m clock), and the [Peace Hotel restoration project](https://www.goldmantis.com/en/projects/250).
- Authored geometry after references: Customs House's four-column portico and clock tower, HSBC's colonnade/pediment and raised dome, and Peace Hotel's stepped copper pyramidal crown. Facade windows and cornices have physical relief. Exact bay dimensions, placement, elevation, roof dimensions and other building proportions are visual estimates; the geometry is not surveyed or scanned.
- Street furniture, hedges, curb markings and trees are authored approximate scene dressing, not mapped fixtures. No AI-generated photographs or unlicensed imagery.

## 0.5 optional photo projection
- Two reference photographs (both CC0), exactly the sources and dates in [the reference-view study](REFERENCE_VIEWS.md). Original source file hashes: Pudong SHA-1 `fd34f7429941eca8376459e6d2fdddf7f15af810`; Bund SHA-1 `10bb4f708609fff889f31471174249a17b876572`. Source files are not distributed; derived 1920-pixel-wide WebP textures include manually drawn alpha masks removing most sky, water and foreground people. Regenerate with `python scripts/build_projection_assets.py pudong.jpg bund.jpg` (Pillow).
- `public/photos/pudong.webp` SHA-256 `89954bee2b83d0dcdb9b8fda8087e2586d20c581c56bdadb6be650c61c893eef`.
- `public/photos/bund.webp` SHA-256 `83cbc66bcb1ece091a982a2a97e41fd8d720b976098e2b91811749fdc90bb877`.
- Projected pixels are view-dependent textures on the 3D meshes. Inaccurate geometry, occlusions, lighting baked into the photos, and two different image dates limit fidelity. These images cannot support a true Gaussian-splat reconstruction without many overlapping camera views.

v0.6: separate [CNBH height grid source and license](../data/HEIGHTS.md); CC BY 4.0. Six individual architectural-height facts verified from Skyscraper Center building pages. No new imagery or commercial 3D asset imported.

v0.7: CC0 [Poly Haven Tree Small 02](https://polyhaven.com/a/tree_small_02) leaf diffuse/alpha and bark atlas textures. The leaf atlas is cropped, color-masked and composed into a procedural branch card, and the bark atlas is cropped/resampled. Exact upstream files and derived SHA-256 values are in `public/materials/tree-manifest.json`. Trees and hedges are authored instanced cards/branch geometry, not the original full-resolution tree model. Cars and ferry models are original approximate procedural scene dressing. No third-party people mesh was imported; a candidate source returned a download-protection placeholder instead of the advertised model.

v0.7 overcast lighting: [Kloofendal Overcast (Pure Sky)](https://polyhaven.com/a/kloofendal_overcast_puresky), Greg Zaal / Poly Haven, CC0. Original 1K Radiance HDR [download](https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/kloofendal_overcast_puresky_1k.hdr), MD5 `d5c53f6432193893e7dc17eb65e67409`. Reduced and exposure-normalized with `scripts/prepare_sky.py` to 256 × 128 linear HDR environment (`583e4848f8eb5cc508505a1b30179aa5fee29bf3252eb8461fa8d9540a5a8090` SHA-256) and separately tonemapped 1024 × 512 sky background (`d8ed91116d04deed9832efe4d9d0d163188bc80a3722a8e9504498d6e455ab0b` SHA-256). Generic overcast sky substitute, not a photograph of actual Shanghai weather.

v0.9 night lighting: [Shanghai Bund](https://polyhaven.com/a/shanghai_bund), Greg Zaal / Poly Haven, CC0, night HDR capture from the real Bund. Source [1K HDR](https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/1k/shanghai_bund_1k.hdr) MD5 `682071576d231d9ed36309cbe511309f`. `scripts/prepare_night_sky.py` creates an exposure-adjusted and capped 256 × 128 HDR environment map (SHA-256 `1c16456a7bfb7563172667e8a4dc6305ec93b6f70c3bc9d8fd147c20b2edbffe`) and a sky-only tonal gradient derived from median rows of the photographed upper sky (SHA-256 `7e89c12d4d824b3b9d64cf9d136f53c837b350bb65082abafabf52be6f7c1250`). The HDR panorama illuminates/refers in materials; the original full panorama is not used as the visible scenery, avoiding doubling the authored 3D buildings.

The illuminated window variations, tower accent lights, building wash, street lamps, glow sprites and water-light reflections are authored visual approximations, not a survey or copy of a particular nightly light program. Night photography from the 2026 CC0 [reference](https://commons.wikimedia.org/wiki/File:Pudong_skyline_at_night_from_Huangpu_River_20260417_(2).jpg) informed the color palette; calibration from its GPS tags did not match the view well enough to import it as projective texture. Daytime photographic projection is deliberately disabled in night mode.

## 0.10 visitor entourage
Four explicitly CC0, synthetically generated static figure meshes from Mint's public model library: [Realistic Human](https://mint.gg/free-3d-models/realistic-human?download=glb), [Realistic Person](https://mint.gg/free-3d-models/realistic-person?download=glb), [Chinese Woman in Casual Clothes](https://mint.gg/free-3d-models/chinese-woman-in-casual-clothes), and [Realistic Young Asian Man](https://mint.gg/free-3d-models/realistic-young-asian-man). No real visitors were scanned, tracked or individually represented. These are synthetic scene dressing, not a crowd simulation or real-world reconstruction.

The original GLBs (roughly 19k triangles, 1.3–2 MB each) were decimated in Blender 4.3.2 to 3,000 triangles per figure, with color images resized to 256 pixels and texture JPEG compression; normal/roughness maps were removed for this LOD. Reproduce via `blender -b --factory-startup --python scripts/optimize_figures.py -- public/models human.glb person.glb chinese-woman.glb asian-man.glb`. The optimized CC0 figures are instanced spatially and scaled uniformly to ordinary adult heights. They are stationary and placed outside the navigable corridor.

Original downloads/checksums:
- `human.glb`: [GLB](https://cdn.mint.gg/owned-artifacts/66a66d41a30b6a5bd779dc4ee29fdd227531e837ae01ad8a8e3ba9b9f8fb3c6b), SHA256 7ea3a18461b761e5dbadf9eefe5ed2fa6e289427ac49cc53ba0f1928349aff09.
- `person.glb`: [GLB](https://cdn.mint.gg/owned-artifacts/345db537d9511721361ece8f359731975285020afc400473d4a92256a73449f1), SHA256 01c5eba719d1af8a435029bcd5f55081c1c328b4bcaa65f0911151bf79a5ad34.
- `chinese-woman.glb`: [GLB](https://cdn.mint.gg/owned-artifacts/4dc7a52758d6d9fbe8a9be27f501b61d8701e21b577ea514f4400fe08d1e2bc2), SHA256 b7579b3adf75e0f9bbd062b8dbe77909a1c77780a22e74d9e007b1298d9ad8b0.
- `asian-man.glb`: [GLB](https://cdn.mint.gg/owned-artifacts/2b6514faa3208b8467ac367890c1b15d9246a5399dcf2d9813ba639a95f6b8f9), SHA256 3d2d09d770ea3fdb17705287b9668737debec5d09be61cd610b9be42a19537e9.

Optimized asset checksums:

- `public/models/asian-man.glb`: `446a936b8a58a23e72eb3fcfa8dfebfe3f1a45031ed8e1718a61a5fa2f0c908a`
- `public/models/chinese-woman.glb`: `0e919ccc1aaa00f34c5c55b770e707a50cf1144eb6b663b99eb313d51f3d01ad`
- `public/models/human.glb`: `91648bbe9e8d268b9ebf2ff1376cdcb5ca949f837ac7e54db7295e866c7dbe2e`
- `public/models/person.glb`: `7dde2d2e2fb4847f49738be8faa365031da1321b357155f78485d8d8ca528697`
