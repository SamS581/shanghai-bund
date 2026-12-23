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
