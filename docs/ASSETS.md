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

## 0.11 fixed façade textures (CC BY-SA 4.0)
These are separate photographic derivatives under [Creative Commons Attribution-ShareAlike 4.0](https://creativecommons.org/licenses/by-sa/4.0/), not CC0. Their use does not change the licensing of the independently authored renderer or the ODbL map data. Each photograph was cropped, perspective-rectified, mildly color-balanced, and compressed with `scripts/rectify_facades.py`. The visible browser credit identifies both photographers, links the originals and links the license; the individual derived textures remain under that same license.

- **ScareCriterion12**, [Shanghai Customs House Dec 2017](https://commons.wikimedia.org/wiki/File:Shanghai_Customs_House_Dec_2017.jpg), 24 December 2017, CC BY-SA 4.0. Original SHA256 `0ca633652f38499bd4b7d8f476055dfbea2efe2a32ee53d126c3f595dd8715d9`. Derived fixed map `public/facades/customs-facade.webp`.
- **ScareCriterion12**, [HSBC Building, The Bund, Dec 2017](https://commons.wikimedia.org/wiki/File:HSBC_Building,_The_Bund,_Dec_2017.jpg), 24 December 2017, CC BY-SA 4.0. Original SHA256 `b4063ab57276e6b06039ed2607ae572ea987f9b65b5e0224b912191b94e0cf69`. Derived maps `hsbc-facade.webp` and `hsbc-crown.webp`.
- **Legolas1024**, [Peace Hotel north building, Shanghai (2020)](https://commons.wikimedia.org/wiki/File:和平饭店北楼·华懋饭店·上海.jpg), 28 January 2020, CC BY-SA 4.0. Original SHA256 `183c52af0c0da7e5da0ca630b4aa987f911930143a743b6c6ddf118db32fb886`. Derived fixed map `peace-facade.webp`.

The historic architecture of these three 1920s landmarks was designed by Palmer & Turner; the textures reproduce cropped photographic surface appearance rather than full measured structural geometry. Baked lighting, foreground poles/obstructions and perspective remain limitations. The daytime local facade maps are stable while moving, unlike the separate optional camera-projection mode. No daytime textures are forced into the night scene. Facade body heights 30 m HSBC, 40 m Customs, 48 m Peace Hotel are approximate architectural body heights, not new published survey measurements; they align the previously floating façade faces with their 3D massing. The published Customs tower height remains 79.2 m.

Derivative texture checksums (CC BY-SA 4.0):

- `public/facades/customs-facade.webp`: `020e5aeb6b343b874cf4de96d19b982457540af265b1e6ca9091f62353697637`
- `public/facades/hsbc-crown.webp`: `abef1ee254fe580bdc09212a29dcba30845591e99bfdf61257e0e956444a4c0c`
- `public/facades/hsbc-facade.webp`: `96b1ad0a570765de7e45f403a50d5f6efbb322b7105caf8c9d4bffc48f2b7f57`
- `public/facades/peace-facade.webp`: `1a5c67e62ce2742c24bc8d00822a85a0048ccebb4e1afaad1f43bcca12458a1a`

The Customs House source footprint has contiguous nearly collinear frontage segments and several overlapping level-tagged rooftop polygons. The local photo frame spans the complete straight frontage rather than just its longest individual segment. The overlapping corner footprints are represented as approximate raised roof details and the central clock footprint is represented by the authored clock tower, avoiding duplicate full-height boxes in front of the façade. These are visual interpretations of map geometry.

### Authored promenade details, v0.14

Visual reference: [Balon Greyjoy, 20191112 Bund walkway-2](https://commons.wikimedia.org/wiki/File:20191112_Bund_walkway-2.jpg), 12 November 2019, CC0. The photograph is used as a design/appearance reference only; its pixels are not shipped. Source imagery shows masonry rail piers, dark horizontal metal rails, dark transverse bands in the paving, and lamps on the river edge. The reconstructed dimensions, spacing, surface elevations and lamp positions are estimates. The actual 3D walkway limits remain the mapped bounds; no assumption about current fixture placement or specific stair elevations is made.

### Pudong waterfront architectural references, v0.16
- [Museum of Art Pudong](https://museumofartpd.org.cn/en/mediadetail?id=83) describes the two mirror halls at 53 m long and about 6 m and 11 m tall. [Architect's project page](https://www.jeannouvel.com/en/projects/shanghai-pudong-art-museum/) and [architect's completion notice](https://www.jeannouvel.com/en/news/livraison-2/) support the pale stone/glass treatment facing the Bund. The model uses its mapped 30 m mass with these two dimensioned glass strips; mullions, setbacks and reflectance are approximations.
- The Shanghai International Convention Center's mapped footprint contains unmistakable circular masses; approximate 25 m and 19 m radius globe meshes and a procedural glazing grid are authored from those curves. No claim of geographic map artwork or exact structural measurements.
- [Super Brand Mall operator](https://superbrandmall.com/en/about-us) reports ten aboveground floors; the existing 35 m raster estimate is retained and its former historic masonry texture replaced with an authored glass curtain wall. Images from these sites are not distributed.

### Sunny daylight environment, v0.17
[Poly Haven Kloppenheim 03 (Pure Sky)](https://polyhaven.com/a/kloppenheim_03_puresky), Greg Zaal (original), Jarod Guest (sky edits), CC0. Source 1K Radiance HDR SHA256 `9806bc452fc8e1564418e7b45b50683732c0b37584423fa026ff0e2edf4eb1ce`. `python scripts/prepare_sunny_sky.py SOURCE.hdr` generates normalized and capped 256 × 128 lighting HDR plus a 1024 × 512 display WebP. Derived SHA256s: HDR `622011340dfd039ebf02c16b8ab34bba24edcfb8d896aaada9033c0fca4abd9e`, WebP `0b1b8219267a8f592bb0015a2e716a445e6996535b7c2972aee148a7764d5c93`. The image is a generic pure sky, not a photograph of the Bund or its exact weather. Approximate dominant light direction is estimated from the brightest source pixel.

### v0.24 additional historical facades

Three local, wall-attached photo maps, using openly licensed source photographs. Perspective correction selects a planar front-facing region, excludes street furniture with alpha masks, and fills some occlusions with reflected counterparts from the same facade; those fills are approximations, not hidden-surface evidence. Exact attribution and modification descriptions are also visible within the app.

| Asset | Original, credit and license | Original SHA256 |
|---|---|---|
| `merchants-facade.webp` | [20210-Shanghai, China Merchants Steam Navigation Company](https://commons.wikimedia.org/wiki/File:20210-Shanghai,_China_Merchants_Steam_Navigation_Company.jpg), xiquinhosilva, Oct 11 2016, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/) | d7b639c8167a366305d5a3dffebac5bf38c011c27f1a7ab2de7d14cf246799ec |
| `telegraph-facade.webp` | [20216-Shanghai, Great Northern Telegraph Building](https://commons.wikimedia.org/wiki/File:20216-Shanghai,_Great_Northern_Telegraph_Building.jpg), xiquinhosilva, Oct 11 2016, CC BY 2.0 | f258c7b6ae1cfeb1d79420126935ede0c6f4d9e88c1e8af8309e3fab2451a08a |
| `bank-of-china-facade.webp` | [Bank of China Building, Shanghai 20250501](https://commons.wikimedia.org/wiki/File:Bank_of_China_Building,_Shanghai_20250501.jpg), Suicasmo, May 1 2025, CC0 | bfb197d68030b30325ea861353cc84bfdf0561e8d8e0aded662272b712c7657a |

Generate with `python scripts/rectify_additional_facades.py INPUT_DIR` using original photos named 147298490.jpg, 147298491.jpg, boc-20250501.jpg (see source links). Derived SHA256s respectively `7685b91edc9b9bffec16b5cc374ac9b5d90cb582b13224e6b86f8c79d246eef3`, `2292c8f5526fd6c397135f72de60edd2d6b5c232a532e959b08a6e347edaf6db`, `3e7f50e3d788ffe25afb12b6632bd5595ffd2173c7cec915ae2fe0c73e6029e6`.

The China Merchants three-storey brick frontage and the Telegraph building's two roof pavilions now have approximate geometry informed by those photos and mapped widths. The Bank of China account specifies 227 ft (69.19 m), including its overhanging roof ([owner archive](https://www.boc.cn/en/aboutboc/ab7/200809/t20080926_1601875.html)); the model uses 69.1 m architectural height, a stepped main tower and explicit entrance projection. Shorter building body heights are photo-ratio estimates, not published measurements. Fixed photo maps remain unchanged when camera-dependent photo mode is enabled.

### v0.25 captured Telegraph patch
[Chainwit., Bangkok Bank Building in Shanghai (2024), images 01–04](https://commons.wikimedia.org/wiki/Category:Great_Northern_Telegraph_Building), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Reconstructed coordinates/mesh and masked source image 02 night texture derived from these photographs. Source hashes in `data/reconstruction/telegraph-sfm.json`; processing and registration explained in [RECONSTRUCTION_NEXT.md](RECONSTRUCTION_NEXT.md). Not measured illumination or a dense captured scene; missing areas have no captured surface.

### v0.27 night facade materials
- `telegraph-night.webp`: Chainwit., image 02 in [Bangkok Bank Building in Shanghai (2024)](https://commons.wikimedia.org/wiki/Category:Great_Northern_Telegraph_Building), April 24 2024, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source SHA256 `46c25f00d892ae4fe2fc9dce6f7b3bb7b65bc77fea453192d2102bf013817c49`. Perspective rectified, masked street lamps and mirrored facade fills. Derivative SHA256 `e5802708349902764b7856c21296f96b1e5e409a3ee969fc2571af2e2cd9daf1`.
- `bank-of-china-night.webp`: Suicasmo, [Bank of China Building, Shanghai 20250503](https://commons.wikimedia.org/wiki/File:Bank_of_China_Building,_Shanghai_20250503.jpg), May 3 2025, CC0. Source SHA256 `a0a928a7c02596c202761bd3f62a9508bb2683b07772b3ad21b8bf32496b72a7`. Rectified and masked; missing areas are filled with the documented daytime map color-scaled by median nighttime/daytime channel ratios (0.994, 0.804, 0.516). Derivative SHA256 `ccec9b5ccc3f00c09af541913c6836a5ee83dca1720f708976fbdcf84e44ff92`.

Regenerate both with `python scripts/rectify_night_facades.py INPUT_DIR`. The material is illuminated by the photograph itself, not a measurement of physical surface reflectance or brightness. Both remain stable fixed wall maps while walking.

### v0.28 photo-depth study
- Greg Zaal / Poly Haven, [Shanghai Bund](https://polyhaven.com/a/shanghai_bund) (2018), CC0. Tonemapped source [JPG](https://dl.polyhaven.org/file/ph-assets/HDRIs/extra/Tonemapped%20JPG/shanghai_bund.jpg), 8192 × 4096, verified provider MD5 `e32d5336319873cdb1e9acecf1e45bc2`; archived Commons copy has the same MD5. Approximate capture coordinates [31.241683, 121.486014](https://commons.wikimedia.org/wiki/File:Shanghai_bund_%E2%80%93_Panorama_(Greg_Zaal_via_Poly_Haven).jpg).
- Depth Anything V2 Small ([original Apache-2.0 model](https://huggingface.co/depth-anything/Depth-Anything-V2-Small), [ONNX export](https://huggingface.co/onnx-community/depth-anything-v2-small/tree/4472b7362082ad9968fee890ca0f1e5aca36b93d)); model weights are not shipped, only inference-derived depth. Source and output checksums in `data/reconstruction/panorama-study.json`.
- `public/panorama/bund-2018.webp` is a downsampled and compressed version of that actual photograph. `depth.webp` encodes 16-bit logarithmic radial estimates in its red/green channels. The study reproduces a 2018 view; it does not imply current fixture placement or physically measured depth.

### v0.29 dense multi-view facade
The dense depth grid is derived from the same four CC BY 4.0 Chainwit. photographs documented under v0.25, using a photometric plane sweep; all source hashes and original attribution are unchanged. No additional photo content is introduced.

### v0.30 photographic skyline
DvTor8303, [Pudong Skyline from The Bund 20260417](https://commons.wikimedia.org/wiki/File:Pudong_Skyline_from_The_Bund_20260417.jpg), April 17 2026, CC0; original 8192 × 3645 SHA256 `e42bd635f209f143c0f0d1e8cf6a9ea0d9f219a87b5614733f74a18fca7d53eb`. The 3840 × 1709 color texture retains the actual source photography and previously prepared silhouette mask. Depth and layer estimates are derived from OSM/Overture geometry and heights plus manual landmark priors; geographic derived data retains its source database attribution and license. No new source image was fabricated. Derivative texture checksums below.
- `pudong-proxy-depth.webp`: `3119d556665dd3bcd3801f660b1e25bc6dc1b0b0a5e1d71c7fdeefe8967cbeb4`
- `pudong-proxy-labels.webp`: `c2d2f11553ef45a99cde693ec967a428a3338afcd2a2b217f9beaadc4ad91179`
- `pudong-proxy-photo.webp`: `8ca210350aac242856f3b9cd0b5cf1b4e54ebba11bd8bd06c1fcfaf4dbae3898`

### v0.31 central historic row, CC0
All seven May 1 2025 originals are by Suicasmo, own work, CC0. The renderer uses perspective-rectified front-facing material maps, with foreground furniture/pedestrians masked, some missing areas filled from mirrored corresponding wall portions or narrow local inpainting. The photographic relief profiles and crown forms are approximations based on visual reference and OSM frontage widths. They do not constitute measured architectural geometry. Original and derived SHA256 checksums:
- [Bank of Communications Building, Shanghai 20250501](https://commons.wikimedia.org/wiki/File:Bank_of_Communications_Building%2C_Shanghai_20250501.jpg): source `b768d0cf0099d3443b8d52b40830f3c983c96be846eea6e4e58a13e0844fe5d9`, derivative `f3a4ccd88ee6f1a874a6c1c54c0b6b5d99fbbe9c560e36751243835c7e539b7e`.
- [Former Russo-Chinese Bank Building, Shanghai 20250501](https://commons.wikimedia.org/wiki/File:Former_Russo-Chinese_Bank_Building%2C_Shanghai_20250501.jpg): source `4aaf6b17ea10d749d268dd6e48ca347daf3e3674a3432e4536103949c0f080d9`, derivative `db39ff714b0dcda5dbe50bb5affa5ef315a8ad02e694623fbf81baaf544e190d`.
- [Bank of Taiwan Building, Shanghai 20250501](https://commons.wikimedia.org/wiki/File:Bank_of_Taiwan_Building%2C_Shanghai_20250501.jpg): source `6d798f947c4e9210569ee72aa93f14652a13240ad8f5552e21c6ebb95d00ae52`, derivative `67e859c622c86739c785b51166f700400989cc7208c8906988bb982185b49b48`.
- [North China Daily News Building 20250501](https://commons.wikimedia.org/wiki/File:North_China_Daily_News_Building_20250501.jpg): source `0a7efe74f0c8acd24f115123c70f538793a07249a44cc430028c85ced58cd7b7`, derivative `08654583dfbdd285300b69a1b0dc38698fca07e26c226bdf55954131c01362d0`.
- [Chartered Bank Building, Shanghai 20250501](https://commons.wikimedia.org/wiki/File:Chartered_Bank_Building%2C_Shanghai_20250501.jpg): source `cec784eb2b74d317a29a25f2ce5ee682f55eced576429993dd1a6bedb4416312`, derivative `98117cc2eec26c0491cce8e7b82aa4b3cb9aa13e7e17f83d8f02f9e1d5dc6aee`.
- [Shanghai Palace Hotel 20250501](https://commons.wikimedia.org/wiki/File:Shanghai_Palace_Hotel_20250501.jpg): source `62850f3a23303c4b358037b3deed4c84091b4fbc0240afab1159538d115073ea`, derivative `9bf92f30cb8a7d992741a71c3acec5fd23bf312c493bf24acb520a9500d5ba39`.
- [Former Yokohama Specie Bank Building Shanghai 20250501](https://commons.wikimedia.org/wiki/File:Former_Yokohama_Specie_Bank_Building_Shanghai_20250501.jpg): source `5547914ac8884f3aa3e5f58f8b90adcf66d272d5251275e6e695166cf3d5c0d1`, derivative `6d0d3ccf6a9871e764f8056fa3516057ef026b1c03f040a736385d89aecf48b9`.

Regenerate with `python scripts/rectify_central_row.py INPUT_DIR` using inputs named by the seven asset keys above.

### v0.32 nighttime photographic skyline
DvTor8303, [Pudong skyline at night from Huangpu River 20260417 (2)](https://commons.wikimedia.org/wiki/File:Pudong_skyline_at_night_from_Huangpu_River_20260417_(2).jpg), April 17 2026, CC0. Original 8192 × 5114 SHA256 `8f8e3f708113c9de77c909881994006e72e2b38debd144df6be52904c4e9aa51`. Perspective-corrected and manually masked to visible skyline; approximate layer depths use the same geographic framework as the day study. Sky gradient estimated from the actual photo's upper unobstructed regions, not an independent measured illumination environment.
- `pudong-night-labels.webp`: `517a49c55f1f5860ce4ca0de0da9ab4bafcbe4b80c14e79b4fb42b2691aa4247`
- `pudong-night-photo.webp`: `a7124a592bdca0131d74fec952d36fd3d89421f2eb3b48bcf89c42937789bd75`
- `pudong-night-sky.webp`: `b5ca2df510744ae2faa1242afbc01128cb79c0074b96b08b1cc1ebf14c7ca6cb`

### v0.33 walkway appearance study
Balon Greyjoy, [20191112 Bund walkway-2](https://commons.wikimedia.org/wiki/File:20191112_Bund_walkway-2.jpg), CC0, original SHA256 `c20e63b0e746bb2f97b80fad434b79f5a85e06d2d2cd4fe874ffb1ee668f937c`. The small `bund-pier-photo.webp` is a rectified/cropped stone face sample from the photograph, not calibrated diffuse reflectance. The same photo is used as a visual reference for the estimated stepped platform and planting arrangement. No claim is made about the exact present-day identity or heights of all four OSM rings. The existing scanned stone and granite maps remain their original licenses.

Derived pier photo SHA256: `7b644e8430ffbf191d79f2534a118f935fbb4aaf6918952b4a8c92dfca88a322`.

### v0.34 street life
- Suicasmo, [The Bund 20250501](https://commons.wikimedia.org/wiki/File:The_Bund_20250501.jpg), CC0, original May 1 2025. `taiwan-south.webp` is the visible portion of the Bank of Taiwan south wall, perspective-rectified from that oblique image; its mapped extent is a partial-width estimate. The remainder of the side is authored. A second exploratory AIA side crop is not shipped because the view is obstructed.
- Balon Greyjoy, [20191112 Bund walkway-2](https://commons.wikimedia.org/wiki/File:20191112_Bund_walkway-2.jpg), CC0. Three small visitor photograph derivatives (1, 2, 5) were locally segmented and manually masked; used as illustrative distant sprites only, with the existing 3D near fallback. Source and output hashes in `data/visitor-photo-manifest.json`; no current people tracking or personal identifiers are stored. Reproduce in a temporary output directory with `scripts/refine_visitor_masks.py`, followed by `scripts/clean_photo_visitors.py`, keeping only 1, 2 and 5.
- The generic sedan mesh is authored, not a licensed replica of a specific real car.

Taiwan side original SHA256: `c56f1a5b5d8d3c5cb391d5fa6d5b246a7edb4fd8dba5c2cc573de2aad134368c`; derivative SHA256: `91354be2100ce2a830bad03e9193b279213a85c122d46dbabcb171b8f7ef9493`.

### v0.35 multi-view neural geometry
Inputs: Suicasmo's CC0 May 1 2025 photographs `The Bund 20250501.jpg`, `Bank of Taiwan Building, Shanghai 20250501.jpg`, `North China Daily News Building 20250501.jpg`, `Chartered Bank Building, Shanghai 20250501.jpg` and `Shanghai Palace Hotel 20250501.jpg`; individual hashes above and in the neural mesh manifest. The four shipped color maps contain downsampled/padded samples of original photographs, not synthesized paintings. Estimated depth from [DA3 Small](https://huggingface.co/depth-anything/DA3-SMALL/tree/e08cab65ca0ec38e7826075418411ab90cab4da3) Apache-2.0 weights, SHA256 `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf`; [upstream code](https://github.com/ByteDance-Seed/Depth-Anything-3) pinned revision `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`. Weights are not shipped. Output geometry combines learned estimation and mapped alignment; geometry derived from OSM retains source database attribution.

### v0.36 stereo skyline
- DvTor8303, [Pudong Skyline from The Bund 20260417](https://commons.wikimedia.org/wiki/File:Pudong_Skyline_from_The_Bund_20260417.jpg), CC0, original JPEG SHA256 `e42bd635f209f143c0f0d1e8cf6a9ea0d9f219a87b5614733f74a18fca7d53eb`.
- Radosław Botev / Nomos Foundation, [Lujiazui from the Bund (1)](https://commons.wikimedia.org/wiki/File:Lujiazui_from_the_Bund_(1).jpg), [CC BY 3.0 Poland](https://creativecommons.org/licenses/by/3.0/pl/), July 23 2026, original JPEG SHA256 `36f521b0ebe1fa35e349daf6a9cc6621d665ccf233b1e8709e4c27233c3eb1ea`. Resized, tonal normalization and matched to the April image to estimate stereo range; no original July color image shipped.
- Derived geographic/stereo depth map `pudong-stereo-depth.webp` SHA256 `73ce6df4a86c221a53b499c7fc3de316522b6599d57ea5f4a3b401416776029a` contains lossless packed radial distances with direct support (blue=255) and fallback (blue=80) labels. Map prior retains OSM attribution. The two original photos are not included in the repo.

### v0.37 July sunny stereo
The previously documented Radosław Botev / Nomos Foundation July source under CC BY 3.0 Poland is now used in `pudong-july-photo.webp`, a 1920 × 1440 resampled photograph with a hand-traced and GrabCut-refined skyline mask. `pudong-july-sky.webp` is a gradient sampled from the photographed sky, not a panorama; the original sky illumination is not calibrated. `pudong-july-depth.webp` contains reverse stereo depth and mapped fallback with the same support encoding as the April map. July source derivatives retain the attribution and [CC BY 3.0 Poland license](https://creativecommons.org/licenses/by/3.0/pl/).
 
- `pudong-july-photo.webp`: SHA256 `6f1fde91af9537d59044232ae23d69a0760c35e840abed1b2c0077eeb876c1fc`
- `pudong-july-depth.webp`: SHA256 `00350c50a993d0ea40df22b4a78d66e474c0e1290527ce65579272bee7a991a4`
- `pudong-july-sky.webp`: SHA256 `9c203e50e66856cd1c7769a4719ad166fcd3dcaf22b78b699df2223b0c5f28e7`

### v0.38 Customs House video-derived portico
- LOVE SHANGHAI, [Shanghai March 2026 – Magical City Spring Walk | 4K HDR](https://www.youtube.com/watch?v=zBaL5GRhd0U), March 22 2026; original video metadata confirmed Creative Commons Attribution license (reuse allowed) on December 23 2026, and the [Wikimedia Commons copy](https://commons.wikimedia.org/wiki/File:Shanghai_March_2026_%E2%80%93_Magical_City_Spring_Walk_-_4K_HDR.webm) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Crops from frames around approximately 1:01–1:07, resampled and perspective-rectified to isolate architecture and pavement, excluding visible passersby and source watermark. The original video is not shipped.
- Source derivatives `customs-gate-left.webp`, `customs-gate-center.webp`, `customs-gate-right.webp`, `customs-column-stone.webp`, and `customs-sidewalk.webp` retain the CC BY 4.0 attribution. Portico shapes are authored estimates.

### v0.39 static video stereo patches
The three public/video/customs-walk-{29,41,49}.webp textures contain only manually selected static architecture and pavement from the already documented LOVE SHANGHAI March 2026 video under CC BY 4.0. Remaining image regions are cleared; video overlays and visible people outside static masks are excluded. Images are lens-undistorted and resampled to 640 × 360. Numeric geometry derives from calibrated multi-view matches with explicitly estimated ground scale and one mapped frontage anchor. Source watermark is outside the static samples; the UI and this ledger retain creator attribution.

### v0.40 west sidewalk materials
The new public/materials/bund-sidewalk-cobbles.webp and bund-sidewalk-tactile.webp are perspective-corrected crops from frame 029 of the previously attributed March 2026 LOVE SHANGHAI video, CC BY 4.0. They contain no people, text overlays or watermarks, and are repeated along the nearby illustrative west-side sidewalk. The public/facades/customs-sidewalk.webp sample is reused on broad paving.

### v0.41 HSBC roaring lion
The multi-view masked photographic atlas, vertex colors and silhouette/depth evidence derive from LOVE SHANGHAI's already attributed March 2026 video (CC BY 4.0); the 12 extracted frames show the north roaring-lion replica at the former HSBC entrance. No unmasked original frames are shipped in this asset; the model is a newly reconstructed approximate geometry and color sampling. Source date and license are recorded in v0.38. [HSBC history exhibition](https://history.hsbc.com/exhibitions/roaring-to-life) describes the original 1923 sculptures. The captured object is the modern replica shown in the video, not the original museum sculpture. The new plinth material is a stone face crop from source frame 012, perspective-rectified and reused on modeled pedestal surfaces. Statue scale and modeled placement are estimates.

### v0.42 HSBC quiet south lion
The south lion's distinct multi-view masks, stereo geometry and photographic atlas derive from a later pass in the same LOVE SHANGHAI March 2026 CC BY 4.0 video. No unmasked images of visitors are included. Approximate size and mapped pedestal position are not surveyed. The official [HSBC history timeline](https://history.hsbc.com/history/timeline/era-2) identifies the historic lions Stephen and Stitt; these reconstructions represent the replicas visible in the modern video.

### Connected March 2026 video track (v0.43)
Data: `data/reconstruction/extended-video-track.json`. Derived camera poses, quantized sparse point positions and observed RGB from LOVE SHANGHAI's [Shanghai March 2026 – Magical City Spring Walk](https://www.youtube.com/watch?v=zBaL5GRhd0U), Creative Commons Attribution (CC BY 4.0; uploader license previously verified). [Wikimedia Commons copy](https://commons.wikimedia.org/wiki/File:Shanghai_March_2026_%E2%80%93_Magical_City_Spring_Walk_-_4K_HDR.webm). Changes: selected, resized and masked video frames; COLMAP sequential triangulation, similarity alignment and centimeter quantization. No original video frames bundled. The 100-second extended segment is approximately source 89–189 s, with keyframe overlap. The model includes 10 shared frames and 51 new frames.

### Extended video depth surfaces (v0.44)
`data/reconstruction/extended-walk-dense.json`, and `public/video/extended-walk-*.webp` for eight source views. Same LOVE SHANGHAI March 2026 Creative Commons Attribution footage as v0.43. Modifications: selected static masonry/pavement, manually excluded moving foreground visitors, rectified calibrated frames, multi-view depth sweep, geometric regularization, photo masking and WebP compression. Derived data is incomplete, with no claim of accurate unobserved geometry.

### Aerial historic Bund (v0.45)
Source: [Aerial View of Shanghai Bund Skyline](https://www.pexels.com/video/aerial-view-of-shanghai-bund-skyline-33765200/) by changen chan, [Pexels License](https://www.pexels.com/license/). The free stock license permits modification and use as part of a larger project; the original footage is not redistributed here. Derived assets: `data/reconstruction/aerial-track.json`, `data/reconstruction/aerial-dense.json`, `public/video/aerial-bund-surface.webp`. Changes: sampled video frames, calibrated feature triangulation, ground plane and approximate mapped alignment, static-region multi-view stereo, quantized mesh, rectified masked photo texture. Source imagery is incorporated into the textured 3D experience as a transformed derivative, not offered as standalone stock footage.

### Aerial canopy observations (v0.46)
`data/reconstruction/aerial-canopies.json` derives approximate vegetation canopy centers, extents and local-relative height estimates from the calibrated changen chan Pexels aerial stereo asset (see v0.45). The green mask and spatial density peaks are observational estimates, not an individual-tree survey. The actual rendered broadleaf cards and bark remain the previously licensed foliage assets; the new tree geometry is authored around the measured canopy estimates.

### Historic lower promenade floral wall (v0.47)
Source: Balon Greyjoy, [20191112 HSBC Building Bund walkway-1.jpg](https://commons.wikimedia.org/wiki/File:20191112_HSBC_Building_Bund_walkway-1.jpg), CC0 1.0 as verified in Wikimedia file metadata. Source was cropped and perspective-rectified to form `public/materials/bund-flower-wall-2019.webp` and `bund-lower-paving-2019.webp`; flower-petal color mask creates `bund-flower-petal-card.webp`. Texture used as a repeating historical appearance sample on modeled approximate wall and small 3D relief. No visitors or faces included in crops. Actual plants and seasonal patterns today may differ. Existing leaf texture is reused under its earlier license.

### Connected southern street and geographic controls (v0.48)
`data/reconstruction/south-video-track.json` and `corrected-street-track.json` are additional derived calibrated camera and point geometry from the same LOVE SHANGHAI March 22, 2026 CC BY 4.0 footage. Source frames were sampled from an approximately source 185–330 s clip; the previous 15 shared frames tie the adjacent reconstruction. Three manually selected static masonry regions were fitted to approximate OpenStreetMap front-wall planes. No original footage is bundled. The merged point cloud removes 15 cm voxel duplicates in overlapping blocks.

### Corrected southern dense surfaces (v0.49)
`data/reconstruction/south-walk-dense.json`, `public/video/south-walk-*.webp` are derived from the same licensed LOVE SHANGHAI (CC BY 4.0) March 2026 walking footage. The reference video frames were cropped/masked to static masonry and paving, rectified with the calibrated radial camera, and resampled to 1440×810. The depth is from multi-view matching of selected reference/source frames, and geometry is placed using the named façade control correction from v0.48. The eight earlier dense surfaces receive the same correction for this comparison; neither the source movie nor full uncropped frames are bundled.

### Permanent southern historic landmarks (v0.50)
Sources, all Suicasmo (CC0, Wikimedia metadata verified): [China Merchants Bank Building, Shanghai 20250501.jpg](https://commons.wikimedia.org/wiki/File:China_Merchants_Bank_Building,_Shanghai_20250501.jpg), [Nissin Building 20250501.jpg](https://commons.wikimedia.org/wiki/File:Nissin_Building_20250501.jpg), [Union Building, Shanghai 20250501.jpg](https://commons.wikimedia.org/wiki/File:Union_Building,_Shanghai_20250501.jpg). Derived assets `no6-gothic-front.webp`, `no5-nissin-front.webp`, `no3-union-east.webp`, `no3-union-north.webp`, `no3-union-corner.webp`: perspective rectified, silhouettes masked, foreground pole obstruction locally filled from symmetric repeated facade architecture, visitor strip masked. Union's visible north-wall sample does not cover its whole side. No. 6 relative depth `data/reconstruction/no6-relief.json` derives from the licensed LOVE SHANGHAI 2026 calibrated stereo samples and is centered/smoothed to avoid unstable absolute alignment. Southern footprint query: OpenStreetMap contributors, ODbL 1.0, Overpass `way["building"](31.2343,121.4847,31.2366,121.4882);out geom;`. Existing Overture context duplicates were removed where the OSM footprints supersede them.

### Northern deck (v0.52)
Greg Zaal, [Shanghai Bund](https://polyhaven.com/a/shanghai_bund), CC0, 2018 panorama: a near-ground strip-deck region is rectified using an assumed camera height of 1.65 m; broad night illumination is normalized to derive a dry material and approximate detail normal map. The dark deck geometry follows OpenStreetMap polygon 160033736 (ODbL). Four flower-bed centers and five bands were approximately digitized from the v0.45 changen chan aerial reconstruction, using its earlier Pexels source and attribution. Individual flowers reuse the v0.47 CC0 flower sample. Seasonal plants and apparent deck heights are estimates.

### River vessels (v0.53)
Ding Kezhong, [DSC00248黄浦江上观光游船.jpg](https://commons.wikimedia.org/wiki/File:DSC00248黄浦江上观光游船.jpg), CC BY-SA 4.0: public/models/captain8-night-hull.webp is a crop and mask of the illuminated 2019 broadside; that texture derivative is licensed CC BY-SA 4.0. Vessel length/beam 66 m/12.8 m from [Huangpu River cruise listing](https://www.hpjyl.com/visaxq/45.html), three decks and three masts (highest 31.7 m) from [Shanghai tourism](https://www.meet-in-shanghai.net/cn/huangpu-river-star-class-cruise-ship/captain-8-419203/). [Huangpu River Ferry](https://commons.wikimedia.org/wiki/File:Huangpu_River_Ferry_(25778030187).jpg), David Stanley, CC BY 2.0: visual reference only, modeled red hull and sloped bridge, length estimated 30 m. Generated wakes and travel paths are illustrative.

### Northern historic landmarks (v0.54)
Suicasmo, [Jardine Matheson Building Shanghai 20250501.jpg](https://commons.wikimedia.org/wiki/File:Jardine_Matheson_Building_Shanghai_20250501.jpg) and [Yangtze Insurance Building 20250501.jpg](https://commons.wikimedia.org/wiki/File:Yangtze_Insurance_Building_20250501.jpg), CC0 per Wikimedia metadata. The three texture derivatives no27-east.webp, no27-corner.webp and no26-east.webp are perspective-rectified, masked, with localized repeated architectural bay fills of street-lamp/foliage occlusions. The source photos, public OSM footprints and seven-storey building descriptions inform estimated massing. Unseen walls and roof heights remain authored.

### Northern night imagery (v0.55)
Supanut Arunoprayote, [Jardine Matheson Building 20251127.jpg](https://commons.wikimedia.org/wiki/File:Jardine_Matheson_Building_20251127.jpg), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). no27-night.webp is a perspective rectification, silhouette mask, and localized base/lamppost fill from the earlier CC0 day image. DvTor8303, [Shanghai Bund at night 20260417 (3).jpg](https://commons.wikimedia.org/wiki/File:Shanghai_Bund_at_night_20260417_(3).jpg), CC0: distant upper No. 26 masonry yields a coarse warm illumination estimate, applied to the more detailed CC0 daytime architecture. no26-night.webp is an estimated lighting composite, not a fully captured night facade. Neither represents current nightly lighting conditions.

### Constrained local photographic plaza (v0.56)
Existing CC0 source Greg Zaal, [Shanghai Bund](https://polyhaven.com/a/shanghai_bund), 2018. bund-2018-hd.webp retains the full 8192×4096 image resolution, converted from the licensed source. ground-depth.webp uses manually marked contact curves and estimated physical ground/foreground layer ranges alongside earlier inferred depth. Nearby people remain frozen as observed in the panorama; the local layered appearance is not a live or complete volumetric capture.

### Central night facades (v0.58)
Suicasmo, [The Bund by night 20250503-1.jpg](https://commons.wikimedia.org/wiki/File:The_Bund_by_night_20250503-1.jpg) and [The Bund by night 20250503-3.jpg](https://commons.wikimedia.org/wiki/File:The_Bund_by_night_20250503-3.jpg), CC0 Wikimedia metadata verified. Derived textures chartered-night.webp, daily-news-night.webp, daily-news-pavilion-night.webp, yokohama-night.webp and no26-night-detail.webp use manually matched photo rectification and masks of lamps, signs and foreground regions. Unobserved or obstructed masonry retains CC0 daytime detail and estimated low-frequency color illumination. These are photographic appearance improvements, not fully captured geometry.

### Local overlapping street capture (v0.59)
From the same LOVE SHANGHAI March 2026 CC BY 4.0 video and corrected registered camera sequence as v0.48–49. Six additional reference images C59, C63, C65, C67, C89, C93 yield local-overlap-dense.json and overlap-walk-*.webp. The source colors are the exact 960×540 calibrated input frames, rectified and masked. The original two source textures south-walk-61.webp and south-walk-91.webp gain tighter sky silhouettes, and those masks also constrain the projected depth pass. No unmasked frame footage or new rights-restricted assets are included.

### Iconic historic night architecture (v0.60)
Hermann Luyken, CC0: [Customs House 2014](https://commons.wikimedia.org/wiki/File:2014.11.15.195626_Customs_House_Bund_night_Shanghai.jpg), [HSBC and Customs House 2014](https://commons.wikimedia.org/wiki/File:2014.11.15.192034_HSBC_Building_Customs_House_Bund_night_Shanghai.jpg), and [clock tower 2014](https://commons.wikimedia.org/wiki/File:2014.11.15.190948_Customs_House_Bund_night_Shanghai.jpg). N509FZ, [Peace Hotel Shanghai 20191113200111](https://commons.wikimedia.org/wiki/File:Peace_Hotel_Shanghai_(20191113200111).jpg), CC BY-SA 4.0. The derived Peace Hotel night textures retain CC BY-SA 4.0; the earlier Peace Hotel day source used to fill occluded base detail is also CC BY-SA 4.0. Changes: perspective rectification, occlusion masks, localized diffuse illumination approximation, and source-stone extension around the actual 5.4 m clock dial. No original uncropped image is bundled.

### North west railing / wet night appearance (v0.61)
Greg Zaal, [Shanghai Bund](https://polyhaven.com/a/shanghai_bund), CC0 2018. north-rail-layout.json records estimated points obtained by intersecting manually marked railing ground-contact rays with an assumed 1.65 m eye-height ground plane. north-rail-stone.webp and north-rail-stone-normal.webp derive from a perspective-rectified photographed stone block with broad colored lighting removed. The lamp and railing mesh proportions are approximate, not surveyed. Wet pavement reflections use the renderer's own planar reflection pass, with procedural material roughness variation inspired by the actual wet decking in the same photograph; no additional source image is used.

### v0.62 waterfront detail from a licensed promenade photograph
- Soramimi, [Huangpujiang River and the Bund 2](https://commons.wikimedia.org/wiki/File:Huangpujiang_River_and_the_Bund_2.jpg), 14 September 2015, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Original 3264 × 2448 SHA256 `043856e4258e2a3bfc14fbf79242e1d0ce2f1e232d1bb8218747a5322f883119`. The four new waterfront color and normal maps are derivatives and are separately licensed CC BY-SA 4.0. The source image is not distributed; embedded material derivatives are not an assertion of a license to the rest of the application. Rectified and exposure-normalized paving, modified fine grout seams and estimated normal bump.
- Additional visual reference: Soramimi, [Huangpujiang River and the Bund 3](https://commons.wikimedia.org/wiki/File:Huangpujiang_River_and_the_Bund_3.jpg), same day and license. Photos reveal black canted steel railing supports, narrow round rails, long spans between granite lamp piers, and frequent transverse dark bands. Dimensions and alignment are approximate authored geometry, not direct survey measurements.
- `scripts/extract_waterfront_paving.py ORIGINAL_JPG public/materials` regenerates the four maps. Their SHA256 hashes are stored in `public/materials/waterfront-manifest.json`.

### v0.63 promenade multi-view architecture
- Ten Soramimi photographs from 14 September 2015, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The exact original URLs, source-page URLs, GPS tags, and SHA256 checksums are in `data/reconstruction/promenade-photos-sfm.json`; nine images registered. The original photos are not distributed. Appearance-bearing derived data and textures retain CC BY-SA 4.0.
- Permanent additional Bank of China and Peace Hotel textures derive from [The Bund 20150914-3](https://commons.wikimedia.org/wiki/File:The_Bund_20150914-3.jpg) and [The Bund 20150914-4](https://commons.wikimedia.org/wiki/File:The_Bund_20150914-4.jpg). Perspective rectification, localized flagpole removal/inpainting, and repeated/mirrored lower unobserved wall fill. The five new resulting texture checksums are in `public/facades/promenade-architecture-manifest.json`.
- No imagery or computational derivatives from Urban Pathfinder’s 2026 standard-license YouTube video were downloaded or incorporated. Its public video description was viewed only as a contextual reference.

### v0.64 northern stair and Bund Center
- Northern deck stairs, ramps/dividers, planter elevation and railing height are independently authored from the same 2015 Soramimi CC BY-SA photographs (particularly views 0, 9, 10, 11). Count of steps and visible terrace design observed; 1.05 m height, 0.36 m tread and divider spacing are estimates.
- Bund Center uses the existing Overture/OSM footprint source w10726438, architectural height 198.9 m from [CTBUH](https://www.skyscrapercenter.com/building/bund-center/1757) and 50-storey configuration from the [building owner](https://www.bundcenter.com/en/about_bci/). The tiered shaft, 16 petal outlines and roof dimensions are visual estimates. `bund-center-shaft-2015.webp` derived from [Soramimi's actual 2015 photograph](https://commons.wikimedia.org/wiki/File:Huangpujiang_River_and_the_Bund_2.jpg), still CC BY-SA 4.0; cropped, rectified, repeated facade detail. Exact hashes in `public/facades/bund-center-shaft-manifest.json`.

- Overcast sky: four sky-only crops from Soramimi's 2015 CC BY-SA 4.0 photo series, precise source indices in `public/sky/promenade-clouds-manifest.json`, plus the previously licensed Poly Haven CC0 overcast environment. The reprojected sky experiment covered only 8.3% of sky pixels with appreciable support and produced visible patch seams; rejected. The shipped, seamless sky-only composition is an approximate weather appearance, not a 360° calibrated capture. Derived texture CC BY-SA 4.0. The unchanged CC0 HDR environment supplies scene lighting.

### v0.65 moving generic visitors and photo ground tiles
- Tevy [Casual Walker](https://tevy.dev/models/casual-walker) and [Hiker](https://tevy.dev/models/hiker), version v1 2026-10-26, CC0 1.0. Unmodified LOD1 and LOD2 GLB assets, explicit full source URLs and hashes in `public/models/walking-people-manifest.json`. No real Shanghai person was identified or modeled through these assets. Animation clips imported intact; application assumes walking speed and procedural positions. Bundled Three.js Basis Universal KTX2 transcoders and Meshoptimizer decoder retain upstream licenses (see DECODER_LICENSES.txt).
- Ten `public/promenade/ground-*.webp` tiles: same Soramimi 2015 CC BY-SA 4.0 photographs indexed by `data/reconstruction/promenade-ground-tiles.json`; static pavement polygons were manually selected and the color samples plane projected, exposure-normalized and feathered. Derivatives CC BY-SA 4.0. The optional diagnostic contains no original photo frame, only warped static ground fragments. No face tracking or foreground people included.

### v0.66 photograph-informed planter belt
Soramimi, [The Bund 20150914-10](https://commons.wikimedia.org/wiki/File:The_Bund_20150914-10.jpg), CC BY-SA 4.0. Cropped, rectified, exposure-corrected and tiled stone, grass and foliage materials; modified textures retain CC BY-SA 4.0. Exact source and derived hashes in `public/materials/planter-2015-manifest.json`; procedural planter meshes and estimated placements are authored separately. No complete original photo distributed.

### v0.67 southern waterfront 2022 and Gutzlaff Signal Tower
Wikimedia user [钉钉](https://commons.wikimedia.org/wiki/User:%E9%92%89%E9%92%89), [Gutzlaff Signal Tower & The Bund](https://commons.wikimedia.org/wiki/File:Gutzlaff_Signal_Tower_%26_The_Bund.jpg), [The Bund 2](https://commons.wikimedia.org/wiki/File:The_Bund_2.jpg), 2022-08-28, CC BY-SA 4.0. Five modified, rectified brick/stone/wood/foliage appearance maps remain CC BY-SA 4.0. Source and output hashes in `public/materials/waterfront-2022-manifest.json`. Geometry authored using visible dimensions and the OSM w440730276 building polygon. The historic 36.8 m tower height / approximately 49.8 m focal height are reported in [Gutzlaff Signal Tower](https://en.wikipedia.org/wiki/Gutzlaff_Signal_Tower); the mast's approximate modeled physical tip is 49.8 m, not confirmed survey data. Six photo inputs and rejected sparse calibration are documented in `data/reconstruction/waterfront-2022-sfm.json`. No original full photographs distributed.

### v0.68 2022 daylight Customs House and HSBC upper architecture
钉钉, [The Bund 2](https://commons.wikimedia.org/wiki/File:The_Bund_2.jpg) and [HSBC Building, Shanghai 1](https://commons.wikimedia.org/wiki/File:HSBC_Building,_Shanghai_1.jpg), 2022-08-28, CC BY-SA 4.0. Six rectified clock/dome/shaft textures are modified CC BY-SA 4.0 derivatives. Actual clock hands are from the photographed time, not live timekeeping. Source and derivative hashes in `public/facades/landmark-details-2022-manifest.json`. HSBC finial height follows [The Architects' Journal, 13 May 1925, p. 730](https://www.usmodernist.org/AJUK/AJUK-1925-05-13.pdf), 180 feet; historic roof height 100 feet. All other drum details are photo-informed estimates. Gutzlaff source crops refined to exclude extraneous sky and foreground. Both original photos are not embedded.

### Seawall appearance, 2016 and 2026
- `materials/seawall-day-2016.webp`: xiquinhosilva, [The Bund 22026-Shanghai (33069838595).jpg](https://commons.wikimedia.org/wiki/File:The_Bund_22026-Shanghai_(33069838595).jpg), CC BY 2.0 (confirmed by Wikimedia review), 14 October 2016; SHA1 `d2afb168225d4bdec7d085bd39bb0e6aaef5ee6f`. Cropped static wall face, resampled; repeating sample from south of the central plaza, not exact panel locations.
- `materials/seawall-night-2026.webp`: DvTor8303, [Shanghai Bund at night 20260417 (1).jpg](https://commons.wikimedia.org/wiki/File:Shanghai_Bund_at_night_20260417_(1).jpg), CC0, 17 April 2026; SHA1 `c82e463021ff8e4f6acfa49b2e73e11e27436f43`. Cropped, resampled, nearly white highlights damped to suppress transient objects; preserves observed blue illumination. Repeating sample, not an exact lighting schedule. Reproduce with `scripts/make_seawall_materials.py`.

### Night facade panorama (2019)
David Zhang, [Bund, Shanghai night panorama](https://commons.wikimedia.org/wiki/File:Bund,_Shanghai_night_panorama.jpg), photographed 2 May 2019, CC BY-SA 2.0 (Wikimedia review confirmed April 2024). The original downloaded file is 44,421 × 6,636 px with SHA1 `e77a1f394d07b647ee1a668d7940991440def249`. Derived `facades/{communications,russo,palace}-panorama-night.webp` maps contain cropped, traced, masked and resampled visible illumination plus color-scaled lower wall estimates from the previously attributed CC BY-SA/CC0 daytime facade maps. Derivatives distributed CC BY-SA 4.0. Reproduce with `scripts/make_panorama_night_fronts.py`.

### Additional public KartaView street imagery (2017)
[Public sequence 2924414](https://api.kartaview.org/2.0/photo/?sequenceId=2924414&page=1&itemsPerPage=150),
captured 20 July 2017. The 22 processed, privacy-blurred photos at indices
37–58 are listed in `data/reconstruction/kartaview-waterfront-sources.json`
with source IDs, URLs, location and SHA-256 hashes. © Grab and KartaView
Contributors, CC BY-SA 4.0, see [KartaView terms, section 4](https://kartaview.org/terms).
Reproducible input retrieval: `scripts/fetch_kartaview_waterfront.py`.
The images are road-side views looking towards the lower waterfront, not
pedestrian-level captures from the upper promenade. Originals are not included.

- `materials/kartaview-wall-050.webp`: rectified static portion of
  KartaView sequence 2924414, photo 1055782542 (index 50). © Grab and
  KartaView Contributors, CC BY-SA 4.0. Stereo-supported pixels projected
  onto a locally fitted plane; depth-inconsistent/occluded regions masked;
  small gaps and edges feathered. The processed privacy-blurred photograph
  is the original input. Reproducible via
  `scripts/sfm_kartaview_waterfront.py`, `scripts/align_kartaview_waterfront.py`,
  `scripts/dense_kartaview_waterfront.py`, and `scripts/fit_kartaview_wall.py`.
- `materials/kartaview-wall-composite.webp`: same source photo 1055782542,
  plus a small granite/step surface sample from processed photo 1055783694
  (index 55), © Grab and KartaView Contributors, CC BY-SA 4.0. Reconstructed
  appearance composite: corrected exposure, mirrored foliage from within
  the measured region, and repeated stone below. Only about 32% of the full
  panel is observed in the masked stereo-supported source; all other pixels
  are estimated fill from the same 2017 capture style. Derived via
  `scripts/compose_kartaview_wall.py`.
- `data/reconstruction/kartaview-wall-relief.json`: regularized local
  depth differences computed from stereo-supported static points, CC BY-SA
  4.0, © Grab and KartaView Contributors. Reproduce with
  `scripts/fit_kartaview_wall_relief.py`.

### KartaView roadside ornamental planters (2017)
- Source: processed privacy-blurred frame 051 of KartaView sequence 2924414,
  20 July 2017; exact image URL and SHA-256 in
  `data/reconstruction/kartaview-waterfront-sources.json`.
- © Grab and KartaView Contributors, CC BY-SA 4.0;
  [terms](https://kartaview.org/terms), [license](https://creativecommons.org/licenses/by-sa/4.0/).
- `public/materials/roadside-planter-stone-2017.webp` is a cropped,
  exposure-normalized static cream post material. Preparation:
  `scripts/prepare_roadside_planter_material.py`.
- `data/reconstruction/kartaview-roadside-planters.json` contains the
  manually traced ground-contact rays from frames 047–051 using the
  previously registered cameras (assumed 0.1 m sidewalk datum). Neighbor
  spacing is estimated from these points, and exact placement is not a survey.
- The fluted stone posts, curved open ribs and modeled chains are rebuilt as
  3D geometry; existing attributed plant textures provide modeled vegetation.

### November 2026 Mapillary 360° upper-promenade source
- Contributor **andreymaznyak / Mapillary**, CC BY-SA 4.0.
  [Source image](https://www.mapillary.com/app/?pKey=1619003929977744),
  [license](https://creativecommons.org/licenses/by-sa/4.0/),
  [platform license guidance](https://help.mapillary.com/hc/en-us/articles/115001770409-CC-BY-SA-license-for-open-data).
- Five official privacy-processed 2048×1024 downloads. Original uploaded
  resolution is listed as 7680×3840, but no original-resolution export was
  obtained. Exact checksums, capture dates and public image URLs:
  `data/reconstruction/mapillary-2026-prom-upload.json`.
- Calibration and spherical triangulation:
  `scripts/calibrate_mapillary_panoramas.py`,
  `scripts/triangulate_mapillary_panoramas.py`.
  The derived observations are distributed under CC BY-SA 4.0.

### Owner-authorized December 2025 planter and flower-wall surfaces
The creator/owner expressly authorized use of their iPhone media for this
project. The private originals, full image metadata, and Drive links are
not distributed. Two static crops (no identifiable visitors, no EXIF)
are integrated: `materials/roadside-planter-stone-owner2025.webp` from
IMG_4263 and `materials/owner-north-flowerwall-2025.webp` from IMG_4228.
Preparation scripts preserve the crop coordinates and identify the source
filenames. The planter model retains the prior permitted KartaView
2017 shape and spacing evidence. Individual northern planter positions,
wall dimensions and decorative repetitions remain estimates.

- **Mapillary 2026 static architecture:** [andreymaznyak / Mapillary](https://www.mapillary.com/app/?pKey=1619003929977744), November 20, 2026; source images and derived masked texture/depth assets under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Official 2048×1024 image export, cropped to static architecture; reconstructed through spherical stereo, depth consistency filtering and meshing. Original capture links and calibration are in `data/reconstruction/mapillary-2026-prom-upload.json`.
- **Mapillary local RGB-D study:** Three official 2048×1024 equirectangular exports, andreymaznyak, November 20, 2026; CC BY-SA 4.0. RGB-D derivatives combine cross-supported static depth with estimated monocular and physical-plane depth. Model: Depth Anything V2 Small (Apache 2.0), [official model project](https://github.com/DepthAnything/Depth-Anything-V2); reproducible ONNX export revision and checksum recorded in the RGB-D manifest. The panoramas include Mapillary's publicly provided privacy processing.
- **2025 owner multi-view skyline:** owner-authorized December 2025 original photographs. The repository contains only masked static architecture crops and cross-checked stereo depth derivatives, with raw files and complete EXIF remaining private. The five source cameras are independently lens-calibrated. Mesh projection rejects unsupported and occluded texels.
- **Owner skyline photo-surface layers:** static masked owner-authorized architecture only, with measured and inferred depth explicitly distinguished. Clear-sky gradient uses sampled upper-sky colors from the owner's photo, not a new photographic panorama. The waterline correction and height-scale assumptions are documented separately.
- **Shared 2026 pavement:** [andreymaznyak / Mapillary](https://www.mapillary.com/app/?pKey=1619003929977744), November 20, 2026, CC BY-SA 4.0. Five official panorama exports orthorectified with jointly refined relative camera poses. Pairwise color/patch consistency supplies the observed texture; alpha 190 marks bounded inferred small-hole interpolation, alpha 255 observed support. No raw personal photo is included.

#### November 2026 seam pilot (checkpoint 97)
The ten image IDs listed as train in data/reconstruction/mapillary-pilot-split.json
are original Mapillary panoramas by andreymaznyak (November 20 2026):
https://www.mapillary.com/app/?pKey=IMAGE_ID. Adaptations
(public/mapillaryPilot/) are licensed CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/): downsampled and alpha-masked
RGB, cross-supported stereo depth plus explicitly encoded monocular estimates,
appearance-only inpainting, projected ground, limited inferred ground fill and
sampled repeating stone. Three held-out original photos are not included.

Checkpoint 98 also distributes photograph-derived coherent 3840px
backdrops, colored surfels, regularized fitted-band ground, and sampled
water texture under CC BY-SA 4.0, andreymaznyak / Mapillary, same ten
training image links. All modifications and inferred portions are recorded
in the mapillary-pilot-* reconstruction reports. Fitted lamp locations,
modeled fixtures and water plane are not surveyed asset meshes.

### Trained Gaussian pilot (checkpoints 100–104)
The two packed radiance parameter sets in `public/mapillaryGaussian`
are adapted from the ten training panoramas named in
`data/reconstruction/mapillary-gaussian-refinement-split.json`,
andreymaznyak / Mapillary (20 November 2026),
https://www.mapillary.com/app/?pKey=IMAGE_ID, CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/).
Modifications: static masks, stereo-derived seed points, learned position,
anisotropic covariance, opacity, and view-dependent color. The exports
are distributed as CC BY-SA 4.0. No holdout pixels, raw provider mesh,
access token or owner-original images are included in these new assets.

### Connected Mapillary route and shared 360-degree Gaussian field
- `public/mapillaryGaussian360/`: learned parameters derived exclusively
  from the ten training panoramas in `mapillary-gaussian-360-split.json`.
  andreymaznyak / Mapillary, CC BY-SA 4.0. Static stereo seed fusion,
  adjusted covariance, position, opacity and view-dependent color.
- `public/mapillaryRoute/`: adapted training images/depth surfaces from
  13 new northern source photos plus a shared measured pavement atlas
  from all 23 training captures. Individual photo IDs and pose
  provenance are in `mapillary-route.json`, source links use
  https://www.mapillary.com/app/?pKey=IMAGE_ID. andreymaznyak / Mapillary,
  CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/).
  All new image-derived assets distributed under that license. Dynamic
  classes masked, measured stereo depths encoded, and fallback images
  reprojected and inpainted separately. The display ground softens edges
  and fills holes with a photo-derived stone material; the measured
  atlas remains available without fill. The route's approximate rail
  model and water plane are not surveyed. No withheld images, access
  token, provider raw cluster or owner-original images included.

### Trained long-baseline skyline
`public/mapillarySkylineGaussian/` contains 65,000 optimized Gaussian
parameters initialized from cross-supported long-baseline stereo of the
Mapillary November 2026 capture, andreymaznyak, CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/). The 23 training IDs and
six excluded original-camera IDs are recorded in
`mapillary-skyline-gaussian-split.json`; photos can be credited via
https://www.mapillary.com/app/?pKey=IMAGE_ID. Modifications are geographic
sample fusion, anisotropic covariance, learned position/opacity and
first-order view-dependent RGB. Derived parameters distributed under
CC BY-SA 4.0; no heldout image, token, raw provider mesh/cluster or owner
original photo is embedded in this component.

### Connected 81 m trained foreground and south extension
`public/mapillaryRouteGaussian/` contains 155,116 trained anisotropic
Gaussian parameters, derived from the 23 training panoramas named in
`data/reconstruction/mapillary-route-gaussian-split.json`.
`public/mapillaryRouteSouth/` contains 14 additional dynamic-masked source
texture and measured depth derivatives, plus the merged observed and
display-only ground atlases. Photo IDs occur in
`data/reconstruction/mapillary-route-south.json`.
The source is andreymaznyak / Mapillary, November 20, 2026,
https://www.mapillary.com/app/?pKey=IMAGE_ID, CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/). All image and learned
parameter derivatives distributed under CC BY-SA 4.0. Modifications:
stereo sweep, semantic masks, depth checks, vertex covariance,
optimization, photo resampling, observed pavement fusion, separate
inferred appearance fallback. No held-out image pixels, provider raw
mesh or cluster, owner-original photograph or API access token included.

### 127 m learned field and further 208 m static capture
`public/mapillaryGaussian127/` and `public/mapillarySkyline127/`
contain shared 245,116-point near and 105,000-point far optimized
radiance parameters. Their 37 training panorama IDs and nine excluded
whole-photo IDs are recorded in the corresponding reconstruction split
manifests. `public/mapillaryRouteFarSouth/` holds 22 new source-view
static texture/depth derivatives and the third observed ground atlas.
Source andreymaznyak / Mapillary, 20 November 2026, CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/), credited via
https://www.mapillary.com/app/?pKey=IMAGE_ID. Modifications include
segmentation, measured stereo, resampling, inferred separate fallback,
pavement registration, and learned radiance. Derivatives CC BY-SA 4.0.
No raw provider cluster, API token, private owner originals, or withheld
image pixels are included.

### Expanded 208 m learned foreground and skyline
`public/mapillaryGaussian208/` and `public/mapillarySkyline208/` contain view-dependent trained model parameters derived from [Mapillary imagery by andreymaznyak](https://www.mapillary.com/app/?pKey=1657749672761192), CC BY-SA 4.0. Whole-photo holdout data, raw originals, and provider mesh/cluster bytes are not shipped. Western border fits in `data/reconstruction/mapillary-208-west-border.json` use static training stereo, with inferred granite seat profile.

### Connected 286 m static capture
`public/mapillaryRoute286/` contains the additional 25 training panoramas'
masked, reduced photographic textures, packed measured depth and inferred
fallback, plus the joined fourth pavement atlas. Source: [andreymaznyak /
Mapillary, November 20, 2026](https://www.mapillary.com/app/?pKey=1190017796724695),
CC BY-SA 4.0. Full-resolution originals, heldout colors/depth, provider
cluster files and API credentials are not distributed. The eight lamp
shade locations are triangulated; the approximate rail geometry and
western seating profile are not surveyed.

### Northern 384 m extension and trained 286 m fields
`public/mapillaryRoute384/` adds 27 calibrated source nodes, masked reduced
photography, packed measured depths, inferred fallback and the joined five
pavement atlas. `public/mapillaryGaussian286/` and
`public/mapillarySkyline286/` contain optimized view-dependent 3D parameters
derived from [andreymaznyak / Mapillary November 20, 2026 imagery](https://www.mapillary.com/app/?pKey=1563523262274270),
CC BY-SA 4.0. Raw originals, holdout colors/depths, provider reconstruction
clusters and credentials are not included. Northern rail positions are
photo-informed from independently triangulated lamps, not surveyed.
