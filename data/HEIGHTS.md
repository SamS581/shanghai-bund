# Independent height raster and individual tower facts

The OSM-derived footprint database remains separate in `bund-osm.json` under ODbL. The independent `cnbh-grid.json` is adapted from **Wanben Wu, CNBH-10m: A first Chinese building height at 10 m resolution**, [Zenodo 7923866](https://doi.org/10.5281/zenodo.7923866), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The 2020 national ML height estimate is **not a surveyed building height**. The Shanghai-area tile's crop has useful low-rise information but has a maximum around 40.9 m, so it cannot be used to estimate skyline skyscraper heights reliably.

The source GeoTIFF `CNBH10m_X121Y31.tif` (MD5 `72fccc03160010daeb697220e2c0db1b`) is accessed as a remote raster at [the original tile](https://zenodo.org/records/7923866/files/CNBH10m_X121Y31.tif?download=1). The local adapted grid is clipped, transformed to WGS84, resampled to 0.0001° cells and rounded to whole metres, with 255 indicating no data. It is kept as a separately attributed data layer and is not copied into the OSM extract.

Reproduction (GDAL, Python GDAL binding and NumPy):
```sh
GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif gdal_translate -projwin_srs EPSG:4326 -projwin 121.482 31.246 121.505 31.232 -of GTiff '/vsicurl/https://zenodo.org/records/7923866/files/CNBH10m_X121Y31.tif?download=1' crop.tif
gdalwarp -t_srs EPSG:4326 -te 121.482 31.232 121.505 31.246 -tr .0001 .0001 -r near crop.tif wgs84.tif
python scripts/export_height_grid.py wgs84.tif
```

At runtime, prioritize building-specific published architectural heights, then OSM height tags or level-based estimates, then median of valid raster cells inside an untagged footprint (centroid fallback for small footprints), finally the previous conservative default. On the 233-footprint v0.4 subset this resolves 92 previously default-height footprints from the raster (17 west and 75 east) and six named towers from published heights. Eighteen still use default values. The height grid is only a coarse contextual estimate; the actual tower/podium widths and vertical arrangements remain approximate.

## Individually researched height facts
- [CMBC Tower](https://www.skyscrapercenter.com/building/cmbc-tower/2456), 177 m, OSM way 164901932.
- [Zhongrong Jasper Tower](https://www.skyscrapercenter.com/building/zhongrong-jasper-tower/1259), 220 m, way 164971466.
- [BOCOM Financial Towers](https://www.skyscrapercenter.com/building/id/718), 230.4 m architectural height, way 164971470 (complex footprint; twin approximations).
- [Mirae Asset Tower](https://www.skyscrapercenter.com/building/mirae-asset-tower/2345), 180 m, way 448242492.
- [Bank of Shanghai Headquarters](https://www.skyscrapercenter.com/building/id/836), 252 m, main way 520990197.
- [One Lujiazui](https://www.skyscrapercenter.com/building/one-lujiazui/689), 269.1 m, main way 965030362.

Height values are isolated facts sourced from the Council on Vertical Urbanism's Skyscraper Center building pages, not a bulk copied database. For the two multi-outer building relations the largest ring is used as the main tower footprint by approximation, with other rings retained at contextual heights.
