# Checkpoint 565 — actual translated views and dense physical canopy
The central physical scene from checkpoint 564 completed all five offline
640x640 views at actual pedestrian eye-height (1.65 m), including east and
west at independent translated positions. These are rendered geometry, not
generated concept images. The local four-source dusk far-city and consensus
water are still experimental, and foreground geometry remains imperfect.
The northern supplemental 81,718 individually modeled leaves improve the
same previously reserved northwest camera: foliage-region MAE 0.12494 to
0.10524 (15.8% less); full frame MAE 0.08237 to 0.07342 (10.9% less).
Coverage, exact botanical form, and translated night/day remain unverified.
The visual result is still thinner than actual dense canopy, so this is a
promising incremental improvement, not a final scene.

A newly verified licensed 4 January 2012 photo by J. Patrick Fischer
(CC BY-SA 4.0) shows the actual white Public Service Center façade from
the opposite shore after its construction. The original 4272x2848 image
matches the published SHA1. Four left-out window centers reproject with
0.61px median residual, 1.23px maximum, in native coordinates. 287,161
rectified atlas texels carry nonzero coverage, but the native source is
only roughly 233x178 pixels for this building. Historic source color will
be tested against the previous model; no present-day fidelity is implied.
Source/license record in daylight-west-781/white-day-781-public.json.
The source-derived raster and actual renders are not published here.
