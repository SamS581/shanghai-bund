# CP1709–1718: dusk urban ambient and physical lamp illumination

Optional lighting diagnostic uses the untouched CP1702 exact physical scene, with the same fitted camera-ray analytic sky. A separately inferred neutral urban ambient mix and representative lantern point-light strength provide more believable ground color rather than the old excessively blue illumination. No claim of measured HDR irradiance or lumens.

The 1000x600 actual calibrated-source-camera render is geometrically aligned, rather than using the lower walking-eye pose or heading along the path. Native ray-casting restricted the test to ground pixels on the actual CP1649/CP1655 surface with a corresponding photograph pavement/road label in a manually bounded promenade region:
- q93, 1,832 valid probes: mean absolute RGB 0.13109 -> 0.06577 (49.8% lower).
- q100, 2,329 valid probes: new 0.04779 mean absolute RGB; no original same-camera baseline was rendered, so no claim of improvement on this one.

The separate walking-eye render is also complete. The color is much less blue, but the low sample count yields visible lamp noise and the distant context remains unfinished. This is visual illumination groundwork, not a photorealistic skyline claim or selected full experience. Camera sky and main baseline remain unchanged.
