# Shanghai Tower 118F archived night-camera calibration (geometry evidence only)

Reproducible, independent pose and historical lighting target audit.
Run from the workspace:

```sh
python quality-pilot-387/journey-expansion-1493/shanghai-118f-night-pose-1640/fit_archive_night.py
```

Dependencies: NumPy, SciPy, Pillow. Reads only existing local source and
geometry assets. No download, Blender rendering, image projection or new
photographic texture occurs.

## Inputs and attribution

- The archived 2019 nighttime source is **View from the Shanghai Tower
  observatory deck**, Chatterjee.kaushik, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
  [Commons file](https://commons.wikimedia.org/wiki/File:View_from_the_Shanghai_Tower_observatory_deck.jpg),
  September 24, 2019. Canon 5D Mark IV, 50 mm full-frame, 10 s, f/16, ISO 100.
  The verified source bytes are in the existing owner-private reference
  directory; the SHA256 is in the public JSON.
- Candidate 118F observation ring from existing physical project geometry:
  Gensler 2011 design document and public 118F architectural reference,
  not a surveyed 118F floor. See the existing single-skin report.
- Prior Pearl physical structure and People's Heroes memorial geometry provide
  approximate landmark world points; their source provenance is retained in
  the prior project reports and is not newly claimed as survey data.
- Convention Center plan circle arcs are reconstructed from OSM way 40778072
  (OpenStreetMap contributors, ODbL 1.0). IFC footprint geometry and known
  heights come from the existing two-tower night facade audit.

## Results and usage

`archive-camera-light-targets-public.json` includes all camera parameters,
fit/withheld marks, independent dome lateral projections, approximate IFC
roof checks, geometric aperture checks and aggregate historical RGB targets.

Fixed 50 mm full-frame, 3:2 aspect, source-equivalent 1500x1000:
camera XYZ [1429.480, 544.22, 433.153] in existing east/up/south frame,
heading 315.937°, pitch -23.625°, roll 0.809°. For Blender, use the
exported camera rotation matrix directly with the project world-to-Blender
axis conversion and horizontal sensor width 36 mm. Do not substitute a
wide gallery camera for this close-to-glass framing.

Three points from two landmark objects constrain this single-view fit.
Training median 10.90 px. Withheld top sphere and memorial base median
9.48 px. Independent Convention Center dome arc lateral interval errors
2.97/9.08 px; broad unknown height interval prevents precise vertical
validation. IFC approximate roof center errors 25.7/40.8 px indicate
remaining geometry/registration uncertainty, not independent precise
roof calibration. All three Pearl targets meet the inferred geometric
window-aperture check; actual optical rendering remains unverified.

Historical luminance statistics are displayed sRGB, not absolute radiance;
do not assume the 2019 building-specific light programs recur in 2026.
A compact physical render should preserve dark river/roof contrast,
bright architectural bands and appropriately sparse far-city windows,
but still requires actual rendered evaluation.

## Publishing boundaries

The Python source and aggregate JSON may be checkpointed with normal
attribution. `heldout-overlay-private.jpg` contains CC BY-SA photograph
pixels with manual marks and must remain owner-private here unless
separately released under applicable terms. **Do not commit the source
image or overlay**. No source pixels or texture crops were integrated
into the project.
