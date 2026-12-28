# CP1001 — native stone tiles across day, dusk and night

Checkpoint 1000 demonstrated source-detail recovery with bounded texture tiles in a calibrated dusk view. The approach has now been applied independently to the corresponding daytime and nighttime materials. It does not duplicate or move any physical pavement.

Reopened scene verification found exactly identical fingerprints across all three modes for:
- 61,575 world-space vertices and 21,582 face-loop topology records;
- original UV coordinates, still active for the other shader branches;
- the added local photo UVs and polygon tile assignments.

All 75 source-photo tile materials in each mode reference packed image tiles of at most 512 × 512 native pixels. All three scenes have actual translated walking-height renders using the same eye-height camera and selective texture budget. The night comparison holds the preceding four local fixture energy changes constant. The actual texture becomes more apparent in daylight and dusk; night remains dark and noisy in these low-sample previews. This is a geometry-preserving material quality improvement, not a complete lifelike scene.

Byte-exact replay of all three trial scene deltas from their corresponding prior selected scenes was verified. Private photographic imagery and packed scene assets are not published. The next investigation is expanding bounded detail preservation to the existing stair-wall and historic building texture meshes, then verifying visibility and physical surfaces at new eye-height views.
