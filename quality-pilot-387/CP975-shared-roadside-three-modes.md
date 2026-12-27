# Checkpoint 975 — shared roadside geometry across lighting modes

The two source-bounded adjacent crown volumes and their connected branches/trunk, and three actual source-centered scenic warm-head fixtures (five meshes per fixture), now exist in day, dusk and night. Twenty world-space geometry/connectivity hashes were compared after reopening all three scenes: every hash is identical across modes.

Render evidence includes two translated walking-height stations in each lighting mode and the corresponding pre-transfer state at station 65. All nine real offline physical renders completed. The crown shapes are inferred from source measurements, and the emission settings (off by day, 74 W dusk, 820 W night) are renderer choices, not measured real-world light output. This is a local geometric consistency improvement, not full scene photorealism. Hotel geometry and physical lighting still need independent day/night work.

Selected scene hashes and sizes:
- Day: 961783303 bytes, e5820fa4b3fd65d433c0b5e30b1a2dd63cac7f506550086e3e7b338dec04da9f
- Dusk: 954552448 bytes, af84db77e2fe02f9945f2a7214c47aa0101749b5afd1c665dca5f8343e92b223
- Night: 945582999 bytes, 17354bef9458e7deff443efb5b65d3e61b08eb0db59e2f19e7ff4d2bd80e104e

Exact delta replays against the respective earlier scenes were byte-identical; private current scenes, source-derived data and render evidence remain in the owner's private project storage.
